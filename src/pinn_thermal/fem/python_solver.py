"""Solucionador alternativo FEM Lagrange P2 en puro Python (NumPy + SciPy).

Diseñado como alternativa portable a FEniCSx cuando ``dolfinx`` no está disponible
(por ejemplo en Windows nativo sin WSL2 o entornos mínimos de Python). Utiliza
únicamente las dependencias base del proyecto (``numpy`` y ``scipy``), con soporte
opcional de ``gmsh`` si está instalado en el mismo entorno.

Soporta cualquier problema definido bajo el contrato JSON ``pinn-v4-problem-1``:
- Dominios ``rectangle`` y ``annulus``.
- Regiones ``rectangle``, ``disk``, ``annulus`` y ``polygon`` con prioridad ``last-wins``.
- Campos ``constant``, ``expression``, ``piecewise``, ``table`` 1D/2D, ``layers`` y ``patch``.
- Condiciones de contorno ``dirichlet``, ``neumann`` y ``robin``.
- Refinamiento adaptativo *a posteriori* basado en saltos de flujo normal e interfaces.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.spatial import Delaunay, cKDTree
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import spsolve

from pinn_thermal.core.fields import FieldSpec, evaluate_field_numpy
from pinn_thermal.core.manifest import atomic_replace, host_hardware, write_json_atomic
from pinn_thermal.core.problem import ThermalProblem2D
from pinn_thermal.fem.mesh_resolution import MeshSizingPlan, build_mesh_plan

# Cuadratura de Dunavant de 6 puntos (grado 4) en el triángulo de referencia (xi, eta)
_DUNAVANT_6_PTS = np.array(
    [
        [0.091576213509771, 0.091576213509771],
        [0.816847572980459, 0.091576213509771],
        [0.091576213509771, 0.816847572980459],
        [0.445948490915965, 0.445948490915965],
        [0.108103018168070, 0.445948490915965],
        [0.445948490915965, 0.108103018168070],
    ],
    dtype=np.float64,
)
_DUNAVANT_6_WTS = np.array(
    [
        0.109951743655322 * 0.5,
        0.109951743655322 * 0.5,
        0.109951743655322 * 0.5,
        0.223381589678011 * 0.5,
        0.223381589678011 * 0.5,
        0.223381589678011 * 0.5,
    ],
    dtype=np.float64,
)

# Cuadratura de Gauss-Legendre de 3 puntos en [0, 1] para aristas P2
_GAUSS_3_S = np.array(
    [
        0.5 * (1.0 - math.sqrt(3.0 / 5.0)),
        0.5,
        0.5 * (1.0 + math.sqrt(3.0 / 5.0)),
    ],
    dtype=np.float64,
)
_GAUSS_3_W = np.array([5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0], dtype=np.float64)


def _p2_ref_basis(xi: np.ndarray, eta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evalúa funciones de forma P2 [v0, v1, v2, m01, m12, m20] y derivadas en (xi, eta)."""
    l0 = 1.0 - xi - eta
    l1 = xi
    l2 = eta

    phi = np.stack(
        [
            l0 * (2.0 * l0 - 1.0),
            l1 * (2.0 * l1 - 1.0),
            l2 * (2.0 * l2 - 1.0),
            4.0 * l0 * l1,
            4.0 * l1 * l2,
            4.0 * l2 * l0,
        ],
        axis=-1,
    )
    dphi_dxi = np.stack(
        [
            -(4.0 * l0 - 1.0),
            4.0 * l1 - 1.0,
            np.zeros_like(l0),
            4.0 * (l0 - l1),
            4.0 * l2,
            -4.0 * l2,
        ],
        axis=-1,
    )
    dphi_deta = np.stack(
        [
            -(4.0 * l0 - 1.0),
            np.zeros_like(l0),
            4.0 * l2 - 1.0,
            -4.0 * l1,
            4.0 * l1,
            4.0 * (l0 - l2),
        ],
        axis=-1,
    )
    return phi, dphi_dxi, dphi_deta


def _p2_edge_basis(s: np.ndarray) -> np.ndarray:
    """Evalúa funciones de forma P2 1D [n0, n1, n_mid] sobre s in [0, 1]."""
    return np.stack(
        [
            (1.0 - s) * (1.0 - 2.0 * s),
            s * (2.0 * s - 1.0),
            4.0 * s * (1.0 - s),
        ],
        axis=-1,
    )


def _dedup_points_priority(
    groups: list[tuple[np.ndarray, float]],
) -> np.ndarray:
    """Combina grupos de puntos en orden de prioridad eliminando duplicados cercanos."""
    kept: list[np.ndarray] = []
    tree: cKDTree | None = None
    for pts, tol in groups:
        if len(pts) == 0:
            continue
        pts = np.asarray(pts, dtype=np.float64)
        # Deduplicación interna del grupo
        if len(pts) > 1 and tol > 0.0:
            local_keep = []
            local_tree = None
            for i in range(len(pts)):
                if local_tree is None:
                    local_keep.append(pts[i])
                    if len(local_keep) >= 1:
                        local_tree = cKDTree(np.asarray(local_keep))
                else:
                    dist, _ = local_tree.query(pts[i], k=1)
                    if dist > tol:
                        local_keep.append(pts[i])
                        if len(local_keep) % 64 == 0 or i == len(pts) - 1:
                            local_tree = cKDTree(np.asarray(local_keep))
            pts = np.asarray(local_keep, dtype=np.float64)
        if tree is None:
            kept.append(pts)
            tree = cKDTree(np.vstack(kept))
        else:
            dists, _ = tree.query(pts, k=1)
            mask = dists > tol
            if np.any(mask):
                kept.append(pts[mask])
                tree = cKDTree(np.vstack(kept))
    return np.vstack(kept) if kept else np.empty((0, 2), dtype=np.float64)


def _build_annulus_mesh(problem: ThermalProblem2D, plan: MeshSizingPlan) -> tuple[np.ndarray, np.ndarray]:
    """Construye una malla triangular conforme estructurada para dominio anular."""
    dom = problem.doc["domain"]
    cx, cy = float(dom["center"][0]), float(dom["center"][1])
    ri, ro = float(dom["inner_radius_m"]), float(dom["outer_radius_m"])
    refine = 1.65 ** (plan.level - 1)
    n_r = max(14, int(round(18 * refine)))
    n_theta = max(48, int(round(64 * refine)))

    radii = np.geomspace(ri, ro, n_r + 1)
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)

    rr, tt = np.meshgrid(radii, thetas, indexing="ij")
    pts = np.column_stack([cx + rr.ravel() * np.cos(tt.ravel()), cy + rr.ravel() * np.sin(tt.ravel())])

    tris: list[list[int]] = []
    for ir in range(n_r):
        for it in range(n_theta):
            it_next = (it + 1) % n_theta
            n00 = ir * n_theta + it
            n01 = ir * n_theta + it_next
            n10 = (ir + 1) * n_theta + it
            n11 = (ir + 1) * n_theta + it_next
            if (ir + it) % 2 == 0:
                tris.append([n00, n10, n11])
                tris.append([n00, n11, n01])
            else:
                tris.append([n00, n10, n01])
                tris.append([n01, n10, n11])
    return pts, np.asarray(tris, dtype=np.int64)


def _triangulate_rectangle_points(pts: np.ndarray, span: float) -> np.ndarray:
    """Triangula puntos en dominio rectangular filtrando triángulos degenerados."""
    tri = Delaunay(pts)
    simplices = tri.simplices.astype(np.int64)
    p0 = pts[simplices[:, 0]]
    p1 = pts[simplices[:, 1]]
    p2 = pts[simplices[:, 2]]
    area2 = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    valid = np.abs(area2) > (1e-13 * span * span)
    simplices = simplices[valid]
    area2 = area2[valid]
    # Garantizar orientación antihoraria
    flip = area2 < 0.0
    if np.any(flip):
        simplices[flip, 1], simplices[flip, 2] = simplices[flip, 2].copy(), simplices[flip, 1].copy()
    return simplices


def _build_rectangle_mesh(problem: ThermalProblem2D, plan: MeshSizingPlan) -> tuple[np.ndarray, np.ndarray]:
    """Construye una malla graduada conforme en puro Python para dominios rectangulares."""
    x0, x1, y0, y1 = [float(v) for v in problem.bounds]
    w, h = x1 - x0, y1 - y0
    span = max(w, h, 1.0)
    refine = 1.65 ** (plan.level - 1)

    # 1. Fronteras externas (esquinas exactas + muestreo uniforme)
    n_bx = max(20, min(160, int(math.ceil(w / max(plan.domain_lc, 1e-6))) + 1))
    n_by = max(20, min(160, int(math.ceil(h / max(plan.domain_lc, 1e-6))) + 1))
    xs_b = np.linspace(x0, x1, n_bx)
    ys_b = np.linspace(y0, y1, n_by)
    bnd_pts = np.vstack(
        [
            np.column_stack([xs_b, np.full_like(xs_b, y0)]),
            np.column_stack([xs_b, np.full_like(xs_b, y1)]),
            np.column_stack([np.full_like(ys_b[1:-1], x0), ys_b[1:-1]]),
            np.column_stack([np.full_like(ys_b[1:-1], x1), ys_b[1:-1]]),
        ]
    )

    groups: list[tuple[np.ndarray, float]] = [(bnd_pts, 1e-9 * span)]

    # 2. Regiones circulares/anulares (cables, aislamientos, ductos) + halo log-radial
    for reg in problem.regions:
        s = reg.shape
        lc_reg = plan.region_lc[reg.id]
        if s.shape_type == "disk":
            cx, cy = float(s.center[0]), float(s.center[1])  # type: ignore[attr-defined]
            r = float(s.radius_m)  # type: ignore[attr-defined]
            n_th = max(20, min(64, int(round(2.0 * math.pi * r / max(lc_reg, 1e-6)))))
            n_rad = max(2, min(6, int(round(r / max(lc_reg, 1e-6)))))
            thetas = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False)
            ring_pts = [np.array([[cx, cy]], dtype=np.float64)]
            for ir in range(1, n_rad + 1):
                rr = r * (ir / n_rad)
                ring_pts.append(np.column_stack([cx + rr * np.cos(thetas), cy + rr * np.sin(thetas)]))
            groups.append((np.vstack(ring_pts), 0.25 * lc_reg))
        elif s.shape_type == "annulus":
            cx, cy = float(s.center[0]), float(s.center[1])  # type: ignore[attr-defined]
            ri = float(s.inner_radius_m)  # type: ignore[attr-defined]
            ro = float(s.outer_radius_m)  # type: ignore[attr-defined]
            n_th = max(24, min(72, int(round(2.0 * math.pi * ro / max(lc_reg, 1e-6)))))
            n_rad = max(2, min(6, int(round((ro - ri) / max(lc_reg, 1e-6))) + 1))
            thetas = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False)
            ring_pts = []
            for rr in np.linspace(ri, ro, n_rad):
                ring_pts.append(np.column_stack([cx + rr * np.cos(thetas), cy + rr * np.sin(thetas)]))
            # Halo log-radial exterior alrededor del cable hasta 0.25 * span
            r_halo_max = min(0.25 * span, max(8.0 * ro, 0.35))
            if r_halo_max > ro * 1.15:
                n_halo = max(4, min(10, int(round(6 * refine))))
                halo_r = np.geomspace(ro * 1.15, r_halo_max, n_halo)
                for rr in halo_r:
                    n_th_h = max(16, min(48, int(round(n_th * (ro / rr) ** 0.35))))
                    th_h = np.linspace(0.0, 2.0 * math.pi, n_th_h, endpoint=False)
                    cand = np.column_stack([cx + rr * np.cos(th_h), cy + rr * np.sin(th_h)])
                    in_dom = (cand[:, 0] > x0 + 1e-6 * span) & (cand[:, 0] < x1 - 1e-6 * span) & (
                        cand[:, 1] > y0 + 1e-6 * span
                    ) & (cand[:, 1] < y1 - 1e-6 * span)
                    if np.any(in_dom):
                        ring_pts.append(cand[in_dom])
            groups.append((np.vstack(ring_pts), 0.25 * lc_reg))
        elif s.shape_type == "rectangle" and reg.priority > 0:
            bx0, bx1, by0, by1 = [float(v) for v in s.bounds]  # type: ignore[attr-defined]
            cx0, cx1 = max(x0, bx0), min(x1, bx1)
            cy0, cy1 = max(y0, by0), min(y1, by1)
            if cx1 > cx0 and cy1 > cy0:
                step = max(min(lc_reg, plan.domain_lc), 0.02 * span)
                nx_r = max(4, min(40, int(math.ceil((cx1 - cx0) / step)) + 1))
                ny_r = max(4, min(40, int(math.ceil((cy1 - cy0) / step)) + 1))
                xr = np.linspace(cx0, cx1, nx_r)
                yr = np.linspace(cy0, cy1, ny_r)
                rect_pts = np.vstack(
                    [
                        np.column_stack([xr, np.full_like(xr, cy0)]),
                        np.column_stack([xr, np.full_like(xr, cy1)]),
                        np.column_stack([np.full_like(yr[1:-1], cx0), yr[1:-1]]),
                        np.column_stack([np.full_like(yr[1:-1], cx1), yr[1:-1]]),
                    ]
                )
                groups.append((rect_pts, 0.35 * step))

    # 2b. Interfaces explícitas (p. ej. mms_interface, mms_layered_y)
    for iface in problem.doc.get("interfaces", []):
        axis = iface.get("axis")
        pos = float(iface.get("position", 0.0))
        if axis == "x" and x0 < pos < x1:
            n_if = max(20, min(120, n_by))
            if_pts = np.column_stack([np.full(n_if, pos), np.linspace(y0, y1, n_if)])
            groups.append((if_pts, 0.35 * plan.min_lc))
        elif axis == "y" and y0 < pos < y1:
            n_if = max(20, min(120, n_bx))
            if_pts = np.column_stack([np.linspace(x0, x1, n_if), np.full(n_if, pos)])
            groups.append((if_pts, 0.35 * plan.min_lc))

    # 3. Grilla de fondo graduada
    n_gx = max(18, min(90, int(round(w / max(plan.domain_lc, 1e-6))) + 1))
    n_gy = max(18, min(90, int(round(h / max(plan.domain_lc, 1e-6))) + 1))
    gx = np.linspace(x0, x1, n_gx)[1:-1]
    gy = np.linspace(y0, y1, n_gy)[1:-1]
    if len(gx) > 0 and len(gy) > 0:
        gxx, gyy = np.meshgrid(gx, gy, indexing="ij")
        bg_pts = np.column_stack([gxx.ravel(), gyy.ravel()])
        groups.append((bg_pts, 0.45 * plan.domain_lc))

    pts = _dedup_points_priority(groups)
    tris = _triangulate_rectangle_points(pts, span)
    return pts, tris


def _build_gmsh_mesh_only(problem: ThermalProblem2D, plan: MeshSizingPlan) -> tuple[np.ndarray, np.ndarray]:
    """Extrae nodos y triángulos P1 desde Gmsh en puro Python (sin DolfinX)."""
    from pinn_thermal.fem.worker import _build_gmsh_model

    gmsh, _ = _build_gmsh_model(problem, plan)
    try:
        node_tags, coords, _ = gmsh.model.mesh.getNodes()
        pts_all = np.asarray(coords, dtype=np.float64).reshape(-1, 3)[:, :2]
        tag_to_idx = {int(tag): idx for idx, tag in enumerate(node_tags)}
        elem_types, _, elem_nodes = gmsh.model.mesh.getElements(dim=2)
        tris_list = []
        for etype, enodes in zip(elem_types, elem_nodes):
            if int(etype) == 2:  # Triángulo lineal de 3 nodos
                arr = np.asarray(enodes, dtype=np.int64).reshape(-1, 3)
                mapped = np.vectorize(tag_to_idx.__getitem__)(arr)
                tris_list.append(mapped)
        tris = np.vstack(tris_list)
        # Compactar solo nodos referenciados
        used, inv = np.unique(tris.ravel(), return_inverse=True)
        pts = pts_all[used]
        tris = inv.reshape(tris.shape)
        return pts, tris
    finally:
        gmsh.finalize()


def _promote_p1_to_p2(
    pts: np.ndarray,
    tris: np.ndarray,
    problem: ThermalProblem2D,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Promueve malla triangular P1 a P2 de 6 nodos y extrae aristas de frontera."""
    used_v, inv_v = np.unique(tris.ravel(), return_inverse=True)
    if len(used_v) < len(pts):
        pts = pts[used_v]
        tris = inv_v.reshape(tris.shape)
    n_verts = len(pts)
    n_tris = len(tris)

    # Aristas locales por triángulo: (0,1), (1,2), (2,0)
    e01 = np.sort(tris[:, [0, 1]], axis=1)
    e12 = np.sort(tris[:, [1, 2]], axis=1)
    e20 = np.sort(tris[:, [2, 0]], axis=1)
    all_edges = np.vstack([e01, e12, e20])
    tri_ids = np.tile(np.arange(n_tris, dtype=np.int64), 3)

    unique_edges, inverse, counts = np.unique(all_edges, axis=0, return_inverse=True, return_counts=True)
    n_edges = len(unique_edges)
    mid_pts = 0.5 * (pts[unique_edges[:, 0]] + pts[unique_edges[:, 1]])

    # En dominio anular, proyectar puntos medios de borde circular sobre ri / ro exactos
    if problem.domain_shape == "annulus":
        dom = problem.doc["domain"]
        cx, cy = float(dom["center"][0]), float(dom["center"][1])
        ri, ro = float(dom["inner_radius_m"]), float(dom["outer_radius_m"])
        bnd_edge_mask = counts == 1
        tol_r = 0.15 * max(ro - ri, 1e-9)
        for e_idx in np.where(bnd_edge_mask)[0]:
            v0, v1 = unique_edges[e_idx]
            r0 = math.hypot(pts[v0, 0] - cx, pts[v0, 1] - cy)
            r1 = math.hypot(pts[v1, 0] - cx, pts[v1, 1] - cy)
            if abs(r0 - ri) < tol_r and abs(r1 - ri) < tol_r:
                dx, dy = mid_pts[e_idx, 0] - cx, mid_pts[e_idx, 1] - cy
                rm = math.hypot(dx, dy)
                if rm > 1e-12:
                    mid_pts[e_idx] = [cx + ri * dx / rm, cy + ri * dy / rm]
            elif abs(r0 - ro) < tol_r and abs(r1 - ro) < tol_r:
                dx, dy = mid_pts[e_idx, 0] - cx, mid_pts[e_idx, 1] - cy
                rm = math.hypot(dx, dy)
                if rm > 1e-12:
                    mid_pts[e_idx] = [cx + ro * dx / rm, cy + ro * dy / rm]

    dof_xy = np.vstack([pts, mid_pts])
    mid_indices = n_verts + inverse
    tris_p2 = np.column_stack(
        [
            tris[:, 0],
            tris[:, 1],
            tris[:, 2],
            mid_indices[:n_tris],
            mid_indices[n_tris : 2 * n_tris],
            mid_indices[2 * n_tris :],
        ]
    )

    # Aristas de frontera: [v0, v1, v_mid, tri_idx]
    bnd_mask = counts == 1
    bnd_e_indices = np.where(bnd_mask)[0]
    bnd_edges = np.empty((len(bnd_e_indices), 4), dtype=np.int64)
    # Mapear cada arista de frontera al triángulo que la contiene
    order = np.argsort(inverse)
    sorted_inv = inverse[order]
    sorted_tri = tri_ids[order]
    first_pos = np.searchsorted(sorted_inv, bnd_e_indices)
    bnd_edges[:, 0] = unique_edges[bnd_e_indices, 0]
    bnd_edges[:, 1] = unique_edges[bnd_e_indices, 1]
    bnd_edges[:, 2] = n_verts + bnd_e_indices
    bnd_edges[:, 3] = sorted_tri[first_pos]

    return dof_xy, tris_p2, bnd_edges, unique_edges


def _classify_boundary_edges(
    problem: ThermalProblem2D,
    dof_xy: np.ndarray,
    bnd_edges: np.ndarray,
) -> dict[str, np.ndarray]:
    """Clasifica las aristas de frontera según el lado del dominio."""
    mids = dof_xy[bnd_edges[:, 2]]
    sides: dict[str, list[int]] = {side: [] for side in problem.doc["boundaries"].keys()}
    x0, x1, y0, y1 = [float(v) for v in problem.bounds]
    span = max(x1 - x0, y1 - y0, 1.0)
    tol = 1e-5 * span

    if problem.domain_shape == "annulus":
        dom = problem.doc["domain"]
        cx, cy = float(dom["center"][0]), float(dom["center"][1])
        ri, ro = float(dom["inner_radius_m"]), float(dom["outer_radius_m"])
        tol_r = min(tol, 0.25 * max(ro - ri, 1e-9))
        r = np.hypot(mids[:, 0] - cx, mids[:, 1] - cy)
        for idx, rv in enumerate(r):
            if abs(rv - ri) <= tol_r:
                sides["inner"].append(idx)
            elif abs(rv - ro) <= tol_r:
                sides["outer"].append(idx)
    else:
        for idx, (mx, my) in enumerate(mids):
            if abs(my - y0) <= tol:
                sides["bottom"].append(idx)
            elif abs(my - y1) <= tol:
                sides["top"].append(idx)
            elif abs(mx - x0) <= tol:
                sides["left"].append(idx)
            elif abs(mx - x1) <= tol:
                sides["right"].append(idx)

    return {side: bnd_edges[np.asarray(idxs, dtype=np.int64)] if idxs else np.empty((0, 4), dtype=np.int64) for side, idxs in sides.items()}


def _assemble_and_solve_p2(
    problem: ThermalProblem2D,
    dof_xy: np.ndarray,
    tris_p2: np.ndarray,
    bnd_edges: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, np.ndarray, float, float, float]:
    """Ensambla y resuelve el sistema FEM P2 vectorizado, devolviendo T y auditoría energética."""
    n_dofs = len(dof_xy)
    n_tris = len(tris_p2)

    p0 = dof_xy[tris_p2[:, 0]]
    p1 = dof_xy[tris_p2[:, 1]]
    p2 = dof_xy[tris_p2[:, 2]]
    centroids = (p0 + p1 + p2) / 3.0
    tri_owners = np.asarray(problem.owner_index(centroids), dtype=np.int64)

    # Jacobiano constante por triángulo (vértices rectos): J = [[x1-x0, x2-x0], [y1-y0, y2-y0]]
    j00 = p1[:, 0] - p0[:, 0]
    j01 = p2[:, 0] - p0[:, 0]
    j10 = p1[:, 1] - p0[:, 1]
    j11 = p2[:, 1] - p0[:, 1]
    det_j = j00 * j11 - j01 * j10
    abs_det = np.abs(det_j)
    inv_det = 1.0 / np.where(abs_det > 1e-30, det_j, 1e-30)

    # J^{-T} = (1/detJ) * [[j11, -j10], [-j01, j00]]
    inv_jt_00 = j11 * inv_det
    inv_jt_01 = -j10 * inv_det
    inv_jt_10 = -j01 * inv_det
    inv_jt_11 = j00 * inv_det

    phi_q, dphi_dxi, dphi_deta = _p2_ref_basis(_DUNAVANT_6_PTS[:, 0], _DUNAVANT_6_PTS[:, 1])  # (6, 6)
    # Coordenadas físicas de los 6 puntos de cuadratura por triángulo: (n_tris, 6, 2)
    l0_q = 1.0 - _DUNAVANT_6_PTS[:, 0] - _DUNAVANT_6_PTS[:, 1]
    l1_q = _DUNAVANT_6_PTS[:, 0]
    l2_q = _DUNAVANT_6_PTS[:, 1]
    q_pts = (
        p0[:, None, :] * l0_q[None, :, None]
        + p1[:, None, :] * l1_q[None, :, None]
        + p2[:, None, :] * l2_q[None, :, None]
    )

    k_q = np.empty((n_tris, 6), dtype=np.float64)
    f_q = np.empty((n_tris, 6), dtype=np.float64)
    for region in problem.regions:
        mask = tri_owners == region.id
        if not np.any(mask):
            continue
        pts_r = q_pts[mask].reshape(-1, 2)
        k_q[mask] = np.asarray(
            evaluate_field_numpy(region.conductivity_spec, pts_r[:, 0], pts_r[:, 1]),
            dtype=np.float64,
        ).reshape(-1, 6)
        f_q[mask] = np.asarray(
            evaluate_field_numpy(region.source_spec, pts_r[:, 0], pts_r[:, 1]),
            dtype=np.float64,
        ).reshape(-1, 6)

    # Gradientes físicos (n_tris, 6_q, 6_basis): dphi_dx, dphi_dy
    dphi_dx = inv_jt_00[:, None, None] * dphi_dxi[None, :, :] + inv_jt_01[:, None, None] * dphi_deta[None, :, :]
    dphi_dy = inv_jt_10[:, None, None] * dphi_dxi[None, :, :] + inv_jt_11[:, None, None] * dphi_deta[None, :, :]

    w_det = abs_det[:, None] * _DUNAVANT_6_WTS[None, :]  # (n_tris, 6_q)
    kw = k_q * w_det
    Ke = np.einsum("tq,tqi,tqj->tij", kw, dphi_dx, dphi_dx) + np.einsum("tq,tqi,tqj->tij", kw, dphi_dy, dphi_dy)
    Fe = np.einsum("tq,qi->ti", f_q * w_det, phi_q)

    power_W = float(np.sum(f_q * w_det))

    rows = np.repeat(tris_p2, 6, axis=1).ravel()
    cols = np.tile(tris_p2, (1, 6)).ravel()
    K_mat = csc_matrix((Ke.ravel(), (rows, cols)), shape=(n_dofs, n_dofs))
    F_vec = np.zeros(n_dofs, dtype=np.float64)
    np.add.at(F_vec, tris_p2.ravel(), Fe.ravel())

    # Condiciones de contorno
    side_edges = _classify_boundary_edges(problem, dof_xy, bnd_edges)
    phi_e = _p2_edge_basis(_GAUSS_3_S)  # (3_q, 3_nodos)
    dirichlet_dofs: list[np.ndarray] = []
    dirichlet_vals: list[np.ndarray] = []

    for side, cond in problem.doc["boundaries"].items():
        edges = side_edges.get(side)
        if edges is None or len(edges) == 0:
            continue
        ctype = cond["type"]
        if ctype == "dirichlet":
            dofs_s = np.unique(edges[:, :3].ravel())
            vals_s = np.asarray(
                evaluate_field_numpy(cond["value"], dof_xy[dofs_s, 0], dof_xy[dofs_s, 1]),
                dtype=np.float64,
            ).ravel()
            dirichlet_dofs.append(dofs_s)
            dirichlet_vals.append(vals_s)
        elif ctype in ("neumann", "robin"):
            ep0 = dof_xy[edges[:, 0]]
            ep1 = dof_xy[edges[:, 1]]
            elen = np.hypot(ep1[:, 0] - ep0[:, 0], ep1[:, 1] - ep0[:, 1])
            q_e = ep0[:, None, :] * (1.0 - _GAUSS_3_S)[None, :, None] + ep1[:, None, :] * _GAUSS_3_S[None, :, None]
            w_e = elen[:, None] * _GAUSS_3_W[None, :]
            if ctype == "neumann":
                qn = np.asarray(
                    evaluate_field_numpy(cond["q_n_W_m2"], q_e[:, :, 0].ravel(), q_e[:, :, 1].ravel()),
                    dtype=np.float64,
                ).reshape(len(edges), 3)
                fe_b = -np.einsum("eq,qi->ei", qn * w_e, phi_e)
                np.add.at(F_vec, edges[:, :3].ravel(), fe_b.ravel())
            else:
                h_val = float(cond["h_W_m2K"])
                t_inf = np.asarray(
                    evaluate_field_numpy(cond["T_inf_C"], q_e[:, :, 0].ravel(), q_e[:, :, 1].ravel()),
                    dtype=np.float64,
                ).reshape(len(edges), 3)
                ke_b = h_val * np.einsum("eq,qi,qj->eij", w_e, phi_e, phi_e)
                fe_b = h_val * np.einsum("eq,qi->ei", t_inf * w_e, phi_e)
                e_nodes = edges[:, :3]
                r_b = np.repeat(e_nodes, 3, axis=1).ravel()
                c_b = np.tile(e_nodes, (1, 3)).ravel()
                K_mat = K_mat + csc_matrix((ke_b.ravel(), (r_b, c_b)), shape=(n_dofs, n_dofs))
                np.add.at(F_vec, e_nodes.ravel(), fe_b.ravel())

    # Imposición fuerte de Dirichlet
    if dirichlet_dofs:
        d_idx_raw = np.concatenate(dirichlet_dofs)
        d_val_raw = np.concatenate(dirichlet_vals)
        d_idx, uniq_pos = np.unique(d_idx_raw, return_index=True)
        d_val = d_val_raw[uniq_pos]
        is_dir = np.zeros(n_dofs, dtype=bool)
        is_dir[d_idx] = True
        T_dir = np.zeros(n_dofs, dtype=np.float64)
        T_dir[d_idx] = d_val
        F_vec = F_vec - K_mat @ T_dir
        F_vec[d_idx] = d_val

        # Anular filas y columnas Dirichlet y fijar diagonal = 1
        K_coo = K_mat.tocoo()
        keep = (~is_dir[K_coo.row]) & (~is_dir[K_coo.col])
        rows_k = np.concatenate([K_coo.row[keep], d_idx])
        cols_k = np.concatenate([K_coo.col[keep], d_idx])
        vals_k = np.concatenate([K_coo.data[keep], np.ones(len(d_idx), dtype=np.float64)])
        K_mat = csc_matrix((vals_k, (rows_k, cols_k)), shape=(n_dofs, n_dofs))

    dof_t = np.asarray(spsolve(K_mat, F_vec), dtype=np.float64)

    # Auditoría energética de flujos en frontera
    side_fluxes: list[float] = []
    for side, cond in problem.doc["boundaries"].items():
        edges = side_edges.get(side)
        if edges is None or len(edges) == 0:
            continue
        ep0 = dof_xy[edges[:, 0]]
        ep1 = dof_xy[edges[:, 1]]
        elen = np.hypot(ep1[:, 0] - ep0[:, 0], ep1[:, 1] - ep0[:, 1])
        q_e = ep0[:, None, :] * (1.0 - _GAUSS_3_S)[None, :, None] + ep1[:, None, :] * _GAUSS_3_S[None, :, None]
        w_e = elen[:, None] * _GAUSS_3_W[None, :]
        ctype = cond["type"]
        if ctype == "robin":
            h_val = float(cond["h_W_m2K"])
            t_inf = np.asarray(
                evaluate_field_numpy(cond["T_inf_C"], q_e[:, :, 0].ravel(), q_e[:, :, 1].ravel()),
                dtype=np.float64,
            ).reshape(len(edges), 3)
            t_e = np.einsum("ei,qi->eq", dof_t[edges[:, :3]], phi_e)
            side_fluxes.append(float(np.sum(h_val * (t_e - t_inf) * w_e)))
        elif ctype == "neumann":
            qn = np.asarray(
                evaluate_field_numpy(cond["q_n_W_m2"], q_e[:, :, 0].ravel(), q_e[:, :, 1].ravel()),
                dtype=np.float64,
            ).reshape(len(edges), 3)
            side_fluxes.append(float(np.sum(qn * w_e)))
        else:
            # Dirichlet: -k * grad(T_h) . n usando el triángulo adyacente
            t_idx = edges[:, 3]
            tri_pts = dof_xy[tris_p2[t_idx, :3]]  # (E, 3, 2)
            tri_c = np.mean(tri_pts, axis=1)
            edge_mid = dof_xy[edges[:, 2]]
            dx_e = ep1[:, 0] - ep0[:, 0]
            dy_e = ep1[:, 1] - ep0[:, 1]
            normals = np.column_stack([dy_e, -dx_e]) / np.maximum(elen[:, None], 1e-30)
            # Orientar normal hacia el exterior (opuesta al centroide del triángulo)
            out_sign = np.where(np.sum(normals * (edge_mid - tri_c), axis=1) >= 0.0, 1.0, -1.0)
            normals = normals * out_sign[:, None]

            # Evaluar grad(T_h) en el punto medio de la arista en coordenadas de referencia del triángulo
            tp0, tp1, tp2 = tri_pts[:, 0], tri_pts[:, 1], tri_pts[:, 2]
            e_j00 = tp1[:, 0] - tp0[:, 0]
            e_j01 = tp2[:, 0] - tp0[:, 0]
            e_j10 = tp1[:, 1] - tp0[:, 1]
            e_j11 = tp2[:, 1] - tp0[:, 1]
            e_det = e_j00 * e_j11 - e_j01 * e_j10
            e_inv = 1.0 / np.where(np.abs(e_det) > 1e-30, e_det, 1e-30)
            rel = edge_mid - tp0
            xi_m = (e_j11 * rel[:, 0] - e_j01 * rel[:, 1]) * e_inv
            eta_m = (-e_j10 * rel[:, 0] + e_j00 * rel[:, 1]) * e_inv
            _, dxi_m, deta_m = _p2_ref_basis(xi_m, eta_m)  # (E, 6)
            gx_m = ((e_j11 * e_inv)[:, None] * dxi_m + (-e_j10 * e_inv)[:, None] * deta_m)
            gy_m = ((-e_j01 * e_inv)[:, None] * dxi_m + (e_j00 * e_inv)[:, None] * deta_m)
            t_nodal = dof_t[tris_p2[t_idx]]
            grad_x = np.sum(t_nodal * gx_m, axis=1)
            grad_y = np.sum(t_nodal * gy_m, axis=1)
            k_edge = np.asarray(problem.field_numpy("conductivity", edge_mid[:, 0], edge_mid[:, 1]), dtype=np.float64).ravel()
            qn_dir = -k_edge * (grad_x * normals[:, 0] + grad_y * normals[:, 1])
            side_fluxes.append(float(np.sum(qn_dir * elen)))

    boundary_flux_W = float(sum(side_fluxes))
    throughput_W = 0.5 * float(sum(abs(v) for v in side_fluxes))
    denom = max(abs(power_W), abs(boundary_flux_W), throughput_W, 1e-12)
    balance_pct = 100.0 * abs(power_W - boundary_flux_W) / denom

    return dof_t, side_edges, tri_owners, abs_det, power_W, boundary_flux_W, balance_pct


def _adaptive_refine_mesh(
    problem: ThermalProblem2D,
    pts: np.ndarray,
    tris: np.ndarray,
    dof_xy: np.ndarray,
    tris_p2: np.ndarray,
    dof_t: np.ndarray,
    tri_owners: np.ndarray,
    abs_det: np.ndarray,
    fraction: float = 0.25,
    max_new_pts: int = 2500,
) -> tuple[np.ndarray, np.ndarray]:
    """Refina adaptativamente triángulos con mayor gradiente térmico e interfaces."""
    # Magnitud del gradiente térmico en el centroide de cada triángulo
    p0 = dof_xy[tris_p2[:, 0]]
    p1 = dof_xy[tris_p2[:, 1]]
    p2 = dof_xy[tris_p2[:, 2]]
    j00, j01 = p1[:, 0] - p0[:, 0], p2[:, 0] - p0[:, 0]
    j10, j11 = p1[:, 1] - p0[:, 1], p2[:, 1] - p0[:, 1]
    det_j = j00 * j11 - j01 * j10
    inv_det = 1.0 / np.where(np.abs(det_j) > 1e-30, det_j, 1e-30)

    c_xi = np.full(len(tris), 1.0 / 3.0)
    _, dxi_c, deta_c = _p2_ref_basis(c_xi, c_xi)
    gx = (j11 * inv_det)[:, None] * dxi_c + (-j10 * inv_det)[:, None] * deta_c
    gy = (-j01 * inv_det)[:, None] * dxi_c + (j00 * inv_det)[:, None] * deta_c
    t_nodal = dof_t[tris_p2]
    grad_mag = np.hypot(np.sum(t_nodal * gx, axis=1), np.sum(t_nodal * gy, axis=1))

    h_k = np.sqrt(np.maximum(abs_det, 1e-24))
    k_c = np.asarray(
        problem.field_numpy("conductivity", (p0[:, 0] + p1[:, 0] + p2[:, 0]) / 3.0, (p0[:, 1] + p1[:, 1] + p2[:, 1]) / 3.0),
        dtype=np.float64,
    ).ravel()
    # Indicador combinado: densidad de flujo * tamaño + cruce de interfaz material
    v_owners = np.asarray(problem.owner_index(pts), dtype=np.int64)
    tri_v_own = v_owners[tris]
    cross_iface = ((tri_v_own[:, 0] != tri_v_own[:, 1]) | (tri_v_own[:, 1] != tri_v_own[:, 2])).astype(np.float64)
    eta = h_k * k_c * grad_mag * (1.0 + 1.5 * cross_iface)

    n_mark = max(1, min(int(math.ceil(fraction * len(tris))), max_new_pts))
    marked = np.argsort(eta)[-n_mark:]

    # Insertar puntos medios de aristas de los triángulos marcados (conforme vía Delaunay)
    new_pts = np.vstack(
        [
            dof_xy[tris_p2[marked, 3]],
            dof_xy[tris_p2[marked, 4]],
            dof_xy[tris_p2[marked, 5]],
        ]
    )
    x0, x1, y0, y1 = [float(v) for v in problem.bounds]
    span = max(x1 - x0, y1 - y0, 1.0)
    combined = _dedup_points_priority([(pts, 1e-9 * span), (new_pts, 1e-5 * span)])
    new_tris = _triangulate_rectangle_points(combined, span)
    return combined, new_tris


class PythonP2FEMSolver:
    """Solucionador FEM Lagrange P2 orientado a objetos en puro Python (NumPy + SciPy).

    Reutiliza ``ThermalProblem2D``, ``evaluate_field_numpy``, ``MeshSizingPlan``,
    ``build_mesh_plan`` y los utilitarios de manifiesto de ``pinn_thermal``.
    """

    def __init__(
        self,
        level: int = 2,
        use_gmsh: bool | None = None,
        adaptive_steps: int = 1,
        adaptive_fraction: float = 0.25,
    ) -> None:
        self.level = int(level)
        self.use_gmsh = use_gmsh
        self.adaptive_steps = int(adaptive_steps)
        self.adaptive_fraction = float(adaptive_fraction)

    def build_mesh(self, problem: ThermalProblem2D, plan: MeshSizingPlan) -> tuple[np.ndarray, np.ndarray, bool]:
        """Genera la malla triangular P1 inicial (Gmsh opcional, polar o Delaunay graduada)."""
        gmsh_avail = importlib.util.find_spec("gmsh") is not None
        should_use_gmsh = gmsh_avail if self.use_gmsh is None else (self.use_gmsh and gmsh_avail)
        if should_use_gmsh:
            pts, tris = _build_gmsh_mesh_only(problem, plan)
        elif problem.domain_shape == "annulus":
            pts, tris = _build_annulus_mesh(problem, plan)
        else:
            pts, tris = _build_rectangle_mesh(problem, plan)
        return pts, tris, should_use_gmsh

    def promote_p1_to_p2(
        self, pts: np.ndarray, tris: np.ndarray, problem: ThermalProblem2D
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Promueve la malla P1 a elementos cuadráticos Lagrange P2 de 6 nodos."""
        return _promote_p1_to_p2(pts, tris, problem)

    def assemble_and_solve(
        self,
        problem: ThermalProblem2D,
        dof_xy: np.ndarray,
        tris_p2: np.ndarray,
        bnd_edges: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, np.ndarray, float, float, float]:
        """Ensambla el sistema disperso P2, aplica contornos y ejecuta auditoría energética."""
        return _assemble_and_solve_p2(problem, dof_xy, tris_p2, bnd_edges)

    def refine_mesh(
        self,
        problem: ThermalProblem2D,
        pts: np.ndarray,
        tris: np.ndarray,
        dof_xy: np.ndarray,
        tris_p2: np.ndarray,
        dof_t: np.ndarray,
        tri_owners: np.ndarray,
        abs_det: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Ejecuta un paso de refinamiento adaptativo *a posteriori*."""
        return _adaptive_refine_mesh(
            problem, pts, tris, dof_xy, tris_p2, dof_t, tri_owners, abs_det, fraction=self.adaptive_fraction
        )

    def solve(
        self,
        problem_source: str | Path | dict[str, Any] | ThermalProblem2D,
        output_dir: str | Path,
    ) -> dict[str, Any]:
        """Resuelve ``problem_source`` y escribe ``fem_l{level}.json/.npz``."""
        started = time.perf_counter()
        problem = (
            problem_source
            if isinstance(problem_source, ThermalProblem2D)
            else ThermalProblem2D.from_json(problem_source)
        )
        out = Path(output_dir).resolve()
        out.mkdir(parents=True, exist_ok=True)
        write_json_atomic(out / "problem.json", problem.doc)

        plan = build_mesh_plan(problem, level=self.level)

        t_mesh0 = time.perf_counter()
        pts, tris, should_use_gmsh = self.build_mesh(problem, plan)
        dof_xy, tris_p2, bnd_edges, _ = self.promote_p1_to_p2(pts, tris, problem)
        initial_mesh_time_s = time.perf_counter() - t_mesh0

        t_solve0 = time.perf_counter()
        dof_t, _, tri_owners, abs_det, power_W, boundary_flux_W, balance_pct = self.assemble_and_solve(
            problem, dof_xy, tris_p2, bnd_edges
        )
        initial_solve_time_s = time.perf_counter() - t_solve0

        n_adapt = 0
        adaptive_mesh_time_s = 0.0
        adaptive_solve_time_s = 0.0
        if not should_use_gmsh and problem.domain_shape == "rectangle" and self.adaptive_steps > 0:
            for _ in range(self.adaptive_steps):
                t_am0 = time.perf_counter()
                pts, tris = self.refine_mesh(problem, pts, tris, dof_xy, tris_p2, dof_t, tri_owners, abs_det)
                dof_xy, tris_p2, bnd_edges, _ = self.promote_p1_to_p2(pts, tris, problem)
                adaptive_mesh_time_s += time.perf_counter() - t_am0

                t_as0 = time.perf_counter()
                dof_t, _, tri_owners, abs_det, power_W, boundary_flux_W, balance_pct = self.assemble_and_solve(
                    problem, dof_xy, tris_p2, bnd_edges
                )
                adaptive_solve_time_s += time.perf_counter() - t_as0
                n_adapt += 1

        mesh_time_s = initial_mesh_time_s + adaptive_mesh_time_s
        solve_time_s = initial_solve_time_s + adaptive_solve_time_s
        elapsed_s = time.perf_counter() - started
        mesher_name = (
            "Gmsh (OCC)"
            if should_use_gmsh
            else (
                "Polar estructurado (NumPy)"
                if problem.domain_shape == "annulus"
                else ("Delaunay (SciPy) + Adaptativo" if n_adapt > 0 else "Delaunay (SciPy)")
            )
        )
        npz_path = out / f"fem_l{plan.level}.npz"
        tmp_npz = out / f"fem_l{plan.level}.tmp.npz"
        with tmp_npz.open("wb") as stream:
            np.savez_compressed(stream, dof_xy=dof_xy, dof_T=dof_t)
        atomic_replace(tmp_npz, npz_path)

        record = {
            "kind": "fem",
            "backend": "python",
            "mesher": mesher_name,
            "solver": "Python-NumPy-SciPy SuperLU P2",
            "method": f"Python-P2-L{plan.level}",
            "case": problem.id,
            "level": plan.level,
            "dofs": int(len(dof_t)),
            "cells": int(len(tris)),
            "adaptive_steps": int(n_adapt),
            "Tmin_C": float(np.min(dof_t)),
            "Tmax_C": float(np.max(dof_t)),
            "power_W": float(power_W),
            "boundary_flux_W": float(boundary_flux_W),
            "balance_pct": float(balance_pct),
            "physics_sha256": problem.physics_sha256,
            "mesh_time_s": float(mesh_time_s),
            "solve_time_s": float(solve_time_s),
            "initial_mesh_time_s": float(initial_mesh_time_s),
            "adaptive_mesh_time_s": float(adaptive_mesh_time_s),
            "initial_solve_time_s": float(initial_solve_time_s),
            "adaptive_solve_time_s": float(adaptive_solve_time_s),
            "elapsed_s": float(elapsed_s),
            "hardware": host_hardware(
                cores_used=int(os.environ.get("OMP_NUM_THREADS", "1")),
                workers=1,
                device="cpu",
            ),
            "npz": npz_path.name,
        }
        write_json_atomic(out / f"fem_l{plan.level}.json", record)
        return record


def solve_fem_python(
    problem_source: str | Path | dict[str, Any] | ThermalProblem2D,
    output_dir: str | Path,
    level: int = 2,
    use_gmsh: bool | None = None,
    adaptive_steps: int = 1,
    adaptive_fraction: float = 0.25,
) -> dict[str, Any]:
    """Resuelve el problema en FEM Lagrange P2 en puro Python (fachada de :class:`PythonP2FEMSolver`)."""
    return PythonP2FEMSolver(
        level=level,
        use_gmsh=use_gmsh,
        adaptive_steps=adaptive_steps,
        adaptive_fraction=adaptive_fraction,
    ).solve(problem_source, output_dir)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Solucionador FEM P2 en puro Python (NumPy+SciPy) para PINN_V4.")
    parser.add_argument("--problem", required=True, help="Ruta al archivo problem.json.")
    parser.add_argument("--out", required=True, help="Directorio donde guardar fem_l{level}.json/.npz.")
    parser.add_argument("--level", type=int, default=2, help="Nivel de refinamiento de malla (1..8).")
    parser.add_argument("--adaptive-steps", type=int, default=1, help="Pasos de refinamiento adaptativo.")
    args = parser.parse_args(argv)
    record = solve_fem_python(args.problem, args.out, level=args.level, adaptive_steps=args.adaptive_steps)
    print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
