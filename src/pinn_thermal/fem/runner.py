"""Adaptador multiplataforma para resolver referencias FEM P2 (FEniCSx o puro Python).

Detecta automáticamente si ``pinn_thermal`` se ejecuta en **Windows**, **WSL**,
**Linux nativo** o **macOS**, localiza un intérprete FEniCSx operativo (sin
depender de rutas fijas de usuario) y, cuando FEniCSx no está disponible, utiliza
automáticamente el solucionador FEM P2 en puro Python (:mod:`pinn_thermal.fem.python_solver`).

Variables de entorno soportadas:
- ``PINN_V4_FEM_MODE``: ``auto`` (defecto), ``native``, ``native_subprocess``,
  ``wsl``, ``docker`` o ``python``.
- ``PINN_V4_WSL_DISTRO``: distribución WSL (si se omite, se autodetecta).
- ``PINN_V4_FEM_PYTHON``: ruta del intérprete Python con ``dolfinx`` + ``gmsh``.
- ``PINN_V4_FEM_DOCKER_IMAGE``: imagen Docker alternativa (defecto ``dolfinx/dolfinx:stable``).
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any

from pinn_thermal.core.artifact import SolutionArtifact
from pinn_thermal.core.manifest import write_json_atomic
from pinn_thermal.core.problem import ThermalProblem2D, load_problem

DEFAULT_WSL_DISTRO: str = "Ubuntu"
DEFAULT_WSL_PYTHON: str = "/home/lkoc/miniforge3/envs/fenicsx/bin/python"
DEFAULT_DOCKER_IMAGE: str = "dolfinx/dolfinx:stable"


def windows_to_wsl_path(path: str | Path) -> str:
    """Convierte una ruta de Windows (``C:\\...``) a ruta montada WSL (``/mnt/c/...``)."""
    resolved = Path(path).resolve()
    text = str(resolved)
    if len(text) >= 2 and text[1] == ":":
        drive = text[0].lower()
        rest = text[2:].replace("\\", "/").lstrip("/")
        return f"/mnt/{drive}/{rest}"
    return text.replace("\\", "/")


def _is_running_in_wsl() -> bool:
    if platform.system() != "Linux":
        return False
    if os.environ.get("WSL_DISTRO_NAME") or os.environ.get("WSL_INTEROP"):
        return True
    try:
        proc_ver = Path("/proc/version").read_text(encoding="utf-8", errors="ignore").lower()
        return "microsoft" in proc_ver or "wsl" in proc_ver
    except OSError:
        return False


def detect_runtime_environment() -> dict[str, Any]:
    """Detecta el sistema operativo de ejecución y las capacidades FEM disponibles."""
    sys_name = platform.system()
    is_windows = sys_name == "Windows"
    is_wsl = _is_running_in_wsl()
    is_linux = sys_name == "Linux" and not is_wsl
    is_macos = sys_name == "Darwin"
    os_kind = "windows" if is_windows else ("wsl" if is_wsl else ("linux" if is_linux else ("macos" if is_macos else sys_name.lower())))
    return {
        "os": os_kind,
        "is_windows": is_windows,
        "is_wsl": is_wsl,
        "is_linux": is_linux,
        "is_macos": is_macos,
        "has_native_dolfinx": importlib.util.find_spec("dolfinx") is not None,
        "has_gmsh": importlib.util.find_spec("gmsh") is not None,
        "has_wsl_exe": bool(is_windows and shutil.which("wsl.exe") is not None),
        "has_docker": shutil.which("docker") is not None,
        "has_python_fem": True,
        "python": sys.executable,
    }


def _decode_wsl_output(raw: bytes) -> str:
    if not raw:
        return ""
    if b"\x00" in raw:
        return raw.decode("utf-16-le", errors="ignore")
    return raw.decode("utf-8", errors="ignore")


def _list_wsl_distros() -> list[str]:
    try:
        proc = subprocess.run(["wsl.exe", "-l", "-q"], capture_output=True, timeout=10)
        if proc.returncode != 0:
            return []
        lines = [_l.strip().lstrip("\ufeff") for _l in _decode_wsl_output(proc.stdout).splitlines()]
        return [d for d in lines if d and not d.lower().startswith("docker-desktop")]
    except Exception:
        return []


def _candidate_unix_pythons(explicit: str | None = None) -> list[str]:
    cands: list[str] = []
    if explicit:
        cands.append(explicit)
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        cands.append(f"{conda_prefix}/bin/python")
    for base in ("miniforge3", "mambaforge", "miniconda3", "micromamba"):
        cands.append(f"$HOME/{base}/envs/fenicsx/bin/python")
        cands.append(f"/opt/conda/envs/fenicsx/bin/python")
    cands.extend(["python3", "python"])
    seen: set[str] = set()
    return [c for c in cands if not (c in seen or seen.add(c))]


class FEniCSxAdapter:
    """Lanzador unificado para obtener soluciones de referencia P2 (FEniCSx o puro Python)."""

    def __init__(
        self,
        mode: str | None = None,
        wsl_distro: str | None = None,
        fem_python: str | None = None,
        docker_image: str | None = None,
    ) -> None:
        self.mode = mode or os.environ.get("PINN_V4_FEM_MODE", "auto")
        self.wsl_distro = wsl_distro or os.environ.get("PINN_V4_WSL_DISTRO")
        self.fem_python = fem_python or os.environ.get("PINN_V4_FEM_PYTHON")
        self.docker_image = docker_image or os.environ.get("PINN_V4_FEM_DOCKER_IMAGE", DEFAULT_DOCKER_IMAGE)
        self._src_root = Path(__file__).resolve().parents[2]
        self._resolved_wsl: tuple[str, str] | None = None
        self._resolved_unix_python: str | None = None

    def _probe_unix_python(self, py_cmd: str) -> str | None:
        expanded = os.path.expandvars(os.path.expanduser(py_cmd))
        try:
            proc = subprocess.run(
                [expanded, "-c", "import dolfinx, gmsh"],
                capture_output=True,
                text=True,
                timeout=12,
            )
            return expanded if proc.returncode == 0 else None
        except Exception:
            return None

    def _probe_wsl(self) -> tuple[str, str] | None:
        if self._resolved_wsl is not None:
            return self._resolved_wsl
        distros = [self.wsl_distro] if self.wsl_distro else []
        for d in _list_wsl_distros():
            if d not in distros:
                distros.append(d)
        if not distros:
            distros = [DEFAULT_WSL_DISTRO]
        # Priorizar distros Ubuntu* si no se especificó una
        if not self.wsl_distro:
            distros.sort(key=lambda d: (0 if d.lower().startswith("ubuntu") else 1, d))

        py_cands = _candidate_unix_pythons(self.fem_python or DEFAULT_WSL_PYTHON)
        cands_joined = " ".join(f'"{c}"' for c in py_cands)
        probe_script = (
            f'for p in {cands_joined}; do '
            'eval "p_exp=$p"; '
            '[ -x "$p_exp" ] || p_exp="$(command -v "$p_exp" 2>/dev/null || true)"; '
            '[ -n "$p_exp" ] && "$p_exp" -c "import dolfinx, gmsh" >/dev/null 2>&1 && { echo "$p_exp"; exit 0; }; '
            'done; exit 1'
        )
        for distro in distros:
            try:
                proc = subprocess.run(
                    ["wsl.exe", "-d", distro, "--", "sh", "-c", probe_script],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    resolved_py = proc.stdout.strip().splitlines()[-1].strip()
                    self._resolved_wsl = (distro, resolved_py)
                    return self._resolved_wsl
            except Exception:
                continue
        return None

    def detect_backend(self) -> str:
        """Determina el mecanismo de ejecución disponible (``native``, ``native_subprocess``, ``wsl``, ``docker`` o ``python``)."""
        if self.mode != "auto":
            return self.mode
        env = detect_runtime_environment()
        if env["has_native_dolfinx"] and env["has_gmsh"]:
            return "native"
        if env["is_linux"] or env["is_wsl"] or env["is_macos"]:
            for py_cmd in _candidate_unix_pythons(self.fem_python):
                found = self._probe_unix_python(py_cmd)
                if found is not None:
                    self._resolved_unix_python = found
                    return "native_subprocess"
        if env["is_windows"] and env["has_wsl_exe"]:
            if self._probe_wsl() is not None:
                return "wsl"
        if env["has_docker"]:
            try:
                proc = subprocess.run(
                    ["docker", "image", "inspect", self.docker_image],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if proc.returncode == 0:
                    return "docker"
            except Exception:
                pass
        return "python"

    def is_available(self) -> dict[str, Any]:
        """Comprueba si el backend FEM configurado responde correctamente."""
        env = detect_runtime_environment()
        backend = self.detect_backend()
        try:
            if backend == "native":
                return {
                    "available": bool(env["has_native_dolfinx"] and env["has_gmsh"]),
                    "backend": "native",
                    "runtime": env["os"],
                    "python": sys.executable,
                }
            if backend == "native_subprocess":
                py_path = self._resolved_unix_python or self._probe_unix_python(self.fem_python or "python3")
                return {
                    "available": py_path is not None,
                    "backend": "native_subprocess",
                    "runtime": env["os"],
                    "python": py_path,
                }
            if backend == "wsl":
                resolved = self._probe_wsl()
                if resolved is not None:
                    distro, py_cmd = resolved
                    return {
                        "available": True,
                        "backend": "wsl",
                        "runtime": env["os"],
                        "distro": distro,
                        "python": py_cmd,
                    }
                return {
                    "available": False,
                    "backend": "wsl",
                    "runtime": env["os"],
                    "distro": self.wsl_distro or DEFAULT_WSL_DISTRO,
                    "python": self.fem_python or DEFAULT_WSL_PYTHON,
                }
            if backend == "docker":
                proc = subprocess.run(
                    ["docker", "image", "inspect", self.docker_image],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                return {
                    "available": proc.returncode == 0,
                    "backend": "docker",
                    "runtime": env["os"],
                    "image": self.docker_image,
                }
            if backend == "python":
                return {
                    "available": True,
                    "backend": "python",
                    "runtime": env["os"],
                    "python": sys.executable,
                    "has_gmsh": env["has_gmsh"],
                }
        except Exception as exc:
            return {"available": False, "backend": backend, "runtime": env["os"], "error": str(exc)}
        return {"available": False, "backend": backend, "runtime": env["os"]}

    def solve(
        self,
        problem_source: str | Path | dict[str, Any] | ThermalProblem2D,
        output_dir: str | Path,
        level: int = 2,
        reuse_if_valid: bool = True,
    ) -> SolutionArtifact:
        """Ejecuta el solucionador FEM sobre ``problem_source`` y devuelve su ``SolutionArtifact``."""
        problem = load_problem(problem_source)
        out = Path(output_dir).resolve()
        out.mkdir(parents=True, exist_ok=True)
        prob_json = out / "problem.json"
        write_json_atomic(prob_json, problem.doc)

        backend = self.detect_backend()
        fem_json = out / f"fem_l{int(level)}.json"
        if reuse_if_valid and fem_json.is_file() and fem_json.with_suffix(".npz").is_file():
            art = SolutionArtifact.load(fem_json)
            cached_backend = art.result.get("backend", "fenicsx")
            want_python = backend == "python"
            if art.result.get("physics_sha256") == problem.physics_sha256 and ((cached_backend == "python") == want_python):
                return art

        if backend == "native":
            from pinn_thermal.fem.worker import solve_fem_problem

            solve_fem_problem(prob_json, out, level=level)
            return SolutionArtifact.load(fem_json)

        if backend == "native_subprocess":
            py_path = self._resolved_unix_python or self._probe_unix_python(self.fem_python or "python3")
            if py_path is None:
                raise RuntimeError("No se encontró un intérprete Python nativo con dolfinx y gmsh.")
            env_sub = dict(os.environ)
            env_sub["PYTHONPATH"] = f"{self._src_root}:{env_sub.get('PYTHONPATH', '')}".rstrip(":")
            env_sub["OMP_NUM_THREADS"] = "1"
            env_sub["OPENBLAS_NUM_THREADS"] = "1"
            proc = subprocess.run(
                [py_path, "-m", "pinn_thermal.fem.worker", "--problem", str(prob_json), "--out", str(out), "--level", str(int(level))],
                env=env_sub,
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Falló FEniCSx nativo ({py_path}, rc={proc.returncode}):\n{proc.stderr}")
            return SolutionArtifact.load(fem_json)

        if backend == "wsl":
            resolved = self._probe_wsl()
            distro = resolved[0] if resolved else (self.wsl_distro or DEFAULT_WSL_DISTRO)
            py_cmd = resolved[1] if resolved else (self.fem_python or DEFAULT_WSL_PYTHON)
            wsl_src = windows_to_wsl_path(self._src_root)
            wsl_prob = windows_to_wsl_path(prob_json)
            wsl_out = windows_to_wsl_path(out)
            cmd = [
                "wsl.exe",
                "-d",
                distro,
                "--",
                "bash",
                "-lc",
                f'PYTHONPATH="{wsl_src}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "{py_cmd}" -m pinn_thermal.fem.worker --problem "{wsl_prob}" --out "{wsl_out}" --level {int(level)}',
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                oom_hint = " (posible OOM/SIGKILL en WSL2)" if proc.returncode in (137, -9) else ""
                raise RuntimeError(
                    f"Falló la ejecución FEniCSx en WSL ({distro}, returncode={proc.returncode}){oom_hint}:\n"
                    f"STDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
                )
            return SolutionArtifact.load(fem_json)

        if backend == "docker":
            mount_src = str(self._src_root.resolve())
            mount_out = str(out)
            cmd = [
                "docker",
                "run",
                "--rm",
                "-v",
                f"{mount_src}:/pinn_src:ro",
                "-v",
                f"{mount_out}:/pinn_out",
                "-e",
                "PYTHONPATH=/pinn_src",
                self.docker_image,
                "python3",
                "-m",
                "pinn_thermal.fem.worker",
                "--problem",
                "/pinn_out/problem.json",
                "--out",
                "/pinn_out",
                "--level",
                str(int(level)),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                oom_hint = " (posible OOM/SIGKILL en Docker)" if proc.returncode in (137, -9) else ""
                raise RuntimeError(
                    f"Falló la ejecución FEniCSx en Docker (returncode={proc.returncode}){oom_hint}:\n{proc.stderr}"
                )
            return SolutionArtifact.load(fem_json)

        if backend == "python":
            from pinn_thermal.fem.python_solver import solve_fem_python

            solve_fem_python(prob_json, out, level=level)
            return SolutionArtifact.load(fem_json)

        raise ValueError(
            f"Modo FEM desconocido: {backend!r}; elija entre 'auto', 'native', 'native_subprocess', 'wsl', 'docker', 'python'."
        )


FEMAdapter = FEniCSxAdapter
