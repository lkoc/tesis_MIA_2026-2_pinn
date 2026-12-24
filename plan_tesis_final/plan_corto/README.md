# Plan corto - PINN y ampacidad de cables enterrados

Esta carpeta contiene una versión breve autocontenida del plan de tesis.

## Contenido

- Mantiene los cinco capítulos institucionales y la matriz de consistencia.
- Conserva las figuras, tablas y fórmulas necesarias para explicar el problema, el artefacto y la metodología.
- Conserva las referencias bibliográficas de la versión larga y todas las claves citadas.
- El archivo principal es `plan_tesis_cables_pinn.tex`.
- La salida prevista es `plan_tesis_cables_pinn.pdf`.

## Compilación

Desde PowerShell:

```powershell
cd "c:\usr\ths_mia_fiis\tesis_MIA_2026-2_pinn\plan_tesis_final\plan_corto"
.\compilar.ps1
```

O directamente:

```powershell
latexmk -lualatex -interaction=nonstopmode -halt-on-error plan_tesis_cables_pinn.tex
```

La carpeta incluye tipografía Poppins, imágenes, capítulos, matriz de consistencia y bibliografía necesarias para compilar sin depender de archivos del plan largo.
