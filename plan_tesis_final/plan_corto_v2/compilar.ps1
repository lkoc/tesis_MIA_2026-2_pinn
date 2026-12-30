Set-StrictMode -Version Latest
Set-Location $PSScriptRoot

latexmk -lualatex -interaction=nonstopmode -halt-on-error plan_tesis_cables_pinn.tex
exit $LASTEXITCODE
