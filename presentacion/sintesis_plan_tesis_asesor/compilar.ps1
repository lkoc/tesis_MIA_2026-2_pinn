$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$texFile = "presentacion_sintesis_plan_tesis.tex"

pdflatex -interaction=nonstopmode -halt-on-error $texFile
pdflatex -interaction=nonstopmode -halt-on-error $texFile

Get-ChildItem -File -Path $PSScriptRoot -Include "*.aux", "*.log", "*.nav", "*.out", "*.snm", "*.toc" |
    Remove-Item -Force

Write-Host "PDF generado: $(Join-Path $PSScriptRoot 'presentacion_sintesis_plan_tesis.pdf')"
