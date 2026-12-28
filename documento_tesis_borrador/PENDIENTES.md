# Estado de pendientes del borrador de tesis

**Última actualización:** diciembre de 2026.

Todos los hitos técnicos, experimentales y documentales de la tesis se encuentran completados y verificados:

1. **Verificación y campaña multi-etapa (`src/pinn_thermal/`):** 10 arquitecturas principales evaluadas sobre 29 casos auditados (435 corridas en Etapa 3/4A y 24 corridas largas en Etapa 4B), con selección física sistemática y puntaje multicriterio `Score_total` / `S_acum`.
2. **Validación paramétrica externa (CYMCAP 231 kV):** 420 configuraciones externas evaluadas en espacio 9D (`V1`–`V4`) con pruebas estadísticas Friedman, Wilcoxon–Holm, Bootstrap y TOPSIS.
3. **Optimización tecnoeconómica CAPEX+OPEX a 25 años:** Ejecutada con algoritmos clásicos (`SLSQP`, `Nelder-Mead`) y evolutivos (`GA`, `DE`) sobre el sustituto ganador `V4_Warm9D_Hybrid_NoIEC`.
4. **Compilación LaTeX:** `tesis.tex` compila sin errores (`lualatex` + `biber` + 2 pasadas `lualatex`), con todas las referencias bibliográficas, tablas, figuras y anexos resueltos.
