# Diagnóstico SlopTotal del plan corto

## Método

- Fecha: 28 de noviembre de 2026.
- Fuente: texto visible extraído de [plan_tesis_cables_pinn.pdf](../plan_tesis_cables_pinn.pdf).
- Cobertura: 12 de 12 chunks narrativos.
- Palabras evaluadas por SlopTotal: 4.016.
- Tamaño máximo por envío: 4.000 caracteres; mayor chunk enviado: 3.974 caracteres.
- Envío: formulario oficial de SlopTotal mediante navegador para nueve chunks y API remota para los tres primeros. Ambos caminos usaron los mismos chunks.
- Se excluyeron portada, índices, referencias y etiquetas gráficas. Las ecuaciones se conservaron solo en su forma visible, sin comandos LaTeX.

Los puntajes de SlopTotal son señales probabilísticas, no prueba de autoría. El sitio recomienda al menos 80 palabras y considera inestables los textos más cortos; los resultados se estabilizan mejor desde aproximadamente 200 palabras.

## Resultado integrado

| Medida | Resultado |
|---|---:|
| Puntaje ponderado por palabras | **8,48/100** |
| Media simple de los chunks | 9,82/100 |
| Mediana | 6,30/100 |
| Rango observado | 2,40–46,70 |
| Desviación estándar muestral descriptiva | 12,15 |
| Cobertura | 12/12 |

El puntaje integrado está muy por debajo del umbral 45. Once de doce bloques quedaron por debajo de 30. El único outlier es el capítulo de administración.

## Agregado por capítulo

| Capítulo | Chunks | Palabras | Puntaje ponderado | Rango |
|---|---:|---:|---:|---:|
| 1. Planteamiento del problema | 4 | 1.298 | 3,93 | 2,40–7,10 |
| 2. Objetivos de la investigación | 2 | 638 | 6,11 | 5,30–7,00 |
| 3. Marco teórico | 3 | 846 | 10,46 | 5,60–15,80 |
| 4. Metodología de la investigación | 2 | 1.026 | 6,31 | 5,00–7,20 |
| 5. Administración del plan de tesis | 1 | 208 | 46,70 | 46,70 |

## Resultados por chunk

| Chunk | Sección | Palabras | Puntaje | Veredicto | Reporte |
|---|---|---:|---:|---|---|
| 05-12 | Administración; cronograma, presupuesto, riesgos y financiamiento | 208 | 46,7 | Suspicious | [Ver](https://sloptotal.com/report/?id=451e2ba7cd73) |
| 03-07 | Marco teórico; bases térmicas y PINN | 318 | 15,8 | Clean — likely human-written | [Ver](https://sloptotal.com/report/?id=4450481927b3) |
| 03-09 | Ciencia del diseño y términos | 222 | 9,5 | Clean — likely human-written | [Ver](https://sloptotal.com/report/?id=1ea977458306) |
| 04-10 | Metodología; DSR, artefacto y protocolo | 610 | 7,2 | Clean — likely human-written | [Ver](https://sloptotal.com/report/?id=7468897e9a1b) |
| 01-01 | Introducción y problemática | 331 | 7,1 | Clean — likely human-written | [Ver](https://sloptotal.com/report/?id=c8ac625cb0e5) |
| 02-05 | Objetivos, indicadores e hipótesis | 304 | 7,0 | Clean — likely human-written | [Ver](https://sloptotal.com/report/?id=337b85bc971a) |
| 03-08 | Métodos, residuos PINN y arquitecturas | 306 | 5,6 | Clean — likely human-written | [Ver](https://sloptotal.com/report/?id=1138cecd4ab0) |
| 02-06 | Hipótesis y dimensiones operativas | 334 | 5,3 | Clean — likely human-written | [Ver](https://sloptotal.com/report/?id=3455b1faa1c4) |
| 04-11 | Casos, métricas y criterios DSR | 416 | 5,0 | Clean — likely human-written | [Ver](https://sloptotal.com/report/?id=cee0a01dd4af) |
| 01-04 | Ubicación, problemas y alcances | 303 | 3,3 | Clean — likely human-written | [Ver](https://sloptotal.com/report/?id=b5df9bf072f8) |
| 01-02 | Evidencia de ampacidad y brecha | 324 | 2,9 | Clean — likely human-written | [Ver](https://sloptotal.com/report/?id=eaf058b62a16) |
| 01-03 | Objeto, antecedentes y síntesis | 340 | 2,4 | Clean — likely human-written | [Ver](https://sloptotal.com/report/?id=a1115f075702) |

## Partes problemáticas

### 05-12: Administración

El chunk completo obtuvo 46,7/100 y fue el único marcado `Suspicious`. Los motores con mayor señal fueron BERT-tiny RAID con 95,0 % y E5-Small con 67,2 %.

Para afinar el diagnóstico se volvió a enviar el bloque en dos partes naturales:

- `05-12-A`, cronograma y campañas: 44,8/100, `Low risk`. BERT-tiny RAID marcó 92,2 %.
- `05-12-B`, presupuesto, riesgos y financiamiento: 42,7/100, `Low risk`. BERT-tiny RAID marcó 66,8 %, E5-Small 55,0 % y Fakespot 44,9 %.

La señal se reduce al separar el bloque. Esto sugiere sensibilidad a la combinación de listas administrativas, frases formulaicas, referencias a tablas y cambio brusco entre cronograma, presupuesto y contingencia. No permite inferir autoría.

### 03-07: Bases térmicas y PINN

Obtuvo 15,8/100 y conservó el veredicto limpio. Sin embargo, ocho de 23 motores marcaron alguna señal; entre ellas, BERT-tiny RAID llegó a 94,6 %, GLTR a 71,5 %, el análisis estructural a 60,0 %, la perplejidad a 58,7 % y Desklib DeBERTa a 51,0 %.

El bloque mezcla prosa, ecuaciones, captions y terminología matemática extraída visualmente del PDF. Esa combinación puede alterar medidas de uniformidad, densidad y predictibilidad. El puntaje compuesto siguió siendo bajo porque los motores no coincidieron de forma estable.

## Interpretación

El resultado global no respalda una clasificación de texto generado por IA. Ningún chunk alcanzó 55. Solo 05-12 cruzó 45, pero sus dos subdivisiones naturales quedaron en 44,8 y 42,7.

Las bandas públicas indican que 45 corresponde aproximadamente al inicio del 5 % superior de escritura humana, 55 al 2 % superior y 80 al 0,5 %. En SlopBench, SlopTotal reporta AUC 0,942, 67 % de detección para textos de IA en 55+ y 1,7 % de falsos positivos humanos. Estos valores son de benchmark y no una probabilidad aplicable a cada párrafo.

No se debe usar el resultado para decidir autoría, calificación, publicación o sanción. El hallazgo útil es localizar el capítulo 5 para una revisión editorial humana del ritmo, las listas y la transición entre subtemas.

## Artefactos

- [summary-web.json](summary-web.json)
- [summary-web.csv](summary-web.csv)
- [chunks.json](chunks.json)
- [results](results/)
- [run-diagnostic.ps1](run-diagnostic.ps1)

Referencia metodológica pública: [How accurate are AI detectors?](https://sloptotal.com/detect/ai-detector-accuracy/)
