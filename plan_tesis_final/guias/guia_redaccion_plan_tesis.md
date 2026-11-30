# Guía de redacción del plan de tesis

Esta guía define el estilo de redacción que debe seguir el documento `plan_tesis_cables_pinn.tex`. Su objetivo es mantener una escritura clara, directa y trazable.

La guía sirve para dos usos. Primero, orienta a una persona que revisa el texto. Segundo, funciona como instrucción de estilo para un LLM que deba redactar, corregir o reescribir fragmentos del plan.

## Numeración y tabla de contenido

El documento LaTeX debe usar tres niveles numéricos (`\section`, `\subsection`, `\subsubsection`) y un cuarto nivel con numeración por letras. El cuarto nivel se implementa como `\paragraph` y debe mostrarse como `a)`, `b)`, `c)` en el texto y en el índice.

- Asegurarse de que el preámbulo incluya `\setcounter{tocdepth}{4}` y `\setcounter{secnumdepth}{4}` para que los cuatro niveles aparezcan en el TOC y estén numerados.
- El formato de `\paragraph` usado en el preámbulo debe forzar la numeración en letras mediante `\renewcommand\theparagraph{\alph{paragraph})}`.
- En los fragmentos que un LLM genere, respetar este esquema: usar `\paragraph` para subdividir hasta el cuarto nivel y numerar con letras entre paréntesis de cierre.

Ejemplo de configuración (preambulo):

```tex
% Incluir hasta cuarto nivel en el índice y numeración de secciones
\setcounter{tocdepth}{4}
\setcounter{secnumdepth}{4}
% Numeración de cuarto nivel por letras
\renewcommand\theparagraph{\alph{paragraph})}
\titleformat{\paragraph}{\normalfont\bfseries}{\theparagraph}{0.75em}{}
```

Ver la implementación en [Plan/plan_tesis_cables_pinn.tex](Plan/plan_tesis_cables_pinn.tex).

## Regla Maestra

La redacción debe ser académica, técnica y formal, pero tan simple como sea posible. El texto debe estar siempre en tercera persona.

La forma preferida es impersonal o institucional:

- `La investigación analiza...`
- `El estudio propone...`
- `La investigación evalúa...`
- `El análisis compara...`
- `El artefacto permite...`
- `Se observa...`
- `Se evaluará...`

No usar primera persona ni segunda persona:

- no usar `yo`, `mi`, `me`, `nosotros`, `nuestro`, `nuestra`, `presentamos`, `analizamos`.
- no usar `tú`, `usted`, `ustedes`, `debes`, `puedes`.
- no dirigirse al lector.

## Autorreferencia Académica

Evitar la repetición de frases como `en esta tesis` cuando el sujeto real pueda ser más específico. La expresión no es incorrecta, pero su uso excesivo vuelve el texto autorreferencial y menos discursivo.

Preferir:

- `Esta investigación...` cuando se hable del proceso investigativo.
- `El estudio...` cuando se hable del alcance, la metodología o la evaluación.
- `El análisis...` cuando se hable de comparaciones, interpretación o resultados.
- `El modelo...` o `el artefacto...` cuando se hable de la herramienta construida.
- Formas impersonales como `se evaluará`, `se registrará`, `se comparará` cuando el énfasis esté en la acción metodológica.

Ejemplos:

Antes:

> En esta tesis, FEM funciona como referencia de campo.

Después:

> FEM funcionará como referencia numérica convergente del campo térmico.

Antes:

> En esta tesis se medirá la temperatura del sistema.

Después:

> El estudio calculará y comparará la temperatura mediante casos analíticos, bibliográficos y computacionales.

## Uso Como Skill Para LLM

Cuando un LLM use esta guía, debe aplicar estas reglas antes de generar el texto:

1. Conservar el contenido técnico, las citas, las etiquetas LaTeX, las fórmulas y los datos numéricos.
2. Reescribir en tercera persona, con tono académico, técnico y formal.
3. Mantener lenguaje simple, directo y preciso.
4. Mantener oraciones de hasta 45 palabras, con una tolerancia de 5 palabras si la idea no debe truncarse.
5. Usar conectores para mostrar causa, contraste, secuencia o consecuencia.
6. No inventar citas, datos, resultados ni fuentes.
7. No agregar referencias de estilo al archivo `.bib` ni al documento de tesis.
8. No convertir una afirmación débil en una conclusión fuerte.
9. No usar adjetivos valorativos si no existe criterio o evidencia.
10. Revisar que cada párrafo tenga una función: contexto, problema, evidencia, análisis, método, resultado esperado o límite.
11. Mantener redacción discursiva, con unidad temática, coherencia, cohesión y propósito comunicativo claro.
12. Verificar que toda figura tenga fuente en el caption.
13. Usar referencias cruzadas internas cuando ayuden a conectar capítulos, secciones, figuras, tablas o anexos.
14. Incluir una apertura y un cierre discursivo en cada capítulo; en secciones extensas, aplicar la misma regla.
15. Evitar sangría en el primer renglón de los párrafos.
16. Agregar nuevas fuentes solo si son necesarias; deben existir realmente y tener URL, DOI o ISBN verificado.
17. Evitar autorreferencias repetidas como `en esta tesis`; preferir `esta investigación`, `el estudio`, `el análisis`, `el modelo`, `el artefacto` o formas impersonales según el sujeto lógico.
18. No llamar `mediciones` a cálculos, estimaciones, registros computacionales o valores tomados de fuentes bibliográficas si no existe levantamiento directo de campo.
19. Aplicar los criterios de `Redacción natural y afirmativa`: declarar decisiones, concentrar los límites reales, evitar disculpas metodológicas y usar negaciones solo cuando aporten precisión.
20. Usar `antes de` para una secuencia temporal real, no para una cautela anticipada; usar dos puntos y conectores solo cuando cumplan una función lógica.
21. No alterar límites, cifras, criterios ni incertidumbres para mejorar un puntaje de detector. La calidad humana del texto se evalúa por claridad, verdad, trazabilidad y coherencia.

Salida esperada del LLM:

- texto corregido en español académico.
- redacción en tercera persona.
- párrafos proporcionados, sin fragmentación innecesaria.
- citas técnicas conservadas.
- sin explicación externa, salvo que se pida una justificación de cambios.

## Enfoque operacional por loops y agentes para LLMs

La guía de redacción puede usarse no solo como lista de reglas, sino como un flujo de trabajo repetible para un LLM. Este enfoque mejora la consistencia de la redacción y reduce la probabilidad de que el modelo cambie el sentido del texto.

### Loop 1: Comprensión del bloque a redactar

Objetivo: identificar qué debe decir la sección, qué ideas debe sostener y qué elementos técnicos deben conservarse.

Tareas:
- leer el contenido fuente o el borrador previo;
- identificar la idea principal del párrafo o sección;
- detectar datos, citas, fórmulas, etiquetas LaTeX y restricciones formales.

Salida esperada:
- una versión breve de la intención del bloque y de sus elementos no negociables.

### Loop 2: Planificación del texto

Objetivo: decidir cómo se organizará la redacción antes de escribir.

Tareas:
- ordenar las ideas en secuencia lógica;
- separar contexto, problema, evidencia, análisis y conclusión;
- asignar la función de cada párrafo.

Salida esperada:
- un esquema mínimo de redacción para el bloque.

### Loop 3: Redacción del bloque

Objetivo: producir el texto en el registro académico, técnico y formal definido por esta guía.

Tareas:
- escribir en tercera persona y con lenguaje claro;
- mantener las citas, fórmulas y etiquetas LaTeX;
- respetar la longitud de oraciones y párrafos recomendada.

Salida esperada:
- un texto coherente, formal y alineado con el contenido técnico.

### Loop 4: Revisión y corrección

Objetivo: detectar problemas de estilo, lógica y trazabilidad antes de aceptar el texto.

Tareas:
- verificar que las ideas estén conectadas;
- confirmar que no haya frases ambiguas, adjetivos no justificados o referencias débiles;
- revisar que la redacción conserve el sentido técnico del contenido original.

Salida esperada:
- una versión revisada y más robusta del bloque.

### Loop 5: Integración y cierre

Objetivo: incorporar el bloque en el documento sin romper la continuidad del texto.

Tareas:
- revisar transiciones entre párrafos y secciones;
- asegurar que el hilo conductor se mantenga;
- ajustar apertura y cierre cuando corresponda.

Salida esperada:
- una versión del texto lista para integrarse al documento completo.

### Roles de agente recomendados

Para facilitar el uso por un LLM, conviene pensar en roles temporales de trabajo:

- Agente de contenido: conserva la información técnica y la intención del texto.
- Agente de estilo: aplica la redacción académica, formal y en tercera persona.
- Agente de lógica: organiza ideas, párrafos y secuencias argumentativas.
- Agente de revisión: detecta incoherencias, sobreexplicaciones y desviaciones del sentido.
- Agente de trazabilidad: verifica que las citas, referencias cruzadas y fórmulas sigan siendo correctas.

Este enfoque permite que el LLM trabaje por ciclos cortos y controlados, en lugar de intentar corregir todo el documento de una vez.

## Marco de revisión

Cada sección debe revisarse con cinco acciones: pensar, organizar, relacionar ideas, argumentar y comunicar. Estas acciones permiten controlar la lógica antes de corregir solo palabras.

### Pensar

Antes de escribir, definir qué se quiere demostrar, qué evidencia existe y cuál es la idea principal. También se debe separar lo que puede concluirse de lo que todavía es un supuesto.

Preguntas guía:

- ¿Qué debe demostrar la sección?
- ¿Qué evidencia sostiene la afirmación?
- ¿Cuál es la idea principal?
- ¿Qué conclusión es válida con la evidencia disponible?

### Organizar

Las ideas deben seguir una secuencia lógica. No basta con tener buenas ideas; deben aparecer en un orden que permita seguir el razonamiento.

Secuencia recomendada:

1. Problema.
2. Evidencia.
3. Análisis.
4. Conclusión.

La matriz de consistencia funciona como organizador central. Por tanto, debe alinear problema, objetivos, hipótesis, variables, evidencia y controles.

### Relacionar Ideas

Las ideas no deben aparecer como frases independientes. Cada oración debe conectarse con la anterior mediante una relación clara.

Relaciones esperadas:

- causa y efecto.
- comparación.
- contraste.
- secuencia.
- consecuencia.

Los conectores ayudan a mostrar esas relaciones. Deben usarse cuando aclaran la lógica, no como relleno.

### Argumentar

Toda afirmación técnica debe estar sustentada. La argumentación convierte una opinión en una conclusión defendible.

Evitar frases como:

> Este algoritmo es mejor.

Preferir una afirmación que responda:

- ¿Por qué?
- ¿Con qué evidencia?
- ¿Comparado con qué?
- ¿En qué condiciones?

### Comunicar

El razonamiento debe expresarse con lenguaje claro, preciso, objetivo, coherente y conciso. La gramática, el vocabulario y el estilo hacen visible la lógica del texto.

Un texto bien escrito no necesariamente está bien razonado. Por tanto, primero se revisa la lógica y luego se pule la forma.

## Redacción Discursiva

El documento debe tener estilo discursivo. Esto significa que el texto no debe leerse como una lista de ideas aisladas, sino como una explicación organizada alrededor de un tema central.

La redacción discursiva exige seis elementos:

- unidad temática.
- coherencia.
- cohesión.
- intencionalidad comunicativa.
- adecuación al público y al contexto.
- integración de tipos de redacción.

### Unidad Temática

Cada capítulo, sección y párrafo debe girar alrededor del problema central: estimar la temperatura y la ampacidad de cables eléctricos enterrados en entornos térmicamente heterogéneos mediante un artefacto PINN verificable.

Las partes del texto deben contribuir al desarrollo de esa idea. Si un párrafo no explica el problema, la evidencia, el método, el artefacto, la evaluación o el alcance, debe revisarse.

### Coherencia

Las ideas deben organizarse de manera lógica y ordenada. El lector debe poder seguir esta ruta general:

1. sistema físico.
2. problema térmico.
3. brecha de representación.
4. propuesta PINN.
5. objetivos e hipótesis.
6. metodología DSR.
7. evidencia, métricas y anexos.

Cada sección debe iniciar con una idea que conecte con la anterior. Además, debe cerrar o avanzar hacia la siguiente parte del argumento.

### Cohesión

La cohesión se logra con conectores, referencias internas y repetición controlada de términos clave. Los términos `sistema cable--instalación--entorno térmico`, `heterogeneidad térmica`, `\kx`, `T(x,y)`, `\Tmax`, `\Imax`, `artefacto PINN` y `DSR` deben mantener continuidad.

Los conectores deben señalar la relación entre ideas:

- `por tanto`: consecuencia.
- `sin embargo`: contraste.
- `además`: suma relacionada.
- `debido a`: causa.
- `en cambio`: contraste entre opciones.
- `así`: resultado.
- `primero`, `luego`, `finalmente`: secuencia.

### Intencionalidad Comunicativa

Cada sección debe tener un propósito visible. En este plan, los propósitos principales son informar, explicar, justificar, delimitar y argumentar.

La redacción no debe buscar persuadir con adjetivos. Debe convencer mediante evidencia, orden lógico, criterios de evaluación y citas técnicas.

### Adecuación Al Público Y Contexto

El público previsto es académico y técnico. Por ello, el lenguaje debe ser formal, preciso y verificable, pero no debe volverse innecesariamente complejo.

Los términos especializados se aceptan cuando son necesarios. Sin embargo, deben aparecer definidos en la sección de términos o explicados por el contexto.

### Integración De Tipos De Redacción

El documento puede combinar exposición, descripción y argumentación. La exposición explica conceptos; la descripción precisa sistemas, variables o escenarios; la argumentación justifica decisiones metodológicas.

La narración solo debe usarse cuando ordena una secuencia de trabajo, como las fases DSR o el procedimiento de evaluación.

## Hilo Conductor

El hilo conductor debe poder seguirse entre capítulos. La lectura esperada es:

1. El problema surge porque el entorno térmico real del cable enterrado es heterogéneo.
2. Esa heterogeneidad puede cambiar el campo de temperatura y la ampacidad.
3. Las representaciones homogéneas pueden ocultar ese cambio.
4. La investigación propone un artefacto PINN para representar $\kx$ y estimar $T(x,y)$.
5. Los objetivos, hipótesis y dimensiones operativas traducen la brecha en tareas evaluables.
6. La metodología DSR organiza la construcción, verificación y evaluación del artefacto.
7. El marco teórico aporta las bases físicas, normativas, numéricas y metodológicas.
8. Los anexos mantienen la trazabilidad entre problema, objetivos, variables, evidencia y controles.

Cada capítulo debe contener al menos una frase puente que indique su relación con el capítulo anterior o con el objetivo general. Esa conexión puede reforzarse con referencias cruzadas internas cuando la relación sea útil para el lector.

## Referencias Cruzadas Internas

El hilo conductor también se verifica mediante referencias cruzadas internas. Estas referencias ayudan a mostrar que una idea no aparece aislada, sino conectada con otra parte del documento.

Usar referencias cruzadas cuando:

- una sección depende de una definición presentada antes.
- una hipótesis deriva de un problema u objetivo.
- una decisión metodológica se apoya en una dimensión operativa.
- una tabla o matriz organiza ideas desarrolladas en el texto.
- un anexo respalda una decisión, una variable o un diseño de escenarios.

No abusar de las referencias cruzadas. Deben aparecer solo cuando orientan al lector o evitan repetir una explicación.

Formas recomendadas:

- `como se definió en la Sección~\ref{sec:...}`.
- `esta relación se retoma en la Sección~\ref{sec:...}`.
- `la trazabilidad se organiza en el Anexo~\ref{anx:...}`.
- `la Figura~\ref{fig:...} resume esta relación`.
- `la Tabla~\ref{tab:...} convierte esta lógica en criterios`.

Evitar formas mecánicas o forzadas:

- `ver sección...` sin explicar por qué importa.
- referencias al final de una oración sin relación clara.
- varias referencias seguidas en una misma oración.

Regla práctica:

> Una referencia cruzada debe explicar una relación, no solo señalar una ubicación.

## Aperturas Y Cierres

Cada capítulo debe iniciar con un párrafo breve que explique qué se desarrolla y cómo se relaciona con el hilo conductor. Ese párrafo no debe adelantar resultados; debe orientar la lectura.

Estructura recomendada de apertura:

1. indicar el tema del capítulo.
2. explicar su función dentro del plan.
3. conectar con el capítulo anterior, el problema general o el objetivo general.

Cada capítulo debe cerrar con un párrafo breve de síntesis. El cierre debe resumir lo tratado o indicar la conclusión general que prepara el capítulo siguiente.

Estructura recomendada de cierre:

1. resumir la idea principal del capítulo.
2. indicar qué queda establecido.
3. conectar con la siguiente parte del documento.

En secciones largas, se debe aplicar la misma lógica. La apertura explica qué se desarrollará; el cierre resume la función de esa sección dentro del argumento.

Ejemplo de apertura:

> Este capítulo convierte el problema de investigación en objetivos, hipótesis y dimensiones operativas. Por tanto, conecta la brecha técnica descrita en la Sección~\ref{sec:problematica} con la metodología desarrollada en la Sección~\ref{sec:metodologia}.

Ejemplo de cierre:

> En síntesis, el capítulo define qué se evaluará, con qué variables y bajo qué controles. Esta organización prepara la metodología de verificación descrita en la Sección~\ref{sec:metodologia}.

## Principio general

El texto debe explicar ideas técnicas con lenguaje simple. La complejidad debe venir de la relación lógica entre ideas, no de palabras rebuscadas.

Por tanto, cada afirmación debe cumplir una función clara dentro del argumento. Si una frase no aporta evidencia, relación lógica o precisión técnica, debe eliminarse o reescribirse.

La simplicidad no significa informalidad. El texto puede ser simple y, al mismo tiempo, académico, técnico y formal.

## Afirmaciones justificadas

Evitar afirmaciones genéricas como:

- "Esto es importante."
- "El método es eficiente."
- "La herramienta es robusta."
- "El problema es relevante."

Cada afirmación debe indicar por qué, para qué o con base en qué fuente se sostiene.

Ejemplo:

Antes:

> La heterogeneidad térmica es importante para la ampacidad.

Después:

> La heterogeneidad térmica modifica la ampacidad porque cambia el camino de disipación del calor. Este efecto se observa cuando la resistividad del suelo aumenta por secado \parencite[1,6--9]{khumalo2025}.

## Lenguaje directo

Usar palabras comunes siempre que no se pierda precisión técnica.

Preferir:

- "usar" en lugar de "emplear" cuando no haya diferencia técnica.
- "mostrar" en lugar de "evidenciar" si el sentido es simple.
- "cambiar" en lugar de "modificar" cuando el contexto sea general.
- "por eso" o "por tanto" cuando se necesita consecuencia.

En el documento de tesis se prefiere `por tanto` sobre `por eso`, porque conserva un tono más académico.

Mantener términos técnicos solo cuando sean necesarios para el campo:

- ampacidad
- conductividad térmica
- resistividad térmica
- PDE
- PINN
- FEM
- DSR
- \textit{bedding}
- \textit{backfill}

Estos términos deben estar definidos en la sección de definición de términos.

## Oraciones

Las oraciones deben tener, en lo posible, hasta 45 palabras. Se acepta una tolerancia de 5 palabras cuando cortar la oración debilita la idea o separa una cita necesaria.

Cuando una oración contiene subordinadas que conectan causa, contraste, condición o consecuencia, el límite puede duplicarse. Este recurso es deseable cuando mejora la continuidad lógica y evita que las ideas queden como frases sueltas.

La estructura preferida es:

> sujeto + verbo + complemento

Ejemplo:

> La conductividad térmica del suelo cambia la temperatura máxima del conductor.

Se deben usar oraciones subordinadas cuando ayuden a relacionar ideas. Su función es mostrar causa, condición, contraste, concesión, secuencia o consecuencia.

Ejemplo:

> La aproximación homogénea puede ser útil cuando el entorno es simple, pero pierde precisión cuando existen zonas secas cercanas al cable.

Evitar oraciones que unan demasiadas funciones. Si una oración define, justifica, compara y concluye al mismo tiempo, debe dividirse.

## Párrafos

Cada párrafo debe desarrollar una sola idea. Puede tener entre dos y cuatro oraciones cuando la idea requiere contexto, comparación, contraste, detalle o consecuencia.

Los párrafos de una sola oración son aceptables solo cuando introducen una fórmula, declaran un objetivo, formulan una hipótesis o cumplen una función de transición clara. Si no cumplen esa función, deben integrarse con el párrafo anterior o posterior.

El uso de varias oraciones en un párrafo debe tener una función lógica. Puede comparar, contrastar, detallar, explicar una consecuencia o conectar la idea con el hilo conductor del documento.

Evitar párrafos muy cortos que parezcan ideas sueltas o viñetas desconectadas. El texto debe conservar continuidad discursiva, ritmo académico y una explicación con vida, no una sucesión de enunciados aislados.

La primera oración presenta la idea. Las siguientes la justifican, la comparan, la precisan o indican su consecuencia.

Ejemplo:

> La matriz de consistencia organiza la lógica del plan. Por tanto, relaciona problema, objetivos, hipótesis, variables, evidencia y controles.

Evitar párrafos que mezclen:

- contexto
- problema
- método
- resultado esperado
- justificación

Si aparecen varias funciones no relacionadas en un mismo párrafo, dividirlo.

Los párrafos no deben tener sangría en el primer renglón. En LaTeX, el preámbulo debe mantener `\setlength{\parindent}{0pt}`.

## Conectores

Usar conectores para mostrar la relación entre ideas. No deben usarse como adorno.

Conectores recomendados:

- `por tanto`: consecuencia lógica.
- `sin embargo`: contraste o límite.
- `además`: suma de una idea relacionada.
- `debido a`: causa concreta.
- `por ello`: consecuencia práctica.
- `en cambio`: contraste entre dos opciones.
- `así`: resultado de una decisión metodológica.
- `primero`, `luego`, `finalmente`: secuencia.

Ejemplo:

> Las normas IEC aportan una referencia de cálculo. Sin embargo, no representan todas las heterogeneidades del entorno. Por tanto, se requiere una comparación con modelos de campo.

## Organización lógica

Las ideas deben avanzar en una secuencia clara:

1. Contexto.
2. Problema.
3. Brecha.
4. Propuesta.
5. Evidencia o criterio de evaluación.
6. Límite o alcance.

La matriz de consistencia debe funcionar como organizador de ideas. Por tanto, no debe verse como un anexo aislado.

Debe conectar:

- problema general y problemas específicos.
- objetivos general y específicos.
- hipótesis.
- variables o factores.
- evidencia esperada.
- controles.

## Citas

Las citas deben sostener afirmaciones específicas. No deben colocarse al final de un párrafo que contiene varias ideas distintas.

Regla práctica:

Si una oración afirma un dato, una relación física o una recomendación técnica, debe tener una fuente cercana.

Cada párrafo debe contener las citas necesarias para sostener sus afirmaciones. Un párrafo de organización interna, apertura o cierre puede no citar fuentes si solo explica la estructura del documento.

Cuando falte una cita, primero se debe revisar la biblioteca local de Zotero y su base `zotero.sqlite`. Si no existe una fuente adecuada, se puede buscar una fuente adicional en internet.

Las fuentes nuevas deben agregarse a Zotero y al archivo `.bib` solo después de verificar que existen. Deben incluir URL y, cuando corresponda, DOI o ISBN real. No se deben inventar DOI, ISBN, autores, páginas ni títulos.

Ejemplo:

> La resistividad térmica del suelo aumenta cuando baja la humedad, y ese aumento puede reducir la ampacidad \parencite[1,6--9]{khumalo2025}.

Evitar:

> La humedad, la profundidad, el relleno y la temperatura son importantes para el diseño, la operación y la seguridad de los cables enterrados \parencite{fuente}.

La oración anterior mezcla muchas afirmaciones. Debe dividirse.

## Adjetivos

Evitar adjetivos exagerados o no justificados:

- importante
- fundamental
- crítico
- novedoso
- robusto
- eficiente
- óptimo
- significativo

Se pueden usar si se explica el criterio.

Ejemplo:

Antes:

> El modelo FEM tiene un costo computacional alto.

Después:

> El modelo FEM tiene mayor costo computacional porque requiere malla, verificación y repetición del cálculo para cada escenario.

## Registro Académico, Técnico y Formal

El tono debe ser académico, técnico y formal, pero no solemne. El texto debe sonar como una explicación técnica clara.

Evitar:

> La presente investigación propende a la elucidación rigurosa del fenómeno térmico.

Preferir:

> Esta investigación analiza cómo la heterogeneidad térmica cambia la temperatura y la ampacidad.

Reglas de registro:

- usar tercera persona o forma impersonal.
- usar artículos en los sustantivos; evitar su omisión, porque produce una redacción incompleta o automatizada.
- preferir verbos concretos: `analiza`, `evalúa`, `compara`, `estima`, `registra`, `verifica`.
- evitar expresiones conversacionales: `básicamente`, `en realidad`, `obviamente`, `de alguna manera`.
- evitar metáforas si existe una expresión técnica simple.
- evitar promesas absolutas: `garantiza`, `demuestra definitivamente`, `resuelve por completo`.
- preferir conclusiones delimitadas: `permite evaluar`, `permite comparar`, `dentro del dominio definido`.

Ejemplos:

Antes:

> En este trabajo mostramos que el método puede ser mejor.

Después:

> La investigación evaluará si el método reduce el error frente a una referencia FEM dentro del dominio definido.

Antes:

> El modelo es muy robusto.

Después:

> El modelo se considerará estable si la variación de $\Tmax$ entre semillas permanece dentro del criterio definido.

## Redacción natural y afirmativa

El objetivo de una redacción natural no es ocultar herramientas, simular una voz ajena ni vencer detectores de IA. El objetivo es expresar con precisión la decisión académica, su razón y su consecuencia dentro de la investigación.

Una afirmación debe seguir, cuando corresponda, esta secuencia:

1. identificar el sujeto o la acción;
2. declarar la decisión o el criterio;
3. explicar la razón técnica;
4. indicar el efecto verificable.

Usar esta estructura para reemplazar el lenguaje defensivo por afirmaciones responsables. Una limitación real debe conservarse cuando cambia la interpretación de los resultados, pero se expresa una vez y en términos positivos de alcance, dominio o criterio. No debe repetirse como disculpa, negación o advertencia posterior.

Mantener la frontera entre certeza y cautela. Una acción decidida se afirma en presente o futuro según el plan; una hipótesis se formula como relación contrastable; una incertidumbre se declara solo cuando existe una razón metodológica concreta.

### Afirmar decisiones, criterios y alcances

La redacción debe declarar lo que se hará y cómo se evaluará. No debe anticipar un resultado como si ya estuviera demostrado, pero tampoco debe presentar una decisión metodológica como una excusa o una falta de capacidad.

Evitar frases abiertas por una negación defensiva:

> No se pretende demostrar que la PINN sustituya a FEM.

Preferir una formulación positiva y delimitada:

> El estudio compara la PINN con FEM como referencia independiente dentro del dominio definido.

Evitar una cascada de límites:

> No se realizará validación experimental, no se resolverán fenómenos transitorios completos, no se certificará una instalación y no se usarán datos incompletos.

Preferir una definición directa del alcance:

> La validación comprende cálculos bidimensionales estacionarios y registros computacionales reproducibles. Los casos publicados ingresan al análisis cuando sus datos permiten reconstruir la geometría, los contornos y las pérdidas.

Una limitación necesaria no debe desaparecer. Debe reunirse en el punto donde define el alcance, formularse de manera positiva y no repetirse en cada capítulo.

### Uso de negaciones

La negación es válida cuando expresa una restricción lógica, una condición de seguridad, una regla de exclusión o una ausencia material para el argumento. En los demás casos, redactar la proposición afirmativa equivalente.

Evitar:

> No se completarán datos faltantes atribuyéndolos al artículo.

Preferir:

> Los datos faltantes se conservan como registros incompletos y solo se incorporan al análisis cuando existe una fuente verificable.

Evitar:

> El caso no se aceptará si las cinco semillas no cumplen el criterio.

Preferir:

> El caso alcanza el estado aceptado cuando las cinco semillas cumplen el criterio y los controles físicos.

Evitar:

> Los resultados no garantizan una resistencia térmica equivalente.

Preferir:

> El promedio por área aporta una referencia reproducible; la comparación evalúa por separado la resistencia térmica y la temperatura máxima dentro de la región estudiada.

La segunda versión solo es aceptable si conserva el significado técnico de la primera. Si la negación expresa un límite matemático o normativo esencial, mantenerla sin añadir una explicación defensiva o una segunda negación.

### Secuencias con `antes de`, `solo` y condicionales

La expresión `antes de` debe indicar una relación temporal real, no servir como advertencia previa ni como excusa de método. Cuando describe una regla de aceptación, preferir el criterio directo.

Evitar:

> Antes de autorizar un gasto, se verificará el monto asignado al rubro.

Preferir:

> Cada gasto se registra contra el rubro y se autoriza con el monto asignado.

Evitar:

> Antes de confirmar resultados, se justificarán y versionarán los cambios de reglas.

Preferir:

> Cada cambio de regla se registra, se justifica técnicamente y queda versionado en el expediente de confirmación.

Evitar:

> Si aparece una restricción, se reprogramará la actividad.

Preferir:

> El registro mensual identifica la restricción y asigna la actividad a una nueva fecha de ejecución o a la reserva aprobada.

La palabra `solo` también requiere una función precisa. Usar `solo` para una exclusión real, no para debilitar una decisión o justificarla.

Evitar:

> El artefacto solo podrá usarse como referencia preliminar.

Preferir:

> El artefacto se evalúa dentro del dominio geométrico y físico declarado en el protocolo.

### Dos puntos y conectores

Los dos puntos deben introducir una definición, una lista, una cita o una consecuencia inmediata. No deben encadenar disclaimers ni reemplazar una oración completa.

Evitar:

> La limitación es: no existe validación de campo, no se resuelven casos transitorios y no se certifica la instalación.

Preferir:

> El alcance comprende la validación numérica del caso bidimensional estacionario. La extensión al régimen transitorio, a una campaña de campo o a la certificación de una instalación constituye trabajo posterior.

Evitar:

> La Tabla organiza los riesgos: además, permite prevenirlos: por tanto, asegura continuidad.

Preferir:

> La Tabla ordena cada riesgo, su prevención y su respuesta de continuidad. Esta relación permite intervenir durante la ejecución sin cambiar los criterios físicos.

Los conectores deben mostrar una relación entre dos ideas. Si la relación ya es directa, usar un punto seguido y dejar que el verbo explique la secuencia. Evitar cadenas como:

- `además`, `por ello`, `en consecuencia` y `por tanto` en tres oraciones consecutivas.
- `cabe señalar que`, `es importante mencionar que` y `conviene indicar que` cuando no introducen información nueva.
- `por un lado`, `por otro lado` y `sin embargo` en pares repetidos dentro del mismo párrafo.

### Artículos, sujeto y verbos concretos

Las oraciones deben conservar los artículos que orientan al sustantivo. La omisión de artículos vuelve el texto telegráfico y puede ocultar el sujeto responsable.

Evitar:

> Plan organiza cronograma, presupuesto y riesgos.

Preferir:

> El plan organiza el cronograma, el presupuesto y la gestión de riesgos.

Preferir verbos que indiquen una acción verificable:

- `autoriza`, `registra`, `contrasta`, `clasifica`, `versiona`;
- `reprograma`, `conserva`, `rechaza`, `acepta`, `repite`;
- `calcula`, `estima`, `compara`, `verifica`, `documenta`.

Evitar verbos que prometen un resultado antes de observarlo o que diluyen la acción:

- `podría demostrar`, `eventualmente permitiría`, `de alguna forma facilitará`;
- `se encargará de`, `se buscará lograr`, `se intentará conseguir`.

Preferir:

> El protocolo clasifica la arquitectura con los criterios declarados.

Evitar:

> El protocolo eventualmente permitirá lograr una selección adecuada.

### Variación sintáctica con función

Una escritura natural no requiere alterar arbitrariamente todas las oraciones. Requiere que la forma sintáctica corresponda a la función del párrafo.

Usar cuatro patrones básicos:

1. `decisión + criterio`: `El caso se acepta cuando las cinco semillas cumplen el umbral.`
2. `causa + consecuencia`: `La convergencia FEM define la referencia; por tanto, el caso conserva una base numérica independiente.`
3. `condición + acción`: `Si el piloto activa la reserva, el gasto se registra contra el rubro correspondiente.`
4. `dato + interpretación`: `El cronograma concentra el piloto en noviembre y diciembre de 2026, periodo en el que se cierra la decisión F2.`

Evitar repetir al inicio de todas las oraciones `El estudio`, `La Tabla`, `La Figura`, `El capítulo` o `Además`. Cambiar el sujeto solo cuando exista otro sujeto lógico: la evidencia, el criterio, el hito, la reserva, el artefacto o el protocolo.

No introducir variación mediante sinónimos inexactos, rupturas artificiosas ni cambios de tiempo verbal. La coherencia técnica tiene prioridad sobre la diversidad superficial.

### Patrones que deben evitarse

- `Antes de afirmar...` seguido de una explicación defensiva. Usar el criterio de aceptación directamente.
- `No se pretende...`, `no se busca...` y `no se puede afirmar...` como disculpa. Declarar el dominio del estudio.
- `No obstante, cabe señalar...` cuando la advertencia no cambia la interpretación. Eliminar la frase o integrar la excepción en la oración anterior.
- `La Tabla no reemplaza...` como disclaimer repetido. Explicar una vez qué organiza la tabla y cómo se usa en la decisión.
- `Puede que`, `posiblemente` y `eventualmente` sin incertidumbre identificada. Formular la hipótesis con una condición o un umbral.
- `Se requiere`, `se debe` y `es necesario` sin actor. Identificar la regla, el responsable o el producto.
- Dos puntos seguidos por tres negaciones. Convertir la lista en un párrafo de alcance o en una lista positiva de condiciones.
- Varias oraciones con estructura idéntica. Combinar solo cuando se conserve la unidad temática y usar una oración contrastiva o condicional cuando exprese mejor la relación.
- Adjetivos valorativos sin criterio: `sólido`, `robusto`, `óptimo`, `crítico`, `innovador`. Reemplazarlos por la propiedad medible o la razón técnica.

### Revisión de una redacción afirmativa

Antes de cerrar un bloque, verificar:

- la primera oración declara el sujeto, la decisión o el criterio;
- cada limitación cambia realmente la interpretación del resultado;
- cada límite aparece una vez en la sección de alcance o criterio correspondiente;
- `antes de` expresa una secuencia temporal y no una cautela defensiva;
- cada uso de `no` conserva información que no puede expresarse mejor en forma afirmativa;
- los dos puntos introducen un elemento concreto, no una cadena de excusas;
- los conectores expresan causa, contraste o consecuencia, y no se repiten como muletillas;
- las referencias a tablas y figuras explican su función sin duplicar su contenido;
- los artículos y tiempos verbales se mantienen consistentes;
- el cierre sintetiza la decisión y conecta con la sección siguiente.

La revisión humana evalúa claridad, verdad, trazabilidad y coherencia. No debe alterar cifras, límites o criterios para reducir un puntaje automático ni añadir variación sintáctica sin función argumental.

## Datos, Mediciones y Registros

El documento debe distinguir entre mediciones directas, datos bibliográficos, casos analíticos, escenarios parametrizados y registros computacionales. Si la investigación no realiza trabajo de campo, no debe afirmar que medirá variables en una instalación real.

Usar `medición` solo cuando exista obtención directa de datos mediante instrumentos, ensayos o campaña de campo. En los demás casos, preferir `cálculo`, `estimación`, `registro`, `métrica`, `valor bibliográfico`, `caso analítico`, `caso manufacturado`, `referencia FEM` o `escenario parametrizado`.

Ejemplos:

Antes:

> La investigación medirá temperatura, errores y variaciones de ampacidad.

Después:

> La investigación calculará y comparará temperatura, errores y variaciones de ampacidad mediante casos analíticos, bibliográficos y computacionales.

Antes:

> Los instrumentos de medición serán el artefacto PINN y el protocolo de verificación.

Después:

> Los instrumentos de registro y evaluación serán el artefacto PINN y el protocolo de verificación.

## Figuras y tablas

Toda figura o tabla debe estar conectada con el texto.

Antes de la figura o tabla, explicar para qué se usa. Después, indicar qué idea organiza o qué relación muestra.

Ejemplo:

> La Figura 1 ordena la relación entre el entorno real, la simplificación homogénea y el riesgo de decisión. Por tanto, sirve como puente entre la problemática y el artefacto propuesto.

Toda figura debe incluir su fuente en el caption. Si la figura fue creada para el documento, debe indicarse `Fuente: Elaboración propia.`.

Si la figura fue adaptada desde una referencia, debe indicarse `Fuente: Elaboración propia a partir de \textcite{...}.`.

Si la figura se toma directamente de una referencia, debe indicarse `Fuente: \textcite[fig.~x]{...}.`.

Las tablas también deben permitir rastrear su origen. Cuando sean matrices o tablas construidas para la tesis, se puede usar el texto previo o una nota metodológica para indicar que forman parte de la organización propia del estudio.

## Fórmulas

Toda fórmula desplegada debe integrarse al discurso. No debe aparecer como un objeto aislado ni como una interrupción visual sin explicación.

Antes de la fórmula, indicar qué relación se va a formalizar y por qué es necesaria en esa parte del documento.

Después de la fórmula, citarla de forma natural con `Fórmula~\ref{...}` y explicar sus componentes, su significado y su relevancia para el estudio.

También debe indicarse el origen conceptual de la fórmula. La redacción debe aclarar si la fórmula:

- proviene de una ley, modelo, norma o método de la literatura;
- fue adaptada al caso 2D, estacionario, transitorio o multimaterial del estudio;
- fue definida operacionalmente para organizar la evaluación del artefacto.

Cuando la fórmula provenga de literatura, norma o método publicado, debe incluirse una cita cercana antes o después de la fórmula. Cuando sea una definición operacional del estudio, debe decirse de forma explícita y justificarse con el criterio metodológico que la respalda.

Las fórmulas deben usar numeración matemática entre paréntesis, alineada a la derecha. Para ello, deben escribirse dentro de `equation` o `aligned` dentro de `equation`, no dentro de `equation*` ni `align*`.

El `caption` de cada fórmula debe ubicarse siempre debajo de la ecuación. La etiqueta `\label{...}` debe colocarse dentro del entorno `equation`, para que la referencia cruzada apunte al número matemático de la fórmula.

Formato recomendado:

```latex
\begin{formula}
\centering
\begin{equation}
\label{for:nombre-formula}
...
\end{equation}
\caption{Descripción breve de la fórmula.}
\end{formula}
```

Ejemplo de redacción:

> La relación térmica se formaliza en la Fórmula~\ref{for:calor}, porque el artefacto debe resolver el balance de energía del dominio.
>
> La Fórmula~\ref{for:calor} expresa el balance estacionario. En ella, `Q` representa las pérdidas internas y `k(x,y)` representa la conductividad espacial. Por tanto, la fórmula conecta la física del cable con las métricas de temperatura y ampacidad.

Ejemplo de trazabilidad:

> Esta forma se toma de la ecuación clásica de conducción de calor y se adapta al dominio 2D del estudio \parencites{fuente1,fuente2}.

> La métrica se define operacionalmente para comparar el escenario heterogéneo con el homogéneo. Por tanto, no se presenta como un umbral universal, sino como un criterio de reporte del estudio.

No usar fórmulas sin referencia cruzada interna. Tampoco dejar una fórmula sin interpretación, aunque su significado parezca evidente para un lector técnico.

## Listas

Usar listas cuando los elementos sean paralelos. Cada ítem debe tener una estructura similar.

Evitar ítems excesivamente largos. Si un ítem necesita más de una idea, dividirlo o redactarlo en dos oraciones.

En listas metodológicas, cada ítem debe iniciar con un sustantivo o un verbo en infinitivo. No mezclar estilos dentro de la misma lista.

Ejemplo uniforme:

- definir requisitos.
- construir el artefacto.
- verificar referencias.
- evaluar escenarios.

## Reglas Para Editar LaTeX

Al corregir el archivo `.tex`, se deben conservar:

- comandos LaTeX.
- etiquetas `\label`.
- referencias `\ref`.
- citas `\parencite`, `\textcite` y variantes.
- fórmulas y símbolos.
- unidades `\SI`.
- tablas, figuras y entornos.

No cambiar una cita de lugar si no se revisa la oración que sostiene. No eliminar una cita técnica sin comprobar que la afirmación ya no la necesita.

## Redacción De La Introducción

La introducción del plan de tesis debe funcionar como entrada argumental del documento. Su función no es resumir todos los capítulos ni desarrollar el marco teórico completo, sino orientar al lector sobre el contexto, la brecha, la importancia del problema y la dirección general del estudio.

La introducción debe escribirse pensando en un lector académico y técnico: asesor, jurado, revisor metodológico o investigador que necesita evaluar si el plan tiene sentido, evidencia y viabilidad. Por tanto, debe explicar el tema sin asumir que el lector conoce todos los detalles del proyecto, pero tampoco debe repetir conocimiento básico cuando el público previsto es especializado.

La estructura recomendada es de embudo:

1. iniciar con el sistema, fenómeno o situación real que sostiene el estudio;
2. presentar el contexto técnico necesario para entender el tema;
3. mostrar la dificultad, tensión o brecha que justifica la investigación;
4. explicar por qué esa brecha importa;
5. anunciar la orientación general de la propuesta o del método;
6. cerrar con una transición hacia la problemática, el problema, los objetivos o la metodología.

En este proyecto, la introducción debe partir del sistema cable--instalación--entorno térmico. Luego debe avanzar hacia la heterogeneidad térmica, la limitación de las representaciones homogéneas, la necesidad de estimar \(T(x,y)\), \(\Tmax\) e \(\Imax\), y la orientación general del artefacto PINN. No debe iniciar directamente con PINN, porque primero debe quedar claro el problema físico que hace necesaria la propuesta.

La introducción puede mencionar la problemática, el problema, los objetivos, las variables, las fuentes de datos y la metodología, pero solo en nivel de orientación. El desarrollo detallado corresponde a sus secciones propias:

- la problemática amplía la evidencia y las consecuencias;
- el planteamiento formula el problema;
- los objetivos convierten el problema en dirección de trabajo;
- el marco teórico explica los conceptos y métodos necesarios;
- la metodología define cómo se construirá, verificará y evaluará la propuesta.

El nivel de profundidad debe ser selectivo. La introducción debe permitir entender qué se estudia, por qué importa, qué brecha existe y cómo se orienta el plan. No debe convertirse en una revisión bibliográfica extensa, una lista de autores, una descripción metodológica completa ni una repetición del resumen.

El tiempo verbal debe responder a la función de cada oración:

- usar presente para definiciones, relaciones técnicas vigentes y conocimiento establecido;
- usar pasado para estudios, resultados o aportes ya publicados;
- usar futuro o forma impersonal proyectiva para acciones que el plan realizará, como `se evaluará`, `se comparará` o `el estudio construirá`;
- evitar presentar como resultado una acción que todavía será evaluada.

La extensión debe definirse por función, no por relleno. En un plan breve puede ocupar una o dos páginas. En un plan técnico con varios conceptos conectados puede ocupar tres o cuatro páginas, siempre que cada párrafo avance el embudo y no repita contenido de otras secciones.

Las referencias pueden citarse en la introducción cuando sostienen definiciones, antecedentes, evidencia de la brecha o decisiones técnicas. Deben colocarse cerca de la afirmación que respaldan. No deben ponerse al final de un párrafo que contiene varias ideas distintas, porque se pierde trazabilidad. La introducción debe citar con selección: suficientes fuentes para sostener el argumento, pero no tantas como para reemplazar al marco teórico.

El cierre de la introducción debe preparar la sección siguiente. Una forma útil es establecer qué queda delimitado y qué se desarrollará después, sin repetir mecánicamente el índice del documento.

## Redacción De La Problemática

La problemática debe describir el conjunto de dificultades, conflictos y desafíos que rodean el asunto estudiado. No debe limitarse a enunciar el problema de investigación. Su función es ubicar el objeto de estudio dentro de un contexto real, mostrar por qué ese contexto genera tensiones técnicas y preparar la formulación del problema.

La estructura recomendada es:

1. presentar el contexto general donde aparece la dificultad del proyecto;
2. mostrar por qué ese contexto exige atención técnica;
3. describir las dificultades técnicas, operativas o metodológicas relevantes;
4. aportar evidencia concreta y citada;
5. explicar la consecuencia de esas dificultades;
6. cerrar con la brecha que justifica formular el problema.

En este proyecto, la problemática debe partir de las redes eléctricas, la presión por capacidad, la continuidad del suministro y la incorporación de nueva generación renovable. Luego debe mostrar dónde aparecen los cables subterráneos: tramos con restricciones de espacio, servidumbre, seguridad, integración urbana o conexión de instalaciones. No debe definir formalmente el objeto de estudio, porque esa función corresponde a la sección posterior.

La problemática debe diferenciar contexto, dificultad y problema:

- el contexto corresponde a las redes eléctricas y a sus requerimientos de continuidad, capacidad y seguridad;
- la dificultad corresponde al uso de cables subterráneos en entornos térmicos enterrados, variables y difíciles de observar;
- el problema aparece cuando la heterogeneidad térmica del entorno puede cambiar \(T(x,y)\), \(\Tmax\) e \(\Imax\), pero ese efecto no queda suficientemente cuantificado con una representación homogénea.

Cada párrafo debe cumplir una función única: contexto de red, presión por renovables o demanda, uso de cables subterráneos, dificultad térmica, evidencia, consecuencia o cierre. Se deben evitar párrafos que mezclen estadísticas de falla, propiedades térmicas, método propuesto y formulación del problema sin una relación explícita.

Las citas deben aparecer cerca de la afirmación que sostienen. Si un párrafo presenta valores cuantitativos, la fuente debe colocarse en la misma oración o inmediatamente después del dato. Si la afirmación es una síntesis propia, puede no citarse, pero debe derivarse claramente de evidencia presentada antes.

La problemática puede incluir figuras cuando estas ordenen la relación entre contexto, dificultad y consecuencia. Antes de la figura debe anunciarse qué relación muestra. Después de la figura debe interpretarse su función dentro del argumento.

## Referencias De Estilo

Estas referencias orientan el estilo de escritura científica y técnica. No forman parte de la tesis, no deben agregarse al archivo `.bib` y no deben citarse en `plan_tesis_cables_pinn.tex`.

- Lövei, G. L. (2021). *Writing and Publishing Scientific Papers: A Primer for the Non-English Speaker*. Open Book Publishers. https://doi.org/10.11647/obp.0235
- Scholz, F. (2022). *Writing and publishing a scientific paper*. *ChemTexts*, 8. https://doi.org/10.1007/s40828-022-00160-7
- Van Emden, J., & Becker, L. (2018). *Writing for Engineers* (4th ed.). Palgrave.

Principios adaptados para esta guía:

- escribir para que el lector siga el razonamiento sin esfuerzo innecesario.
- formular una idea principal por párrafo.
- sostener cada afirmación técnica con evidencia o criterio.
- usar estructura convencional y explícita en textos científicos.
- preferir claridad y precisión sobre ornamentación verbal.
- revisar el texto desde la necesidad del lector, no desde la comodidad del autor.

## Revisión rápida

Antes de cerrar una sección, verificar:

- El texto está en tercera persona.
- El tono es académico, técnico y formal.
- El lenguaje es simple sin volverse coloquial.
- El estilo es discursivo y mantiene un hilo conductor.
- Cada capítulo se conecta con el problema central y con el objetivo general.
- Cada capítulo tiene una apertura que orienta la lectura.
- Cada capítulo tiene un cierre que sintetiza lo tratado o prepara la siguiente parte.
- Las referencias cruzadas internas aparecen cuando ayudan a conectar ideas entre secciones, capítulos, figuras, tablas o anexos.
- Las referencias cruzadas internas se usan con moderación y de manera natural.
- La sección responde a una pregunta clara.
- Las ideas siguen la secuencia problema, evidencia, análisis y conclusión.
- Las oraciones muestran relaciones de causa, contraste, secuencia o consecuencia.
- Cada párrafo desarrolla una sola idea.
- Las oraciones no superan 45 palabras, salvo tolerancia justificada o subordinación necesaria.
- Los párrafos tienen como máximo cuatro oraciones enfocadas en la misma idea.
- Los párrafos muy cortos se integran con ideas cercanas cuando parecen fragmentos aislados.
- Los párrafos no tienen sangría en el primer renglón.
- Las afirmaciones técnicas tienen fuente o justificación.
- Las decisiones, criterios y alcances se redactan de forma afirmativa y no como disculpas metodológicas.
- Los límites reales aparecen una vez en la sección correspondiente y no se repiten como disclaimers.
- El uso de `antes de` expresa una secuencia temporal real.
- Los dos puntos introducen una definición, una lista, una cita o una consecuencia concreta.
- Las negaciones preservan una distinción necesaria y no sustituyen una proposición positiva.
- Los artículos hacen visible el sujeto y el objeto de cada oración.
- Las fuentes nuevas, si se agregan, tienen existencia verificada, URL y DOI o ISBN cuando corresponda.
- Los conectores muestran relación lógica y no forman cadenas de relleno.
- La variación sintáctica responde a la función del párrafo, no busca ocultar patrones ni manipular detectores.
- No hay adjetivos exagerados sin criterio.
- La matriz de consistencia conecta las partes del plan.
- Todas las figuras tienen fuente en el caption.
- Las secciones están numeradas si deben aparecer en el índice.
- Los términos técnicos aparecen definidos en la sección correspondiente.

## Regla final

El documento debe leerse como una cadena lógica. Cada oración debe responder una de estas preguntas:

- ¿Qué ocurre?
- ¿Por qué ocurre?
- ¿Qué consecuencia tiene?
- ¿Cómo se evaluará?
- ¿Con qué evidencia se sostiene?

Si una oración no responde ninguna de estas preguntas, debe revisarse.
