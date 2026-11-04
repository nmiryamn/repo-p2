# Práctica 2 — Reconocimiento automático del habla

**Equipo N**

Integrantes y reparto del trabajo:

| Integrante | Rol principal | De qué se ocupó |
|---|---|---|
|  |  |  |

> Entregad el informe como `informe/informe.pdf`. Este fichero es solo el
> esqueleto; podéis escribirlo en Markdown, LaTeX o Word, pero el PDF es lo
> que se corrige. Máximo 15 páginas sin anexos.

---

## 1. Resumen

Media página. Qué reconocedor recomendáis para el entregable `transcribe()` y
las tres cifras que lo justifican.

## 2. Candidatos

Ficha de los tres modelos que evaluasteis y de los que descartasteis, con el
motivo. Cada uno debe cubrir los seis criterios:

| Criterio | Qué hay que aportar |
|---|---|
| **Licencia** | Licencia exacta de pesos y de código, y si permite uso comercial. No basta con «es open source» |
| **Soporte del español** | Si el español está en los datos de entrenamiento declarados, y **el WER que habéis medido vosotros**, no el del paper |
| **Memoria ocupada** | Pico de VRAM medido en NIMROD, en la precisión y con el backend que usasteis |
| **Velocidad** | RTF medido en NIMROD, con la carga separada y las pasadas de calentamiento descartadas |
| **Mantenimiento** | Fecha del último release, actividad del repositorio, issues abiertos bloqueantes |
| **Calidad medida** | WER y CER en las seis condiciones acústicas |

Los tres modelos deben ser de **familias arquitectónicas distintas**. Comparar
tres tamaños del mismo modelo no es una comparativa, es un barrido de tamaño.

## 3. Protocolo de medida

Cómo medisteis, y por qué así. En particular:

- qué hace el normalizador y por qué es la única fuente de verdad;
- por qué el tiempo de carga se mide aparte del de inferencia;
- por qué se descartan las pasadas de calentamiento (y qué pasa si no);
- cómo medisteis la VRAM y por qué `torch.cuda.max_memory_allocated()` no vale
  para todos los backends.

Si algún número lo medisteis en vuestra máquina y no en NIMROD, decidlo aquí.

## 4. Resultados

La tabla de WER y CER por modelo y condición, y la curva de degradación.
Comentadla: no basta con pegar el gráfico.

## 5. Robustez

Qué se rompe primero y por qué. ¿Qué modelo aguanta mejor la caída de SNR? ¿Y
la banda telefónica? La limitación a 8 kHz se lleva el contenido por encima de
4 kHz, que es donde viven las fricativas: ¿se nota en los errores concretos?

Un modelo con WER bajo en `limpio` que se desploma a 5 dB puede ser peor
elección que uno mediocre pero estable. Argumentad cuál es vuestro caso.

## 6. Análisis de errores

Coged los diez peores enunciados de vuestro modelo elegido y buscad el patrón:
números, nombres propios, un bloque entero del corpus, alucinación al final del
audio. Un WER agregado no dice dónde falla el modelo.

Prestad atención a los errores que **no son errores de reconocimiento**: en una
prueba sobre este mismo conjunto, un modelo CTC transcribió «sicología» donde la
referencia dice «psicología». Las dos grafías son correctas, así que cuenta como
error de WER sin que el modelo se haya equivocado. ¿Cuántos de vuestros errores
son de ese tipo? ¿Debería el normalizador unificar variantes ortográficas?

## 7. Decisión

Qué modelo va en `transcribe()` y qué compensación habéis aceptado: calidad
frente a VRAM, velocidad frente a robustez, licencia frente a rendimiento.

## 8. Round-trip con P1 (opcional, bonificable)

Si lo hicisteis: qué voz sintética entiende mejor cada reconocedor, y si los
errores del ciclo se concentran en el sintetizador o en el reconocedor.

---

## Anexos

Lo que no cuenta para el límite de 15 páginas: tablas completas, salidas de
consola, configuraciones.
