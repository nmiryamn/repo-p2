# Práctica 2 — Reconocimiento automático del habla

**Equipo N**

Integrantes y reparto del trabajo:

| Integrante | Rol principal | De qué se ocupó |
|---|---|---|
| Miryam | Tercer backend | Backend de `cohere-transcribe` en `cargar()` y `transcribir()`, ficha del candidato, pasada en `limpio` en local |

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


### CohereLabs/cohere-transcribe-03-2026

Modelo de 2.000 millones de parámetros, de arquitectura encoder-decoder basada en
conformer, con pesos en BF16 (4,13 GB descargados). Backend: `transformers`
(clase `CohereAsrForConditionalGeneration`).

| Criterio | Ficha |
|---|---|
| **Licencia** | Apache-2.0, que permite uso comercial |
| **Soporte del español** | Declarado entre sus 14 idiomas. WER 0,0147 y CER 0,0042 medidos por nosotros en `limpio`, sobre 12 enunciados, en local |
| **Memoria ocupada** | Pesos de 4,13 GB; cabe en los 8 GB de una RTX 4060 de portátil |
| **Velocidad** | En local (RTX 4060 de portátil): carga 11,9 s y RTF 0,125. No son comparables con NIMROD |
| **Mantenimiento** | Versión `03-2026`. Unas 97.660 descargas el último mes |
| **Calidad medida** | `limpio`: WER 0,0147 y CER 0,0042 (12 enunciados, local) |

Inconvenientes encontrados al ponerlo en marcha:

- El repositorio es de acceso restringido (*gated*): exige cuenta de Hugging Face,
  aceptar las condiciones y un token de lectura.
- Requiere `transformers` 5.4.0 o superior y las librerías `accelerate`,
  `sentencepiece` y `protobuf`, que no están en `requirements.txt`.
- No está en la caché precargada de NIMROD.

## 3. Protocolo de medida

Cómo medisteis, y por qué así. En particular:

- qué hace el normalizador y por qué es la única fuente de verdad;
- por qué el tiempo de carga se mide aparte del de inferencia;
- por qué se descartan las pasadas de calentamiento (y qué pasa si no);
- cómo medisteis la VRAM y por qué `torch.cuda.max_memory_allocated()` no vale
  para todos los backends.

Si algún número lo medisteis en vuestra máquina y no en NIMROD, decidlo aquí.

Los WER y CER de este informe se midieron **en local** (RTX 4060 de portátil), sobre
`eval_local` (12 enunciados: 6 de FLEURS y 6 de VoxPopuli), no en NIMROD. En las
filas `local` del CSV, `rtf_medio`, `t_carga_s` y `vram_pico_mb` quedan vacíos.

## 4. Resultados

La tabla de WER y CER por modelo y condición, y la curva de degradación.
Comentadla: no basta con pegar el gráfico.

Condición `limpio`, 12 enunciados de `eval_local`, medidos en local:

| Modelo | Backend | Condición | WER | CER |
|---|---|---|---|---|
| large-v3-turbo | faster-whisper | limpio | 0,0184 | 0,0145 |
| facebook/wav2vec2-large-xlsr-53-spanish | transformers | limpio | 0,1397 | 0,0434 |
| CohereLabs/cohere-transcribe-03-2026 | cohere | limpio | 0,0147 | 0,0042 |

Con 12 enunciados, la diferencia entre `cohere-transcribe` y `large-v3-turbo`
equivale a una o dos palabras; el modelo CTC (wav2vec2) queda claramente por detrás,
con un WER unas diez veces mayor.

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

Primer caso observado: en el primer enunciado de `eval_local`, la referencia dice
«la psicología» y wav2vec2 transcribió «la sicología». Las dos grafías son
correctas, pero el normalizador no las unifica, así que cuenta como error de WER.
`cohere-transcribe` y `faster-whisper` escribieron «psicología».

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

### Problemas encontrados al montar el entorno

**Incompatibilidad entre `faster-whisper` y `av`.** Con `av` 19.0.2, instalada por
defecto porque `requirements.txt` no fija versiones, `faster-whisper` 1.2.1 fallaba
al leer el audio:

```
TypeError: open() got an unexpected keyword argument 'metadata_errors'
```

El fallo viene de `faster_whisper/audio.py`, que llama a
`av.open(..., metadata_errors="ignore")`, argumento que esa versión de `av` ya no
acepta. Se resolvió con `pip install "av<17"`, que dejó `av` 16.1.0 (con Jupyter
cerrado, porque Windows bloquea las `.dll` en uso).

**Acceso al modelo de Cohere.** Un token de Hugging Face de tipo *fine-grained* sin
permiso para repositorios restringidos da un error 403 aunque la cuenta tenga
acceso concedido; se resolvió con un token de tipo *Read*.

**Entorno de las medidas locales:** Python 3.12, `transformers` 5.22.1,
`faster-whisper` 1.2.1, `av` 16.1.0, `accelerate` 1.15.0; GPU NVIDIA GeForce RTX 4060
Laptop (8 GB).
