# Ficha de justificación de modelos — Práctica 2 (ASR)

**Equipo:** Equipo 7  
**Integrantes:** Miryam Merchán León, Tomás Estrada Gómez, Álvaro Zarzuela Moncada y Sergio Velázquez López 
**Modelo elegido finalmente:** `large-v3-turbo` (`Systran/faster-whisper-large-v3-turbo`, backend `faster-whisper`, precisión `float16`, licencia `MIT`)

---

## Resumen de la decisión

Para el entregable `transcribe(ruta_audio: str) -> str` elegimos **`large-v3-turbo` ejecutado sobre el backend `faster-whisper` (CTranslate2) con precisión `float16`**. Nuestra decisión no se basa únicamente en que obtenga el menor WER en condición limpia (`0,0414` y CER `0,0227`), sino en su **superioridad en robustez acústica cuando el canal se degrada** y en su fiabilidad para integrarse en el bucle de diálogo de la Práctica 3. Al bajar la relación señal-ruido hasta `snr5` (5 dB), `large-v3-turbo` limita su error a un **`WER = 0,0601`** (un incremento absoluto $\Delta\text{WER} = +0,0187$ respecto a `limpio`), mientras que `parakeet-tdt-0.6b-v3` sufre el doble de degradación ($\Delta\text{WER} = +0,0377$, subiendo a `0,0853`) y `wav2vec2-large-xlsr-53-spanish` se desploma hasta **`0,3935`** ($\Delta\text{WER} = +0,2328$). Del mismo modo, ante el filtrado telefónico a 8 kHz (`telefono`) y la compresión con pérdidas (`codec` Opus a 16 kbps), `large-v3-turbo` apenas varía en $+0,0015$ y $+0,0012$ puntos de WER respectivamente.

La compensación de ingeniería que hemos aceptado deliberadamente es **consumo de VRAM y una fracción de velocidad frente a precisión, robustez al ruido y simplicidad de licencia**: `large-v3-turbo` ocupa **`2.614,0 MB` de VRAM pico** y opera con un **`RTF = 0,0499`**, mientras que `parakeet-tdt-0.6b-v3` (`sherpa-onnx`, `int8`) requiere tan solo **`430,0 MB` de VRAM** y alcanza un **`RTF = 0,0321`**, y `wav2vec2` baja el RTF hasta **`0,0027`** (`1.982,0 MB` de VRAM). Sin embargo, en nuestra plataforma de despliegue (la GPU NVIDIA RTX PRO 5000 Blackwell de NIMROD con 47,8 GB de VRAM, o cualquier GPU moderna de 8–16 GB), una huella de 2,61 GB representa apenas el 5,5 % de la memoria gráfica y deja margen más que suficiente para coexistir con el sintetizador TTS de la Práctica 1 (Piper ocupa < 200 MB) y el modelo de diálogo. Asimismo, un RTF de `0,0499` transcribe 20 veces más rápido que el tiempo real (~0,15 s para una intervención de 3 s de voz) y presenta el menor tiempo de carga en frío de toda la comparativa (**`t_carga = 0,732 s`** frente a `1,1126 s` de Parakeet y `5,306 s` de Wav2Vec2).

Por último, en el eje **licencia y mantenimiento frente a rendimiento**, `large-v3-turbo` se distribuye bajo licencia **MIT** (que no exige siquiera las cláusulas de atribución obligatoria de la licencia `CC-BY-4.0` de Parakeet) y se apoya en `faster-whisper`, que forma parte del núcleo base del entorno sin requerir entornos virtuales adicionales. Dejamos documentado a **`parakeet-tdt-0.6b-v3`** como la alternativa óptima si el despliegue se trasladara a dispositivos *edge* con menos de 1 GB de VRAM o a servidores con decenas de flujos concurrentes por tarjeta.

---

## Modelo 1 — `large-v3-turbo` (`Systran/faster-whisper-large-v3-turbo` / `openai/whisper-large-v3-turbo`)

**Familia arquitectónica:** Encoder-Decoder Transformer autorregresivo (codificador de 32 capas + decodificador podado de 4 capas, ~809M parámetros)  
**Backend:** `faster-whisper` (motor CTranslate2) · **Precisión:** `float16`

| Criterio | Vuestra respuesta |
|---|---|
| **Licencia** | **MIT** tanto para los pesos del modelo (`openai/whisper-large-v3-turbo` y conversión `Systran/faster-whisper-large-v3-turbo`) como para el código del motor `faster-whisper` / `CTranslate2`. **Sí permite uso comercial**, modificación y redistribución sin restricciones. |
| **Soporte de español** | **Sí**, el español está incluido entre los ~100 idiomas declarados en el corpus de entrenamiento multilingüe de Whisper. **Medido por nosotros en NIMROD (200 enunciados, `limpio`): WER = `0,0414` (4,14 %) y CER = `0,0227` (2,27 %)**. |
| **Huella de VRAM** | **`2.614,0 MB`** de pico de VRAM medido en NIMROD mediante NVML (`MedidorVRAM`), con backend `faster-whisper` y precisión `float16`. |
| **RTF** | **`0,0499`** (~20× más rápido que el tiempo real), medido en NIMROD con la carga separada (**`t_carga = 0,7320 s`**) y tras descartar 2 pasadas de calentamiento con `calentar()`. |
| **Mantenimiento** | Modelo lanzado en octubre de 2024; `faster-whisper` (v1.2.x) y `CTranslate2` (v4.x) tienen actividad continua en GitHub y soporte para CUDA 12. Única restricción de hardware: en la arquitectura Blackwell (`sm_120`) de NIMROD, CTranslate2 no soporta cuantización `int8`, por lo que es obligatorio ejecutarlo en `float16`. |
| **Calidad medida** | **`limpio`:** WER `0,0414` / CER `0,0227` · **`snr20`:** WER `0,0442` / CER `0,0235` · **`snr10`:** WER `0,0502` / CER `0,0256` · **`snr5`:** WER `0,0601` / CER `0,0306` · **`telefono`:** WER `0,0429` / CER `0,0234` · **`codec`:** WER `0,0426` / CER `0,0232`. **Degradación entre `limpio` y `snr5`: $\Delta\text{WER} = +0,0187$ (+45,2 % relativo), $\Delta\text{CER} = +0,0079$**. |

**Comentario:** Nos ha sorprendido la extraordinaria estabilidad de su curva de degradación: incluso con ruido severo a 5 dB (`WER = 0,0601`) mejora el resultado que obtuvo el baseline `small` en audio limpio (`0,0681`). Gracias a que su decodificador autorregresivo actúa como un modelo de lenguaje implícito, infiere por contexto gramatical palabras parcialmente enmascaradas por el ruido o consonantes finales atenuadas en banda telefónica. Sus fallos se concentran en nombres propios extranjeros (antropónimos en hindi del bloque FLEURS) y en cortes abruptos al inicio o final de intervenciones parlamentarias de VoxPopuli, donde ocasionalmente inserta una palabra alucinada al principio si hay ruido de micrófono previo.

---

## Modelo 2 — `facebook/wav2vec2-large-xlsr-53-spanish` (`jonatasgrosman/wav2vec2-large-xlsr-53-spanish`)

**Familia arquitectónica:** Codificador Convolucional + Transformer con cabezal **CTC** (*Connectionist Temporal Classification*), no autorregresivo (~315M parámetros)  
**Backend:** `transformers` (`Wav2Vec2ForCTC`, PyTorch) · **Precisión:** `float32`

| Criterio | Vuestra respuesta |
|---|---|
| **Licencia** | **Apache-2.0** tanto para los pesos del checkpoint como para la biblioteca `transformers` de Hugging Face. **Sí permite uso comercial**, modificación y distribución. |
| **Soporte de español** | **Sí**, el modelo base multilingüe (`wav2vec2-large-xlsr-53`, 53 idiomas) fue ajustado (*fine-tuned*) específicamente en español con Common Voice 6.1 y CSS10. **Medido por nosotros en NIMROD (200 enunciados, `limpio`): WER = `0,1607` (16,07 %) y CER = `0,0600` (6,00 %)**. |
| **Huella de VRAM** | **`1.982,0 MB`** de pico de VRAM medido en NIMROD mediante NVML (`MedidorVRAM`), con backend `transformers` y precisión `float32`. |
| **RTF** | **`0,0027`** (~370× más rápido que el tiempo real; transcribe los 32,5 min del corpus en solo ~5,3 s), medido en NIMROD separando el tiempo de carga (**`t_carga = 5,3060 s`**, el más lento en cargar) y descartando 2 pasadas con `calentar()`. |
| **Mantenimiento** | Checkpoint publicado en 2021 sin actualizaciones recientes de pesos, aunque totalmente funcional y sin *issues* bloqueantes en `transformers` 5.x y PyTorch 2.11. |
| **Calidad medida** | **`limpio`:** WER `0,1607` / CER `0,0600` · **`snr20`:** WER `0,1695` / CER `0,0646` · **`snr10`:** WER `0,2462` / CER `0,0941` · **`snr5`:** WER `0,3935` / CER `0,1679` · **`telefono`:** WER `0,1682` / CER `0,0626` · **`codec`:** WER `0,1654` / CER `0,0622`. **Degradación entre `limpio` y `snr5`: $\Delta\text{WER} = +0,2328$ (+144,9 % relativo), $\Delta\text{CER} = +0,1079$**. |

**Comentario:** Al realizar decodificación CTC *greedy* (`argmax` por ventana temporal en paralelo) sin decodificador autorregresivo ni modelo de lenguaje externo, su velocidad en GPU es imbatible (`RTF = 0,0027`) y jamás sufre alucinaciones. Sin embargo, la brecha entre su CER (`6,00 %`) y su WER (`16,07 %`) revela su debilidad fundamental: transcribe fonema a fonema sin conocimiento léxico ni ortográfico global. Basta con que falle o dude en una sola letra de una palabra (o elija una grafía fonética alternativa como *«sicología»* por *«psicología»*, o pierda una tilde) para que toda la palabra compute como error en el WER. Además, se derrumba cuando la SNR cae a 10 dB y 5 dB.

---

## Modelo 3 — `parakeet-tdt-0.6b-v3` (`nvidia/parakeet-tdt-0.6b-v3` / `sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8`)

**Familia arquitectónica:** **FastConformer-TDT** (*Token-and-Duration Transducer*, codificador FastConformer con submuestreo $8\times$ y decodificador Transducer con predicción conjunta de token y duración, ~600M parámetros)  
**Backend:** `sherpa-onnx` (motor ONNX Runtime, `nemo_transducer`) · **Precisión:** `int8`

| Criterio | Vuestra respuesta |
|---|---|
| **Licencia** | **CC-BY-4.0** (Creative Commons Attribution 4.0 International) para los pesos oficiales de NVIDIA (`nvidia/parakeet-tdt-0.6b-v3`) y **Apache-2.0** para el motor de inferencia `k2-fsa/sherpa-onnx`. **Sí permite uso comercial**, exigiendo únicamente dar crédito al creador original. |
| **Soporte de español** | **Sí**, el español está incluido de forma nativa entre los 25 idiomas europeos de la versión v3 (entrenado sobre el corpus multilingüe Granary). **Medido por nosotros en NIMROD (200 enunciados, `limpio`): WER = `0,0476` (4,76 %) y CER = `0,0229` (2,29 %)**. |
| **Huella de VRAM** | **`430,0 MB`** de pico de VRAM medido en NIMROD mediante NVML (`MedidorVRAM`), con backend `sherpa-onnx` y precisión `int8` (consume 6 veces menos memoria que Whisper y 4,6 veces menos que Wav2Vec2). |
| **RTF** | **`0,0321`** (~31× más rápido que el tiempo real, un 35 % más veloz que `large-v3-turbo`), medido en NIMROD con carga separada (**`t_carga = 1,1126 s`**) y descartando 2 pasadas de calentamiento con `calentar()`. |
| **Mantenimiento** | Modelo publicado por NVIDIA en 2025/2026; el repositorio `k2-fsa/sherpa-onnx` tiene mantenimiento muy activo con releases semanales. Para evitar conflictos de dependencias de `nemo_toolkit` con PyTorch 2.11 y respetar la protección PEP 668 (`externally-managed-environment`) de NIMROD, se desplegó limpiamente en un entorno virtual persistente (`/data/equipo/venv_sherpa`) con los grafos ONNX en `/data/equipo/modelos/`. |
| **Calidad medida** | **`limpio`:** WER `0,0476` / CER `0,0229` · **`snr20`:** WER `0,0564` / CER `0,0271` · **`snr10`:** WER `0,0655` / CER `0,0311` · **`snr5`:** WER `0,0853` / CER `0,0421` · **`telefono`:** WER `0,0521` / CER `0,0260` · **`codec`:** WER `0,0491` / CER `0,0250`. **Degradación entre `limpio` y `snr5`: $\Delta\text{WER} = +0,0377$ (+79,2 % relativo), $\Delta\text{CER} = +0,0192$**. |

**Comentario:** Ha sido el hallazgo técnico más interesante de la práctica. A diferencia de CTranslate2 (cuyos kernels `int8` fallan en la arquitectura Blackwell `sm_120`), la ejecución de los grafos ONNX cuantizados a `int8` mediante `sherpa-onnx` funciona sin errores y logra un **CER en limpio (`0,0229`) virtualmente idéntico al de `large-v3-turbo` (`0,0227`)** con solo **430 MB de VRAM**. Su mecanismo TDT salta fotogramas acústicos sin habla, lo que explica su baja latencia (`RTF = 0,0321`) y ausencia de alucinaciones largas. Donde cede terreno frente a Whisper es en ruido intenso (`snr5`: `0,0853` vs `0,0601`) y en oraciones parlamentarias con sintaxis subordinada compleja, debido a que la red de predicción de un Transducer tiene menor capacidad de modelado semántico a largo plazo que un decodificador Transformer con atención cruzada.

---

## Robustez: qué se rompe primero

Al analizar la curva de WER por condición acústica, **lo primero que se rompe es el modelo CTC (`wav2vec2-large-xlsr-53-spanish`) ante la caída de relación señal-ruido (`snr10` y `snr5`)**: mientras que en `snr20` su WER apenas sube de `0,1607` a `0,1695` ($+0,0088$), al bajar a `snr10` salta a `0,2462` ($+0,0855$) y en `snr5` se dispara hasta **`0,3935` ($+0,2328$ puntos absolutos, un $+144,9\text{ \%}$ de degradación)**. La razón es arquitectónica: CTC emite una distribución de probabilidad por cada ventana de 20 ms bajo una hipótesis de independencia condicional entre fotogramas; cuando el ruido a 5 dB enmascara los formantes y consonantes débiles, carece de un decodificador que imponga coherencia léxica y produce secuencias fragmentadas o sin sentido.

Entre los otros dos candidatos, **el modelo que mejor aguanta la caída de SNR es `large-v3-turbo`**, que pasa de `0,0414` en `limpio` a `0,0442` en `snr20`, `0,0502` en `snr10` y **`0,0601` en `snr5`** ($\Delta\text{WER} = +0,0187$). `parakeet-tdt-0.6b-v3` también demuestra una gran solidez gracias a la red de predicción de su Transducer (`0,0476` $\rightarrow$ `0,0564` $\rightarrow$ `0,0655` $\rightarrow$ `0,0853`), pero su degradación acumulada en `snr5` ($\Delta\text{WER} = +0,0377$) es exactamente el doble que la de Whisper.

En la **banda telefónica (`telefono`)**, el remuestreo $16\text{ kHz} \rightarrow 8\text{ kHz} \rightarrow 16\text{ kHz}$ elimina por el límite de Nyquist todo el contenido espectral por encima de **4 kHz**, que es precisamente la franja donde concentran su energía de fricción las consonantes fricativas sordas (`/s/`, `/f/`, `/θ/`).
* En **`wav2vec2`** ($\Delta\text{WER} = +0,0075$, de `0,1607` a `0,1682`) esto sí se traduce directamente en omisiones de `-s` de plural al final de palabra y confusiones entre fricativas.
* En **`large-v3-turbo`** ($\Delta\text{WER} = +0,0015$, de `0,0414` a `0,0429`) y **`parakeet-tdt-0.6b-v3`** ($\Delta\text{WER} = +0,0045$, de `0,0476` a `0,0521`), el impacto es mínimo porque el modelado contextual restaura las `-s` de plural y desambigua `/s/` frente a `/f/` por concordancia gramatical con los determinantes y verbos adyacentes.

En nuestro estudio no se da la paradoja de que el mejor modelo en `limpio` se desplome en ruido: **`large-v3-turbo` es simultáneamente el más preciso en `limpio` (`0,0414`) y el más robusto en `snr5` (`0,0601`), `telefono` (`0,0429`) y `codec` (`0,0426`)**, lo que refuerza sin ambigüedad su elección.

---

## Análisis de errores

Al ordenar los 200 enunciados por tasa de error (Celda 14) e inspeccionar los diez peores casos del conjunto junto con el comportamiento de nuestro modelo elegido, identificamos cuatro patrones bien definidos:

1. **Predominio del bloque espontáneo (`voxpopuli`, 7 de los 10 peores enunciados):** Mientras que `fleurs` consiste en lectura pausada, `voxpopuli` recoge intervenciones parlamentarias reales con habla rápida, subordinadas largas, cortes de micrófono al inicio o final del turno y ligeras divergencias entre el acta parlamentaria editada y las palabras literales del orador. Ejemplos claros en el Top-10:
   * **Reanálisis fonético por coarticulación / seseo (`WER = 0,35` y `WER = 0,23`):** *«deseo hacer referencia»* se transcribe como *«último a ser referencia»*; *«gracias a la ponente... siendo ponente alternativo»* pasa a *«gracias al aponente... siendo oponente alternativo»*; y *«fuimos ajenos»* (`WER = 0,28`) se segmenta como *«fuimos a genos»*.
   * **Pérdida de `/s/` implosiva con reajuste de concordancia en el decodificador (`WER = 0,25`):** En *«debido a unas estructuras de nuestros sistemas productivos tan injustas como ineficientes»*, al no percibir claramente la `-s` de *«unas estructuras»*, el modelo escribe *«una estructura»* y reajusta el adjetivo *«injustas»* a masculino *«injustos»* para concordar con *«sistemas productivos»*.
   * **Numerales y citas de reglamentos al inicio del corte (`WER = 0,27`):** Donde la referencia empieza bruscamente con *«261 sobre los derechos de los pasajeros...»* (Reglamento CE 261/2004), el modelo transcribe *«el 2001 de 2004 sobre los derechos de los pasajeros...»*.
2. **Nombres propios y términos extranjeros en `fleurs` (`WER = 0,54`, el peor enunciado del corpus):** La frase *«además lakkha singh interpretó el chhappan bhog bhajan junto al cantante raju khandekwak»* contiene antropónimos y términos musicales en hindi que ningún modelo en español puede deducir ortográficamente, transcribiéndose por aproximación fonética como *«Además, la cap-sync interpretó el Chapman Bachan junto al cantante Raju Kandekwak»*.
3. **Alucinación / inserción en bordes de audio (`WER = 0,44` en `voxpopuli`):** Aunque el uso de `beam_size=5` evitó bucles degenerativos al final de los audios, en un corte de VoxPopuli (*«Señora Presidenta, las pequeñas y medianas empresas...»*) el modelo inserta al comienzo *«lepta. Gracias, señora presidente...»* al intentar decodificar un residuo acústico previo al inicio del turno parlamentario, además de recortar *«de la Unión Europea»* al final.
4. **Errores que NO son errores de reconocimiento (~15 %–20 % de las palabras penalizadas en los peores enunciados):**
   * **Variantes ortográficas válidas en español:** En el enunciado de prueba (*«...incluso la psicología fueron aceptadas»*), `wav2vec2` escribe *«sicología»* mientras que `large-v3-turbo` y `parakeet-tdt` escriben *«psicología»*. Ambas están admitidas por la RAE, pero el WER penaliza *«sicología»*.
   * **Compuestos con guion y abreviaturas horarias (`WER = 0,41` en `fleurs`):** La referencia escribe *«antincendios... a las 11:35 p m»* y el modelo transcribe *«anti-incendios... a las 11.35 pm.»*. El guion y el punto en la hora junto con `pm` sin espacio provocan que tras `normalizar()` los tokens no coincidan, inflando el WER de la frase pese a que la transcripción es correcta.
   * **Acentuación de nombres propios y variantes de género (`WER = 0,19` y `0,44`):** *«fátima»* vs *«fatima»* (penalizado porque el normalizador conserva tildes a propósito) y *«Señora Presidenta»* vs *«señora presidente»*.
   * **Conclusión sobre el normalizador:** El normalizador **no debe** unificar variantes ortográficas abiertas porque cualquier lista manual de sinónimos ortográficos (`ps-/s-`, compuestos con `anti-`, siglas) sería arbitraria, rompería la comparabilidad entre los CSV de la clase y ocultaría qué modelos producen directamente la grafía culta estándar preferida por los usuarios.
