# Práctica 2 — Reconocimiento automático del habla

**Equipo 7**

Integrantes y reparto del trabajo:

| Integrante | Rol principal | De qué se ocupó |
|---|---|---|
| Tomás Estrada Gómez | Candidatos y tercer backend | Elección de las tres familias, integración de parakeet-tdt-0.6b-v3 con sherpa-onnx, fichas de los seis criterios, modelos descartados y sección 2 del informe |
| Miryam Merchán León | Resultados y robustez | Tablas de resultados (S2 y S3), curva de degradación, análisis de robustez, transcribe.py y secciones 4 y 5 del informe |
| Sergio Velázquez López | Análisis de errores y decisión | Generación y escucha de las degradaciones, análisis de los 10 peores enunciados, falsos errores, comprobación de la entrega y secciones 6 y 7 del informe |
| Álvaro Zarzuela Moncada | Protocolo de medida y baseline | Repositorio, revisión del normalizador y el conjunto de evaluación, baseline con small (S1), protocolo de medida y secciones 1, 3 y anexos del informe |

---

## 1. Resumen

Para el archivo `transcribe.py` nos quedamos con large-v3-turbo usando faster-whisper en float16. Las tres cifras que medimos en NIMROD sobre los 200 audios del conjunto común y que justifican esta elección son:

- WER de 0,0414 en limpio (y CER de 0,0227). Es el que menos falla de los tres modelos que hemos probado. Parakeet se queda muy cerca con 0,0476, pero wav2vec2 sube hasta 0,1607.
- WER de 0,0601 en snr5. Cuando metemos el ruido fuerte de 5 dB, large-v3-turbo solo sube 0,0187 respecto a limpio. Parakeet sube el doble (0,0377, hasta 0,0853) y wav2vec2 se va a 0,3935.
- RTF de 0,0499 y tiempo de carga de 0,73 s, usando 2614 MB de VRAM. Transcribe unas 20 veces más rápido que el tiempo real y carga en menos de un segundo. Ocupa más memoria que Parakeet (430 MB), pero en la GPU de NIMROD o en cualquier gráfica normal de 8 GB cabe sin problema.

Además tiene licencia MIT, que deja usarlo en cualquier proyecto sin restricciones, y faster-whisper funciona bien tanto en GPU como en CPU. Si el sistema fuera para un ordenador o aparato con muy poca memoria, entonces elegiríamos parakeet-tdt-0.6b-v3.

## 2. Candidatos

Hemos elegido tres modelos de tres familias distintas: Whisper (encoder-decoder), wav2vec2 (CTC) y Parakeet de NVIDIA (Conformer / Transducer).

| Criterio | large-v3-turbo | facebook/wav2vec2-large-xlsr-53-spanish | parakeet-tdt-0.6b-v3 |
|---|---|---|---|
| Familia | Encoder-decoder (Whisper) | CTC (Wav2Vec2) | Conformer / Transducer (NeMo) |
| Backend y precisión | faster-whisper, float16 | transformers, float32 | sherpa-onnx, int8 |
| Licencia | MIT en pesos y código. Permite uso comercial | Apache-2.0 en pesos y código. Permite uso comercial | CC-BY-4.0 en pesos y Apache-2.0 en sherpa-onnx. Permite uso comercial citando al autor |
| Soporte del español | Sí, viene entre sus idiomas de entrenamiento. WER medido en limpio: 0,0414 (CER 0,0227) | Sí, entrenado para español con Common Voice y CSS10. WER medido en limpio: 0,1607 (CER 0,0600) | Sí, incluye español entre 25 idiomas europeos. WER medido en limpio: 0,0476 (CER 0,0229) |
| Memoria ocupada | 2614,0 MB de VRAM pico en NIMROD | 1982,0 MB de VRAM pico en NIMROD | 430,0 MB de VRAM pico en NIMROD |
| Velocidad | RTF 0,0499 y carga en 0,732 s (NIMROD) | RTF 0,0027 y carga en 5,306 s (NIMROD) | RTF 0,0321 y carga en 1,113 s (NIMROD) |
| Mantenimiento | Publicado en octubre de 2024. faster-whisper se actualiza seguido. En la GPU de NIMROD no va con int8, hay que poner float16 | Pesos de 2021 sin cambios recientes, pero funciona sin problemas con transformers 5 y PyTorch 2.11 | Modelo reciente de NVIDIA (v3). sherpa-onnx saca versiones nuevas muy a menudo |
| Calidad medida (WER / CER) | limpio: 0,0414 / 0,0227; snr20: 0,0442 / 0,0235; snr10: 0,0502 / 0,0256; snr5: 0,0601 / 0,0306; telefono: 0,0429 / 0,0234; codec: 0,0426 / 0,0232 | limpio: 0,1607 / 0,0600; snr20: 0,1695 / 0,0646; snr10: 0,2462 / 0,0941; snr5: 0,3935 / 0,1679; telefono: 0,1682 / 0,0626; codec: 0,1654 / 0,0622 | limpio: 0,0476 / 0,0229; snr20: 0,0564 / 0,0271; snr10: 0,0655 / 0,0311; snr5: 0,0853 / 0,0421; telefono: 0,0521 / 0,0260; codec: 0,0491 / 0,0250 |

Los dos primeros modelos ya venían en la caché de NIMROD y tenían el código puesto en el cuaderno. Para el tercero buscamos un modelo de la familia Conformer/NeMo que entendiera español y vimos parakeet-tdt-0.6b-v3. Como instalar NeMo entero suele dar fallos de versiones con PyTorch 2.11 y transformers 5, usamos la versión exportada a ONNX con la librería sherpa-onnx. Al intentar instalarlo con pip en NIMROD nos dio error de entorno protegido, así que hicimos un entorno virtual aparte en nuestra carpeta del equipo para no tocar el Python del servidor y desde ahí nos funcionó bien.

### Modelos descartados

- CohereLabs/cohere-transcribe-03-2026: lo llegamos a probar en un portátil en local (con una RTX 4060 de 8 GB) sobre las 12 frases de eval_local. Tiene licencia Apache-2.0, pesa 4,13 GB y en esas 12 frases salió muy bien (WER 0,0147, CER 0,0042, carga 11,9 s y RTF 0,125). Al final lo descartamos para NIMROD porque en Hugging Face es un repositorio cerrado que pide cuenta y token, necesitaba varias librerías que no venían en requirements.txt (accelerate, sentencepiece, protobuf) y había que descargar más de 4 GB que no estaban en la caché.
- NeMo completo (nemo_toolkit): no lo instalamos porque podía chocar con las versiones de PyTorch y transformers de NIMROD. Con sherpa-onnx pudimos usar el mismo modelo Parakeet sin romper nada.
- facebook/mms-1b-all: aunque ya estaba en la caché de NIMROD, también es CTC como wav2vec2, así que repetiríamos familia. Además su licencia (CC-BY-NC-4.0) no deja uso comercial.

## 3. Protocolo de medida

Todas las cifras que están en `resultados/resultados.csv` (las 18 filas) se han medido en NIMROD (GPU NVIDIA RTX PRO 5000 Blackwell de 47,8 GB, Python 3.12) sobre el conjunto común completo de 200 enunciados (32,5 minutos de audio) y sin tocar ningún archivo de la carpeta `scripts/`. El conjunto tiene 100 frases de FLEURS (habla leída limpia, licencia CC-BY-4.0) y 100 frases de VoxPopuli (debates del Parlamento Europeo, licencia CC0). Lo único que medimos en un portátil en local fue la prueba previa de cohere-transcribe sobre 12 frases, y esos datos no están metidos en el CSV.

Para que las medidas sean comparables hemos seguido este protocolo:

- Normalizador común (`scripts/normalize.py`): antes de calcular el WER y el CER, tanto el texto de referencia como lo que escribe el modelo pasan por el mismo normalizador. Pone todo en minúsculas, quita signos de puntuación, cambia números y horas a letras (por ejemplo 23:15 pasa a veintitrés quince y 3,5 a tres coma cinco) y pasa símbolos como € o % a palabras. Las tildes y las eñes se dejan a propósito porque en español cambian el significado de la palabra (año y ano, está y esta) y quitarlas escondería fallos reales. Sin normalizador, un modelo que escriba 23 y otro que escriba veintitrés darían WER distinto aunque los dos hayan acertado.
- Carga aparte de la inferencia: el tiempo que tarda en cargar el modelo se mide por separado con cronometro() en la columna t_carga_s. Cargar el modelo solo pasa una vez al arrancar el programa (en `transcribe.py` se guarda en caché con lru_cache) y luego se transcriben muchos audios. Si metiéramos la carga dentro del RTF, el número dependería de cuántos audios midas.
- Pasadas de calentamiento descartadas: antes de empezar a contar el tiempo de inferencia, `calentar()` transcribe dos veces el primer audio y descarta el resultado. La primera vez que se usa la GPU se inicia CUDA y se compilan kernels, y eso tarda mucho más de lo normal (en NIMROD con Whisper small la primera pasada da RTF 1,403 y las siguientes 0,053). Si no se quitan esas pasadas, el RTF sale mal.
- Medida de la VRAM: para la memoria de la gráfica usamos `MedidorVRAM` en lugar de `torch.cuda.max_memory_allocated()`. La función de PyTorch solo cuenta la memoria que pide PyTorch, así que con faster-whisper (que usa CTranslate2) o con sherpa-onnx (que usa ONNX) devolvería 0 MB sin avisar. `MedidorVRAM` pregunta al driver de NVIDIA mediante NVML y sirve para cualquier backend. Además, al pasar de un modelo a otro liberamos memoria con `del`, `gc.collect()` y `torch.cuda.empty_cache()`.

## 4. Resultados

En la sesión 1 hicimos primero el baseline con Whisper small (faster-whisper, float16) sobre los 200 audios en limpio para comprobar que todo funcionaba bien. Salió un WER de 0,0681 y un CER de 0,0294.

En la sesión 2 medimos los tres modelos elegidos en condición limpio con todo el protocolo de rendimiento en NIMROD:

| Modelo | Backend | Precisión | WER | CER | RTF medio | Carga (s) | VRAM pico (MB) |
|---|---|---|---:|---:|---:|---:|---:|
| large-v3-turbo | faster-whisper | float16 | 0,0414 | 0,0227 | 0,0499 | 0,732 | 2614,0 |
| facebook/wav2vec2-large-xlsr-53-spanish | transformers | float32 | 0,1607 | 0,0600 | 0,0027 | 5,306 | 1982,0 |
| parakeet-tdt-0.6b-v3 | sherpa-onnx | int8 | 0,0476 | 0,0229 | 0,0321 | 1,113 | 430,0 |

En la sesión 3 pasamos los tres modelos por las seis condiciones acústicas (18 filas en total):

| Condición | large-v3-turbo (WER / CER) | parakeet-tdt-0.6b-v3 (WER / CER) | wav2vec2-large-xlsr-53-spanish (WER / CER) |
|---|---:|---:|---:|
| limpio | 0,0414 / 0,0227 | 0,0476 / 0,0229 | 0,1607 / 0,0600 |
| snr20 | 0,0442 / 0,0235 | 0,0564 / 0,0271 | 0,1695 / 0,0646 |
| snr10 | 0,0502 / 0,0256 | 0,0655 / 0,0311 | 0,2462 / 0,0941 |
| snr5 | 0,0601 / 0,0306 | 0,0853 / 0,0421 | 0,3935 / 0,1679 |
| telefono | 0,0429 / 0,0234 | 0,0521 / 0,0260 | 0,1682 / 0,0626 |
| codec | 0,0426 / 0,0232 | 0,0491 / 0,0250 | 0,1654 / 0,0622 |
| Diferencia limpio a snr5 | +0,0187 | +0,0377 | +0,2328 |

![Curva de degradación de WER por condición acústica](curva_degradacion.png)

En el gráfico se ve muy claro que hay dos grupos. Por arriba va wav2vec2 (línea azul), que ya empieza mucho peor en limpio (0,1607) y cuando llega el ruido de 10 y 5 dB se dispara hasta casi 0,40. Abajo van large-v3-turbo (naranja) y parakeet-tdt-0.6b-v3 (verde) muy cerca uno del otro. En limpio y en codec casi empatan, pero conforme empeora el ruido la línea de Parakeet sube algo más que la de Whisper (en snr5 quedan en 0,0853 frente a 0,0601). Incluso con el ruido de 5 dB, large-v3-turbo saca mejor WER que el baseline small en limpio (0,0681).

En velocidad gana wav2vec2 por mucho (RTF 0,0027), seguido de Parakeet (0,0321) y de Whisper (0,0499), aunque los tres van sobrados para tiempo real. En memoria VRAM gana Parakeet de lejos con 430 MB frente a los 2614 MB de Whisper.

## 5. Robustez

Antes de medir escuchamos las degradaciones en el cuaderno. En codec (Opus a 16 kbps) el audio suena casi igual que el original, en telefono se oye más apagado y en snr5 hay partes donde ya cuesta entender bien lo que dicen por el ruido de fondo.

Lo primero que se rompe es wav2vec2 cuando baja la SNR. Con ruido suave (snr20) todavía se mantiene parecido a limpio (pasa de 0,1607 a 0,1695), pero en snr10 ya sube a 0,2462 y en snr5 llega a 0,3935 (sube 0,2328). Esto pasa porque un modelo CTC va sacando letras según lo que oye en cada trozo de audio, sin un decodificador que tenga en cuenta el resto de la frase. Cuando el ruido tapa una parte de la palabra, falla y escribe palabras sin sentido.

El que mejor aguanta el ruido es large-v3-turbo, que entre limpio y snr5 solo sube 0,0187 (de 0,0414 a 0,0601). Como tiene un decodificador autorregresivo que funciona como un modelo de lenguaje, aunque el ruido tape un sonido puede deducir la palabra por el contexto de la frase. Parakeet también aguanta bastante bien (sube 0,0377, hasta 0,0853) porque su arquitectura Transducer tiene en cuenta lo que ya ha ido sacando, pero pierde algo más que Whisper en ruido fuerte.

En la condición telefono, al bajar a 8 kHz y volver a subir a 16 kHz se pierde todo lo que está por encima de 4 kHz, que es justo donde viven las fricativas (/s/, /f/, /θ/). Al escuchar el audio se nota que las eses casi no se oyen. Aun así, el WER sube mucho menos que con el ruido: en large-v3-turbo solo sube +0,0015 (de 0,0414 a 0,0429), porque aunque no se oiga bien la -s del final, por el contexto y los artículos suele acertar los plurales; en Parakeet sube +0,0045 (de 0,0476 a 0,0521); y en wav2vec2 sube +0,0075 (de 0,1607 a 0,1682), que es donde más se nota que se come eses o confunde fricativas al no corregir por gramática. En codec casi no empeora ninguno porque Opus está hecho para voz.

En nuestro caso el mejor modelo en limpio (large-v3-turbo) no se hunde en snr5, sino que también es el más estable en todas las condiciones.

## 6. Análisis de errores

Ordenando los 200 enunciados por error y mirando los diez peores (sesión 1, celda 1.4), se ve claramente de dónde vienen casi todos los fallos:

| # | WER | Bloque | Qué falla en la frase |
|---:|---:|---|---|
| 1 | 0,54 | fleurs | Nombres propios extranjeros: «lakkha singh interpretó el chhappan bhog bhajan... raju khandekwak» sale como «la cap-sync interpretó el Chapman Bachan... Raju Kandekwak». |
| 2 | 0,44 | voxpopuli | Alucinación al principio y corte al final: añade «lepta. Gracias, señora presidente» donde la referencia decía «Señora Presidenta», y se come «de la Unión Europea» al final. |
| 3 | 0,41 | fleurs | Formato de palabras y hora: falla una letra en «esquipos», pero el resto es escribir «anti-incendios» y «11.35 pm» en vez de «antincendios» y «11:35 p m». |
| 4 | 0,35 | voxpopuli | Habla rápida en debate: confunde «hacer referencia» con «a ser referencia», cambia la tilde en «consideró» y se salta «relativas a». |
| 5 | 0,28 | voxpopuli | Se come las primeras palabras del audio, separa «ajenos» en «a genos» y quita la -s de «intactos». |
| 6 | 0,27 | voxpopuli | Número al principio del audio: donde pone «261 sobre los derechos...» transcribe «el 2001 de 2004 sobre los derechos...». |
| 7 | 0,25 | voxpopuli | Pierde la -s de «unas estructuras» (escribe «una estructura») y cambia «injustas» por «injustos» para que concuerde con «sistemas productivos». |
| 8 | 0,23 | voxpopuli | Habla rápida: junta «a la ponente» en «al aponente» y cambia «ponente» por «oponente». |
| 9 | 0,23 | voxpopuli | Cambia el orden de «actuar de manera reactiva y esperar» a «esperar a actuar de manera reactiva» y pone «produzca» en singular. |
| 10 | 0,19 | fleurs | Quita la tilde a «fátima» y junta «famosas en todo» como «famosa centro». |

Si agrupamos estos fallos salen cuatro cosas claras:

- Casi todos vienen del mismo bloque: 7 de los 10 peores enunciados son de VoxPopuli y solo 3 de FLEURS. El habla espontánea de los debates del Parlamento (más rápida y con cortes al inicio o final de las intervenciones) es bastante más difícil que la lectura limpia de FLEURS.
- Nombres propios y números: el peor error de todo el conjunto (0,54) es por nombres de personas y términos en hindi que el modelo intenta adaptar a palabras que conoce. En el caso 6 el fallo está en un número de reglamento al principio de la frase.
- Alucinaciones: no hemos visto bucles largos repitiendo frases al final del audio (al usar beam_size=5 con temperatura inicial 0), pero en el caso 2 sí mete texto raro al principio («lepta. Gracias...»), seguramente por ruido de micrófono antes de empezar a hablar.
- Errores que no son errores de reconocimiento: en varios casos el modelo ha entendido bien lo que se dice, pero el WER lo cuenta como fallo. Por ejemplo, en el primer enunciado del conjunto wav2vec2 escribió «sicología» donde la referencia pone «psicología» (las dos formas son válidas en español), mientras que Whisper y Parakeet pusieron «psicología». También pasa en el caso 3 con «anti-incendios» frente a «antincendios» y «11.35 pm» frente a «11:35 p m», o con los números romanos («siglo XXI» frente a «siglo veintiuno»).

Revisando los 20 peores enunciados a mano, estimamos que más o menos entre un 15 % y un 20 % de los errores que marca el WER son de este tipo (diferencias de formato, variantes válidas o pequeños retoques en las actas de VoxPopuli) y no fallos reales de oído del modelo.

Sobre si el normalizador debería unificar variantes ortográficas, creemos que no. Aunque evitaría penalizar a wav2vec2 por escribir «sicología», habría que mantener una lista enorme de excepciones (ps-/s-, palabras con guion, siglas, números romanos...) que nunca estaría terminada y haría que cada equipo normalizara distinto. Además, en un programa real queremos que el modelo escriba la forma habitual («psicología»). Por eso tiene sentido dejar el normalizador simple y fijo, y comentar estos casos aparte en el informe.

## 7. Decisión

El modelo que hemos dejado puesto en `transcribe.py` es large-v3-turbo (faster-whisper, float16, licencia MIT), con carga cacheada usando `lru_cache` para que solo cargue una vez en la P3.

La compensación que hemos aceptado al elegirlo es:

- Calidad y robustez frente a VRAM: large-v3-turbo ocupa 2614 MB de VRAM, bastante más que los 430 MB de parakeet-tdt-0.6b-v3. Aceptamos gastar esos ~2,2 GB más porque en NIMROD (47,8 GB) o en una gráfica normal de 8 GB sobra memoria incluso cargando a la vez el sintetizador de la P1 y lo de la P3. A cambio tenemos el mejor WER en las 6 condiciones y la mitad de subida cuando hay ruido fuerte (0,0601 en snr5 frente a 0,0853 de Parakeet y 0,3935 de wav2vec2).
- Velocidad frente a calidad: wav2vec2 es mucho más rápido (RTF 0,0027) y Parakeet algo más rápido (RTF 0,0321), pero con un RTF de 0,0499 Whisper ya es 20 veces más rápido que el tiempo real y además es el que antes carga (0,73 s). Para hablar con un asistente esa velocidad es más que suficiente.
- Licencia y facilidad de uso: tanto large-v3-turbo como faster-whisper tienen licencia MIT (sin pedir atribución como CC-BY-4.0), se mantienen activos y funcionan bien tanto en GPU como en CPU. Además, Whisper es la referencia más usada y tiene detrás muchas herramientas y librerías, lo que facilita integrarlo en cualquier proyecto. Usando beam_size=5 (que empieza en temperatura 0) reducimos también el riesgo de alucinaciones.

Si el proyecto fuera para un aparato con menos de 1 GB de memoria, solo hicieran falta idiomas europeos o se quisiera ahorrar costes de hardware atendiendo a mucha gente a la vez en una sola GPU, entonces sí nos quedaríamos con parakeet-tdt-0.6b-v3.

Como limitaciones del estudio, wav2vec2 lo hemos medido con argmax sin añadirle un modelo de lenguaje externo (que le ayudaría con la ortografía a costa de ser más lento), y el ruido de la sesión 3 es sintético para que todos los equipos comparen igual, pero no incluye ecos de habitación ni varias personas hablando a la vez.

## 8. Round-trip con P1 (opcional, bonificable)

No hemos realizado esta parte opcional.

---

## Anexos

### A.1 Tabla completa de `resultados/resultados.csv`

| equipo | modelo | backend | precision | condicion | entorno | wer | cer | rtf_medio | t_carga_s | vram_pico_mb | licencia |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|
| equipo-7 | large-v3-turbo | faster-whisper | float16 | limpio | nimrod | 0,0414 | 0,0227 | 0,0499 | 0,7320 | 2614,0 | MIT |
| equipo-7 | facebook/wav2vec2-large-xlsr-53-spanish | transformers | float32 | limpio | nimrod | 0,1607 | 0,0600 | 0,0027 | 5,3060 | 1982,0 | Apache-2.0 |
| equipo-7 | parakeet-tdt-0.6b-v3 | sherpa-onnx | int8 | limpio | nimrod | 0,0476 | 0,0229 | 0,0321 | 1,1126 | 430,0 | CC-BY-4.0 |
| equipo-7 | large-v3-turbo | faster-whisper | float16 | snr20 | nimrod | 0,0442 | 0,0235 | | | | MIT |
| equipo-7 | large-v3-turbo | faster-whisper | float16 | snr10 | nimrod | 0,0502 | 0,0256 | | | | MIT |
| equipo-7 | large-v3-turbo | faster-whisper | float16 | snr5 | nimrod | 0,0601 | 0,0306 | | | | MIT |
| equipo-7 | large-v3-turbo | faster-whisper | float16 | telefono | nimrod | 0,0429 | 0,0234 | | | | MIT |
| equipo-7 | large-v3-turbo | faster-whisper | float16 | codec | nimrod | 0,0426 | 0,0232 | | | | MIT |
| equipo-7 | facebook/wav2vec2-large-xlsr-53-spanish | transformers | float32 | snr20 | nimrod | 0,1695 | 0,0646 | | | | Apache-2.0 |
| equipo-7 | facebook/wav2vec2-large-xlsr-53-spanish | transformers | float32 | snr10 | nimrod | 0,2462 | 0,0941 | | | | Apache-2.0 |
| equipo-7 | facebook/wav2vec2-large-xlsr-53-spanish | transformers | float32 | snr5 | nimrod | 0,3935 | 0,1679 | | | | Apache-2.0 |
| equipo-7 | facebook/wav2vec2-large-xlsr-53-spanish | transformers | float32 | telefono | nimrod | 0,1682 | 0,0626 | | | | Apache-2.0 |
| equipo-7 | facebook/wav2vec2-large-xlsr-53-spanish | transformers | float32 | codec | nimrod | 0,1654 | 0,0622 | | | | Apache-2.0 |
| equipo-7 | parakeet-tdt-0.6b-v3 | sherpa-onnx | int8 | snr20 | nimrod | 0,0564 | 0,0271 | | | | CC-BY-4.0 |
| equipo-7 | parakeet-tdt-0.6b-v3 | sherpa-onnx | int8 | snr10 | nimrod | 0,0655 | 0,0311 | | | | CC-BY-4.0 |
| equipo-7 | parakeet-tdt-0.6b-v3 | sherpa-onnx | int8 | snr5 | nimrod | 0,0853 | 0,0421 | | | | CC-BY-4.0 |
| equipo-7 | parakeet-tdt-0.6b-v3 | sherpa-onnx | int8 | telefono | nimrod | 0,0521 | 0,0260 | | | | CC-BY-4.0 |
| equipo-7 | parakeet-tdt-0.6b-v3 | sherpa-onnx | int8 | codec | nimrod | 0,0491 | 0,0250 | | | | CC-BY-4.0 |

### A.2 Problemas propios encontrados al montar los candidatos

- Al instalar sherpa-onnx en NIMROD salió `externally-managed-environment` porque Ubuntu bloquea pip en el sistema. Lo resolvimos creando un entorno virtual en `/data/equipo/venv_sherpa` con `--system-site-packages` para no tocar el Python del contenedor.
- Al probar faster-whisper en local en Windows dio fallo con la librería `av` 19.0.2 (`unexpected keyword argument 'metadata_errors'`), y se arregló instalando `av<17`.
- Al probar cohere-transcribe en local, un token de Hugging Face de tipo fine-grained dio error 403 hasta que creamos un token normal de lectura.
