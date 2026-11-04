"""
Entregable de la Práctica 2: interfaz estable de transcripción.

Contrato:

    transcribe(ruta_audio: str) -> str

  - devuelve la transcripción en texto plano, SIN normalizar
    (la normalización la aplica `scripts/normalize.py` al medir);
  - acepta WAV de 16 kHz mono;
  - carga el modelo UNA SOLA VEZ y lo cachea a nivel de módulo.

La carga perezosa es parte del contrato: P3 llamará a esta función muchas
veces dentro de un bucle de diálogo y no puede recargar el modelo en cada
llamada.

EQUIPOS: rellenad la configuración de abajo y escribid el cuerpo de
`_cargar_modelo` y `_transcribir` para vuestro backend. El resto del fichero
no hace falta tocarlo.
"""

from __future__ import annotations

import functools
import os

from scripts.asr_util import dispositivo, sin_ruido

# ---------------------------------------------------------------------------
# Configuración del equipo — RELLENAD ESTO
# ---------------------------------------------------------------------------

MODELO = "large-v3-turbo"
BACKEND = "faster-whisper"       # faster-whisper | transformers | nemo | whisper.cpp | vosk | mlx
PRECISION = "float16"            # en NIMROD (sm_120) NUNCA int8 con faster-whisper
LICENCIA = "MIT"
IDIOMA = "es"


@functools.lru_cache(maxsize=1)
def _cargar_modelo():
    """Carga el modelo una sola vez. Devuelve el objeto que use vuestro backend."""
    if BACKEND == "faster-whisper":
        from faster_whisper import WhisperModel

        if PRECISION == "int8" and _en_blackwell():
            raise RuntimeError(
                "compute_type='int8' falla en la GPU de NIMROD (Blackwell, sm_120). "
                "Usad 'float16'."
            )

        # El silenciado es necesario: CTranslate2 vierte avisos desde C++ y
        # tapa la salida útil del cuaderno.
        # dispositivo() elige cuda/float16 en NIMROD y cpu/int8 en local.
        device, compute_type = dispositivo(PRECISION)
        with sin_ruido():
            return WhisperModel(MODELO, device=device, compute_type=compute_type)

    raise NotImplementedError(
        f"Backend '{BACKEND}' no implementado. Escribid aquí la carga de "
        "vuestro modelo y devolved el objeto correspondiente."
    )


def _en_blackwell() -> bool:
    """True si la GPU visible es la RTX PRO 5000 de NIMROD (sm_120)."""
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            if pynvml.nvmlDeviceGetCount() == 0:
                return False
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            mayor, _ = pynvml.nvmlDeviceGetCudaComputeCapability(h)
            return mayor >= 12
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        return False


def _transcribir(modelo, ruta_audio: str) -> str:
    """Devuelve el texto crudo que produce el modelo."""
    if BACKEND == "faster-whisper":
        with sin_ruido():
            segmentos, _ = modelo.transcribe(ruta_audio, language=IDIOMA, beam_size=5)
            return " ".join(s.text for s in segmentos).strip()

    raise NotImplementedError(f"Backend '{BACKEND}' no implementado.")


def transcribe(ruta_audio: str) -> str:
    """Transcribe un fichero de audio y devuelve el texto sin normalizar.

    Interfaz pública de la práctica. El modelo se carga en la primera llamada
    y se reutiliza en las siguientes.
    """
    if not os.path.exists(ruta_audio):
        raise FileNotFoundError(ruta_audio)
    return _transcribir(_cargar_modelo(), ruta_audio)


def precalentar() -> float:
    """Fuerza la carga del modelo y devuelve el tiempo en segundos.

    Llamadlo antes de cronometrar la inferencia: así el t_carga queda medido
    por separado y no contamina el RTF.
    """
    from scripts.metrics import cronometro

    with cronometro() as t:
        _cargar_modelo()
    return t.segundos


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("uso: python3 transcribe.py <fichero.wav>")
        raise SystemExit(1)
    print(f"carga: {precalentar():.2f} s")
    print(transcribe(sys.argv[1]))
