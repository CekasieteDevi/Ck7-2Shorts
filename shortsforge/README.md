# ShortsForge

Pipeline que toma un video largo de gameplay y genera candidatos a Shorts: transcribe, detecta los mejores momentos con IA, y exporta timelines listos para editar en DaVinci Resolve (o los renderiza automáticamente en vertical).

## Instalar en una PC nueva

### 1. Requisitos

- **Python 3.11+**
- **ffmpeg** (extracción de audio, cortes, render). Instalar con:
  ```
  winget install -e --id Gyan.FFmpeg
  ```
  Después de instalar, abrí una terminal **nueva** (el PATH no se actualiza en la que ya tenías abierta).
- **Claude Code CLI**, logueado con la misma cuenta (Pro/Max). El paso de detección (STEP 4) usa `claude -p` por debajo — no la API paga, así que no genera costo aparte de tu suscripción.
- **DaVinci Resolve** (gratis) en la PC donde vayas a editar — no hace falta en la PC donde corre el pipeline.

### 2. Clonar e instalar dependencias

```
git clone https://github.com/CekasieteDevi/Ck7-2Shorts.git
cd Ck7-2Shorts/shortsforge
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Para correr los tests (opcional): `.venv\Scripts\python.exe -m pip install -r requirements-dev.txt`

### 3. Llevar el video original

**El video en sí NO viaja con git** (son archivos de varios GB, están afuera del repo a propósito). Copialo a la nueva PC por afuera — pendrive, disco externo, o algún drive en la nube. La carpeta `data/` y `output/` tampoco viajan (son cache/resultados locales, se regeneran).

## Uso

### Interfaz web (recomendado, sin comandos)

```
.venv\Scripts\python.exe cli.py ui
```

Se abre solo en el navegador (`localhost:8000`). Ahí: pegás o explorás la ruta al video, elegís qué rango del video analizar con el slider, y corrés cada paso con un botón (con el progreso en vivo).

### Por CLI

```
.venv\Scripts\python.exe cli.py pipeline "C:\ruta\al\video.mp4" --yes
```

Corre ingest → transcribe → analyze → detect → rank → export en secuencia. Subcomandos individuales: `ingest`, `transcribe`, `analyze`, `detect`, `rank`, `export`, `render`, `research`. Cada uno acepta `--force` para re-generar, y `--help` para ver todas las opciones.

## Configuración

Todo se ajusta en `config.yaml`:

- **`transcribe.model`**: `large-v3` (mejor calidad, lento sin GPU) o `medium`/`small` (más rápido). Sin GPU (CUDA), corre en CPU y `large-v3` puede tardar bastante en videos largos.
- **`detect.model`**: alias de Claude Code (`sonnet`, `opus`, `haiku`).
- **`render.enabled`**: en `false` por default (el render final es opcional). Poner en `true` para generar el MP4 vertical con subtítulos quemados. Si tenés facecam, configurar `render.layout: facecam_top_gameplay_bottom` y las coordenadas en `render.facecam`.

## Resultados

Por cada video procesado, en `output/{nombre del video}/`:

- **`.fcpxml`**: timeline por clip, para importar en Resolve (`File → Import Timeline`). Apunta al video original por su ruta absoluta — si el video quedó en otra ruta en esta PC, Resolve va a pedir reconectar el archivo ("relink"), es normal.
- **`.edl`**: mismo corte en formato más viejo/simple, por si el `.fcpxml` no importa bien.
- **`.srt`**: subtítulos del clip, re-ajustados a que arranquen en 0.
- **`report.md`**: resumen de todos los clips candidatos con su score y por qué la IA los eligió.
- **`render/*.mp4`** (si `render.enabled: true`): video vertical final, listo para subir.
