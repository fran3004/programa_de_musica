# TermAoke AI Music Player

Aplicación web Full-Stack con FastAPI, WebSockets, DSP en Python y Google GenAI/Gemini para reproducir canciones con ecualizador dinámico y letras LRC generadas por IA.

## Requisitos locales

- Python 3.11 o superior.
- Visual Studio Code.
- Una API key gratuita de Google AI Studio si quieres letras y mood generados por Gemini.

## Instalación en Visual Studio Code

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

Crea un archivo `.env` o exporta la variable en tu terminal:

```bash
export GEMINI_API_KEY="tu_api_key"
```

Si no configuras `GEMINI_API_KEY`, la app funciona en **Modo Instrumental**: analiza ritmo/frecuencias, genera una paleta local y mantiene el visualizador activo.

## Ejecutar

```bash
uvicorn Musica.programa:app --reload --host 0.0.0.0 --port 8000
```

Abre <http://localhost:8000> en tu navegador.

## Despliegue gratuito

El repositorio incluye `requirements.txt` y `Procfile`, por lo que puede desplegarse en Render, Koyeb o Hugging Face Spaces. Configura la variable de entorno `GEMINI_API_KEY` en el panel de la plataforma si deseas activar Gemini.
