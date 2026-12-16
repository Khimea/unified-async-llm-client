# Pre-entrega 1: cliente LLM asíncrono

Un cliente para usar OpenAI o Anthropic con la misma interfaz, con respuesta normal y en streaming.

## Cómo correrlo

Necesitás Python 3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Poné tu API key en el `.env` y después:

```powershell
python main.py
```

## Variables de entorno

- `LLM_PROVIDER`: `openai` o `anthropic`
- `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`: la del proveedor que uses
- `OPENAI_MODEL` / `ANTHROPIC_MODEL`: opcionales, para cambiar de modelo

## Archivos

- `schemas.py`: los modelos de Pydantic
- `clients.py`: la clase base y los dos clientes
- `manager.py`: elige el cliente según el `.env`
- `main.py`: prueba todo

## Nota

La temperatura se usa solo con OpenAI, porque la API de Anthropic ya no la recibe.
