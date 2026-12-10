FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config.py db.py models.py redis_store.py auth.py prompts.py orchestrator.py routes_auth.py routes_chat.py main.py ./

ENV PYTHONUNBUFFERED=1

EXPOSE 8002

CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8002"]
