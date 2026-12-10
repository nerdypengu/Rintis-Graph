FROM python:3.10-slim

WORKDIR /app

COPY requirements-mcp.txt .
RUN pip install --no-cache-dir -r requirements-mcp.txt

COPY src/config.py src/recommender.py src/mcp_server.py src/api_server.py ./src/

ENV PYTHONUNBUFFERED=1
ENV MCP_TRANSPORT=streamable-http
ENV MCP_HOST=0.0.0.0
ENV MCP_PORT=8000
ENV MCP_PATH=/mcp

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "api_server:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
