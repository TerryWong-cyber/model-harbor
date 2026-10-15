FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HARBOR_HOST=0.0.0.0
COPY pyproject.toml README.md ./
COPY model_harbor ./model_harbor
COPY main.py ./
RUN pip install --no-cache-dir . && useradd --create-home harbor
USER harbor
EXPOSE 5057
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5057/health/live', timeout=3)"
CMD ["python", "main.py"]
