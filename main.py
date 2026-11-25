"""Compatibility entry point: python main.py or uvicorn main:app."""

import uvicorn

from model_harbor.app import create_app
from model_harbor.config import Settings

if __name__ == "__main__":
    settings = Settings()
    uvicorn.run("main:app", host=settings.host, port=settings.port)
else:
    app = create_app()
