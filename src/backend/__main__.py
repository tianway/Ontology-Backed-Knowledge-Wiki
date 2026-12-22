"""API process entry point: ``python -m backend``."""

from __future__ import annotations

import os

import uvicorn

from .api import create_app


def main() -> None:
    app = create_app()
    host = os.getenv('API_HOST') or os.getenv('HOST') or '0.0.0.0'
    port = int(os.getenv('API_PORT') or os.getenv('PORT') or '8000')
    uvicorn.run(app, host=host, port=port)


if __name__ == '__main__':
    main()
