"""ASGI entrypoint for `distillnet-serve`."""

from __future__ import annotations

import uvicorn

from distillnet_edge.api import create_app

app = create_app()


def run() -> None:
    uvicorn.run("distillnet_edge.asgi:app", host="0.0.0.0", port=8001, reload=False)
