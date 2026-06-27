"""Combined ASGI app: the FastAPI service + the Gradio dashboard mounted at ``/ui``.

``uvicorn driftwatch.api.app_combined:app`` serves the REST API at the root and the
dashboard at ``/ui``. Gradio is mounted lazily; if it is unavailable the API still serves.
"""

from __future__ import annotations

from .main import app
from ..logging_utils import get_logger

logger = get_logger(__name__)

try:
    import gradio as gr  # noqa: F401
    from .dependencies import get_config
    from .ui import build_demo

    demo = build_demo(get_config())
    import gradio as _gr
    app = _gr.mount_gradio_app(app, demo, path="/ui")
    logger.info("Gradio dashboard mounted at /ui")
except Exception as exc:  # API still works without the UI
    logger.info("Gradio UI not mounted (%s)", exc)

__all__ = ["app"]
