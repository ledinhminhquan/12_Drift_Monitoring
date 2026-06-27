# Deploying driftwatch as a Hugging Face Space (Docker SDK)

The repo ships a `Dockerfile` that runs the FastAPI service + the Gradio dashboard
(`/ui`). To host it as a Space:

1. Create a new Space → **Docker** SDK (blank template).
2. Push this repo to the Space (or add it as a remote). The root `Dockerfile` is used.
3. Set the Space to expose port **8000** (the API; the dashboard is mounted at `/ui`).
   To serve only the dashboard, set the Space `CMD`/`app_port` to run
   `python app/gradio_app.py` on **7860**.
4. (Optional) Space **secret** `DRIFTWATCH_LLM_API_KEY` enables the LLM incident-summary
   brain. It is **OFF by default** and the agent runs fully on rules without it.

## Notes
- The image installs the core + serving + report extras. The heavy ML libs (torch /
  transformers / sentence-transformers) are optional; without them the Space answers in
  **degraded mode** (TF-IDF reference model + hashing embedder + numpy detectors) — useful
  for a light, always-on demo.
- To serve a *trained* model + a real reference window, mount/copy the artifacts dir and
  point `DRIFTWATCH_ARTIFACTS_DIR` / `DRIFTWATCH_REFERENCE_DIR` at it (or bake them into
  the image), then build the reference window once with `driftwatch build-reference`.
- Endpoints: `GET /healthz`, `GET /version`, `POST /predict`, `POST /monitor`. Try
  `sample_data/sample_monitor_request.json` against `POST /monitor`.
- The monitor **recommends** review/retrain for a human — it never auto-retrains or auto-acts.
