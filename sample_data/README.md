# Sample data

Tiny, committed samples for trying the system without any download.

- `sample_current_window.txt` — a "current window" of informal/social-media text (one
  per line). Feed it to the monitor:
  ```bash
  driftwatch monitor --window sample_data/sample_current_window.txt
  ```
  Against the news-trained reference it should flag **covariate/semantic drift**.

- `sample_monitor_request.json` — an example body for `POST /monitor` (texts + optional
  gold labels). The labels enable the performance/concept-drift detectors.

The full offline corpus (labelled reference news + the social-media OOD set) lives in
`src/driftwatch/data/samples.py`; the drift windows are generated deterministically by
`src/driftwatch/data/drift_inject.py`.
