"""Generate the H100 AUTOPILOT Colab notebook as valid .ipynb JSON.

Run:  python notebooks/_build_notebook.py
Produces: notebooks/Drift_Monitoring_Colab_Training_H100_AUTOPILOT.ipynb

Building from a Python generator guarantees valid JSON. Mirrors the resume-safe,
GPU-auto-profiling, Colab-safe-install pattern proven in P02-P11.
"""

from __future__ import annotations

import json
from pathlib import Path

NB = "Drift_Monitoring_Colab_Training_H100_AUTOPILOT.ipynb"


def md(*lines):
    return {"cell_type": "markdown", "metadata": {}, "source": list(lines)}


def code(*lines):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": list(lines)}


cells = []

cells.append(md(
    "# 📉 NLP Model Drift Detection & Monitoring — Colab Training (H100 AUTOPILOT, resume-safe)\n",
    "\n",
    "Fine-tunes the **monitored reference classifier** (HF Trainer, macro-F1) on AG-News, builds the\n",
    "**reference-window** baseline artifact (embeddings + feature stats + predicted-label distribution),\n",
    "then evaluates the **drift-detector battery** (embedding-MMD + KS/PSI feature drift + prediction/\n",
    "confidence drift + Page-Hinkley concept drift) vs a single-KS baseline on induced drift windows.\n",
    "\n",
    "**How to use:** set the controls in cell 0, then **Runtime -> Run all**. Resume-safe (re-run cell 9).\n",
    "Auto-adapts H100/A100/L4/T4.\n",
    "\n",
    "> The monitor **recommends** review/retrain for a human - it never auto-retrains or auto-acts.\n",
))

cells.append(code(
    "#@title 0) Controls - set these, then `Runtime -> Run all`  { display-mode: \"form\" }\n",
    "GIT_REPO_URL = \"https://github.com/ledinhminhquan/driftwatch\"  #@param {type:\"string\"}\n",
    "GIT_BRANCH   = \"main\"  #@param {type:\"string\"}\n",
    "USE_DRIVE    = True     #@param {type:\"boolean\"}\n",
    "DRIVE_SUBDIR = \"driftwatch\"  #@param {type:\"string\"}\n",
    "\n",
    "# --- monitored model / data ---\n",
    "REF_BASE     = \"distilbert-base-uncased\"  #@param [\"distilbert-base-uncased\", \"roberta-base\", \"answerdotai/ModernBERT-base\", \"microsoft/deberta-v3-base\"]\n",
    "DATASET      = \"fancyzhx/ag_news\"  #@param [\"fancyzhx/ag_news\", \"stanfordnlp/imdb\"]\n",
    "NUM_LABELS   = 4   #@param {type:\"integer\"}\n",
    "DOMAIN_SHIFT = \"cardiffnlp/tweet_eval\"  #@param {type:\"string\"}\n",
    "DOMAIN_SHIFT_CONFIG = \"emotion\"  #@param {type:\"string\"}\n",
    "EMBEDDER     = \"BAAI/bge-small-en-v1.5\"  #@param [\"BAAI/bge-small-en-v1.5\", \"sentence-transformers/all-MiniLM-L6-v2\", \"BAAI/bge-base-en-v1.5\"]\n",
    "MAX_TRAIN_SAMPLES = 24000  #@param {type:\"integer\"}\n",
    "EPOCHS       = 3        #@param {type:\"integer\"}\n",
    "RUN_AUTOPILOT = True   #@param {type:\"boolean\"}\n",
    "HF_TOKEN     = \"\"       #@param {type:\"string\"}\n",
    "print('Controls set. Reference model =', REF_BASE, '| dataset =', DATASET, '| embedder =', EMBEDDER)\n",
))

cells.append(code(
    "#@title 1) Check the GPU\n",
    "import subprocess\n",
    "print(subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout or 'No GPU - Runtime>Change runtime type>GPU')\n",
))

cells.append(code(
    "#@title 2) Mount Drive + artifact paths & HF caches  (BEFORE importing torch)\n",
    "import os\n",
    "ART = '/content/artifacts'\n",
    "if USE_DRIVE:\n",
    "    try:\n",
    "        from google.colab import drive\n",
    "        drive.mount('/content/drive')\n",
    "        ART = f'/content/drive/MyDrive/{DRIVE_SUBDIR}/artifacts'\n",
    "    except Exception as e:\n",
    "        print('Drive mount skipped:', e)\n",
    "os.makedirs(ART, exist_ok=True)\n",
    "os.environ['DRIFTWATCH_ARTIFACTS_DIR'] = ART\n",
    "os.environ['DRIFTWATCH_REFERENCE_DIR'] = f'{ART}/reference'\n",
    "os.environ['HF_HOME'] = f'{ART}/hf_cache'\n",
    "os.makedirs(os.environ['HF_HOME'], exist_ok=True)\n",
    "if HF_TOKEN:\n",
    "    os.environ['HF_TOKEN'] = HF_TOKEN; os.environ['HUGGING_FACE_HUB_TOKEN'] = HF_TOKEN\n",
    "print('Artifacts ->', ART)\n",
))

cells.append(code(
    "#@title 3) Get the project source (git clone, or copy from Drive)\n",
    "import os\n",
    "os.chdir('/content')\n",
    "if os.path.isdir('/content/driftwatch'):\n",
    "    os.chdir('/content/driftwatch'); os.system('git pull')\n",
    "elif GIT_REPO_URL and 'ledinhminhquan' not in GIT_REPO_URL:\n",
    "    os.system(f'git clone -b {GIT_BRANCH} {GIT_REPO_URL} /content/driftwatch'); os.chdir('/content/driftwatch')\n",
    "else:\n",
    "    drive_src = f'/content/drive/MyDrive/{DRIVE_SUBDIR}/driftwatch'\n",
    "    if os.path.isdir(drive_src):\n",
    "        os.system(f'cp -r {drive_src} /content/driftwatch'); os.chdir('/content/driftwatch')\n",
    "    else:\n",
    "        raise SystemExit('Set GIT_REPO_URL to your repo, or upload the project to Drive at ' + drive_src)\n",
    "print('cwd =', os.getcwd()); print(sorted(os.listdir('.'))[:20])\n",
))

cells.append(code(
    "#@title 4) Install dependencies (Colab-safe: NEVER reinstall torch)\n",
    "!pip -q install -r requirements_colab.txt\n",
    "!pip -q install -e . --no-deps\n",
    "print('deps installed')\n",
))

cells.append(code(
    "#@title 5) Verify environment + performance knobs (TF32)\n",
    "import torch\n",
    "print('torch', torch.__version__, '| CUDA', torch.cuda.is_available())\n",
    "if torch.cuda.is_available():\n",
    "    torch.backends.cuda.matmul.allow_tf32 = True\n",
    "    torch.backends.cudnn.allow_tf32 = True\n",
    "    print('GPU:', torch.cuda.get_device_name(0))\n",
    "import driftwatch, transformers, datasets\n",
    "print('driftwatch', driftwatch.__version__, '| transformers', transformers.__version__)\n",
))

cells.append(code(
    "#@title 6) Auto GPU profile (reference-classifier batch + precision)\n",
    "import torch\n",
    "name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'\n",
    "n = name.upper()\n",
    "if 'H100' in n:     BATCH, PREC = 64, 'bf16'\n",
    "elif 'A100' in n:   BATCH, PREC = 64, 'bf16'\n",
    "elif 'L4' in n:     BATCH, PREC = 16, 'bf16'\n",
    "elif 'T4' in n:     BATCH, PREC = 8,  'fp16'\n",
    "else:               BATCH, PREC = 8,  'fp16'\n",
    "if any(k in REF_BASE.lower() for k in ('large', 'deberta-v3')): BATCH = max(8, BATCH // 2)\n",
    "BF16 = (PREC == 'bf16') and torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False\n",
    "FP16 = (not BF16) and torch.cuda.is_available()\n",
    "TF32 = ('H100' in n or 'A100' in n or 'L4' in n)\n",
    "print(f'GPU={name} -> batch={BATCH} precision={\"bf16\" if BF16 else (\"fp16\" if FP16 else \"fp32\")}')\n",
))

cells.append(code(
    "#@title 7) Write the Colab training config  (configs/train_colab.yaml)\n",
    "import yaml, os\n",
    "cfg = {\n",
    "  'project_title': 'NLP Model Drift Detection & Monitoring System', 'author': 'Le Dinh Minh Quan', 'student_id': '23127460',\n",
    "  'data': {'dataset': DATASET, 'num_labels': int(NUM_LABELS), 'use_hf': True,\n",
    "           'max_train_samples': int(MAX_TRAIN_SAMPLES), 'max_eval_samples': 4000,\n",
    "           'domain_shift_dataset': DOMAIN_SHIFT, 'domain_shift_config': DOMAIN_SHIFT_CONFIG, 'seed': 42},\n",
    "  'reference': {'base_model': REF_BASE, 'max_length': 256, 'num_labels': int(NUM_LABELS),\n",
    "                'num_train_epochs': int(EPOCHS), 'learning_rate': 2.0e-5,\n",
    "                'per_device_train_batch_size': int(BATCH),\n",
    "                'bf16': bool(BF16), 'fp16': bool(FP16), 'tf32': bool(TF32), 'eval_steps': 200, 'save_steps': 200},\n",
    "  'embedder': {'model': EMBEDDER, 'fallback': 'sentence-transformers/all-MiniLM-L6-v2', 'dim': 384, 'batch_size': 128},\n",
    "  'drift': {'reference_size': 2000, 'window_size': 1000, 'min_window': 100, 'alpha': 0.05,\n",
    "            'correction': 'fdr_bh', 'mmd_n_permutations': 100, 'mmd_sample': 500,\n",
    "            'ph_lambda': 25.0, 'ph_min_instances': 30, 'use_c2st': False},\n",
    "  'agent': {'alpha': 0.05, 'sustained_windows': 3, 'retrain_on_perf_drop': 0.10, 'min_window': 100},\n",
    "}\n",
    "os.makedirs('configs', exist_ok=True)\n",
    "yaml.safe_dump(cfg, open('configs/train_colab.yaml','w'), sort_keys=False)\n",
    "print(open('configs/train_colab.yaml').read())\n",
))

cells.append(code(
    "#@title 8) Sanity-check the datasets (streaming probe)\n",
    "!PYTHONPATH=src python -m driftwatch.cli --config configs/train_colab.yaml data\n",
))

cells.append(md(
    "## ONE BUTTON - autopilot (resume-safe)\n",
    "Trains the baseline + the reference classifier, builds the reference window, evaluates the detector\n",
    "battery vs the baseline, calibrates alpha, runs analysis, and writes **report.pdf + slides.pptx +\n",
    "grading + a submission bundle**. Re-run to resume from the last checkpoint.\n",
))

cells.append(code(
    "#@title 9) ONE BUTTON autopilot  (re-run to resume)\n",
    "import os\n",
    "if RUN_AUTOPILOT:\n",
    "    os.system('PYTHONPATH=src python -m driftwatch.cli --config configs/train_colab.yaml autopilot '\n",
    "              f'--limit {int(MAX_TRAIN_SAMPLES)}')\n",
    "else:\n",
    "    print('RUN_AUTOPILOT is off - use the individual steps below.')\n",
))

cells.append(md("## Individual steps (optional) - idempotent + resume-safe\n"))

cells.append(code(
    "#@title 10a) Fine-tune the reference classifier (resumes from the last checkpoint) + build the reference window\n",
    "!PYTHONPATH=src python -m driftwatch.cli --config configs/train_colab.yaml train-reference --limit $MAX_TRAIN_SAMPLES --base-model \"$REF_BASE\"\n",
))

cells.append(code(
    "#@title 10b) Train the TF-IDF baseline (sklearn, fast) + (re)build the reference window\n",
    "!PYTHONPATH=src python -m driftwatch.cli --config configs/train_colab.yaml train-baseline\n",
    "!PYTHONPATH=src python -m driftwatch.cli --config configs/train_colab.yaml build-reference\n",
))

cells.append(code(
    "#@title 10c) Evaluate the detectors (balanced-acc / FPR / per-type recall) + calibrate alpha\n",
    "!PYTHONPATH=src python -m driftwatch.cli --config configs/train_colab.yaml evaluate\n",
    "!PYTHONPATH=src python -m driftwatch.cli --config configs/train_colab.yaml tune\n",
))

cells.append(code(
    "#@title 11) Diagnostics: eval summary + model metadata\n",
    "import json, glob, os\n",
    "rd = os.path.join(os.environ['DRIFTWATCH_ARTIFACTS_DIR'], 'runs', 'eval', 'latest.json')\n",
    "if os.path.exists(rd):\n",
    "    d = json.load(open(rd))\n",
    "    print('SUMMARY:', json.dumps(d.get('summary', {}), indent=2))\n",
    "    print('full per-type recall:', d.get('full_battery', {}).get('per_type_recall'))\n",
    "    print('baseline per-type recall:', d.get('baseline_single_ks', {}).get('per_type_recall'))\n",
    "for m in glob.glob(os.path.join(os.environ['DRIFTWATCH_ARTIFACTS_DIR'], 'models', 'reference_classifier', '*', 'model_meta.json')):\n",
    "    print(m); print(json.dumps(json.load(open(m)), indent=2)[:500])\n",
))

cells.append(md("## Test the trained monitor\n"))

cells.append(code(
    "#@title 12) Monitor a drifted window (social-media) + classify with the trained model\n",
    "!printf 'omg that goal was INSANE last nite cant believe we won lmaooo\\nstocks goin crazy rn bought the dip lets gooo\\nthis new ai thing is kinda scary but also super cool idk\\nngl the new phone update is trash battery dies in like 2 hrs smh\\nref needs glasses fr that was NOT a penalty robbed us\\n' > /content/win.txt\n",
    "!PYTHONPATH=src python -m driftwatch.cli --config configs/train_colab.yaml monitor --window /content/win.txt --no-save\n",
    "print('\\n--- predict ---')\n",
    "!PYTHONPATH=src python -m driftwatch.cli --config configs/train_colab.yaml predict --text 'The central bank kept its benchmark interest rate unchanged amid stable inflation.'\n",
))

cells.append(code(
    "#@title 13) Locate deliverables (report.pdf + slides.pptx + bundle)\n",
    "import glob, os\n",
    "base = os.environ['DRIFTWATCH_ARTIFACTS_DIR']\n",
    "for pat in ['submission/*/report.pdf', 'submission/*/slides.pptx', 'submission/*/submission_bundle.zip']:\n",
    "    for f in glob.glob(os.path.join(base, pat)):\n",
    "        print(round(os.path.getsize(f)/1024, 1), 'KB', f)\n",
))

cells.append(code(
    "#@title 14) (Optional) Serve the API + Gradio dashboard\n",
    "# !PYTHONPATH=src python -m driftwatch.cli --config configs/infer.yaml serve --ui --port 7860\n",
    "print('Uncomment to serve. On Colab add a tunnel (e.g. cloudflared) to expose :7860.')\n",
))

cells.append(md(
    "## Final checklist\n",
    "- [ ] GPU profile picked a sensible batch/precision\n",
    "- [ ] `train-reference` wrote `models/reference_classifier/<version>/` + `build-reference` wrote `reference/reference_window.json`\n",
    "- [ ] `evaluate` shows the **full battery beating the single-KS baseline** on balanced accuracy, with **FPR near 0.05**\n",
    "- [ ] per-type recall shows embedding-MMD catching **covariate_semantic** drift the baseline misses, and the performance signal catching **concept** drift\n",
    "- [ ] `report.pdf` + `slides.pptx` + `submission_bundle.zip` exist under `artifacts/submission/`\n",
    "- [ ] Remember: the monitor **recommends, never auto-retrains**; abstain on insufficient data is a valid outcome\n",
))


def main():
    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "toc_visible": True},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    out = Path(__file__).resolve().parent / NB
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    json.loads(out.read_text(encoding="utf-8"))   # validate
    print(f"wrote {out}  ({len(cells)} cells)")


if __name__ == "__main__":
    main()
