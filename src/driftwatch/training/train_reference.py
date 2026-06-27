"""Fine-tune the REFERENCE classifier (the monitored model) — HF Trainer, macro-F1.

Trains an ``AutoModelForSequenceClassification`` (`distilbert-base-uncased` base, or
`roberta-base` / `microsoft/deberta-v3-base` / `answerdotai/ModernBERT-base`) on
(text -> topic) from the reference dataset (`fancyzhx/ag_news` default). Resume-safe
(``get_last_checkpoint``); bf16/tf32 on H100/A100; macro-F1 as the model-selection
metric. Heavy imports are lazy. After training, the reference-window baseline
artifact is built separately (``build_reference``).
"""

from __future__ import annotations

import json
from typing import Dict, Optional

from ..config import AppConfig
from ..logging_utils import get_logger
from ..models import model_registry as reg
from ..data.dataset import load_items, seed_split

logger = get_logger(__name__)


def train_reference(cfg: AppConfig, limit: Optional[int] = None, resume: bool = True,
                    base_model: Optional[str] = None) -> Dict:
    import numpy as np
    import torch
    from datasets import Dataset
    from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                              DataCollatorWithPadding, Trainer, TrainingArguments)
    from transformers.trainer_utils import get_last_checkpoint

    rc = cfg.reference
    model_id = base_model or rc.base_model
    torch.backends.cuda.matmul.allow_tf32 = bool(rc.tf32)

    train_items = load_items(cfg, split="train", limit=limit or cfg.data.max_train_samples)
    try:
        eval_items = load_items(cfg, split="test", limit=cfg.data.max_eval_samples)
    except Exception:
        eval_items = None
    if not eval_items or len(eval_items) <= 2:
        if len(train_items) > 50:
            eval_items = train_items[: min(400, len(train_items))]
        else:
            train_items, eval_items = seed_split(cfg.data.seed)
    logger.info("Training %s on %d items (eval %d)", model_id, len(train_items), len(eval_items))

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=rc.num_labels)

    def to_ds(items):
        return Dataset.from_dict({"text": [it.text for it in items],
                                  "labels": [int(it.label) for it in items]})

    def preprocess(batch):
        return tok(batch["text"], max_length=rc.max_length, truncation=True)

    train_ds = to_ds(train_items).map(preprocess, batched=True, remove_columns=["text"])
    eval_ds = to_ds(eval_items).map(preprocess, batched=True, remove_columns=["text"])
    collator = DataCollatorWithPadding(tok)

    from . import metrics as M

    def compute_metrics(eval_pred):
        logits, y = eval_pred
        pred = np.argmax(logits, axis=-1)
        m = M.classification_metrics(list(y), list(pred), rc.num_labels)
        return {"macro_f1": m["macro_f1"], "accuracy": m["accuracy"]}

    out_dir = rc.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    args = TrainingArguments(
        output_dir=str(out_dir), num_train_epochs=rc.num_train_epochs, learning_rate=rc.learning_rate,
        per_device_train_batch_size=rc.per_device_train_batch_size,
        per_device_eval_batch_size=rc.per_device_train_batch_size,
        weight_decay=rc.weight_decay, warmup_ratio=rc.warmup_ratio,
        bf16=bool(rc.bf16), fp16=bool(rc.fp16),
        eval_strategy="steps", save_strategy="steps", eval_steps=rc.eval_steps, save_steps=rc.save_steps,
        save_total_limit=2, logging_steps=50, seed=rc.seed, report_to=[],
        load_best_model_at_end=True, metric_for_best_model="macro_f1", greater_is_better=True)
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=eval_ds,
                      data_collator=collator, tokenizer=tok, compute_metrics=compute_metrics)
    last = get_last_checkpoint(str(out_dir)) if resume and out_dir.exists() else None
    if last:
        logger.info("Resuming from %s", last)
    trainer.train(resume_from_checkpoint=last)

    metrics = {}
    try:
        metrics = {k: float(v) for k, v in trainer.evaluate().items() if isinstance(v, (int, float))}
    except Exception as exc:
        logger.info("final eval failed (%s)", exc)

    version = reg.make_version(model_id)
    final_dir = out_dir / version
    trainer.save_model(str(final_dir))
    tok.save_pretrained(str(final_dir))
    reg.write_metadata(final_dir, version=version, base_model=model_id,
                       dataset_signature={"train": len(train_items), "dataset": cfg.data.dataset,
                                          "seed": cfg.data.seed}, metrics=metrics)
    reg.update_latest_pointer(out_dir, final_dir)
    (out_dir / "last_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("Reference classifier training done -> %s", final_dir)

    # build the reference-window baseline artifact from the freshly trained model
    try:
        from .build_reference import build_reference
        build_reference(cfg)
    except Exception as exc:
        logger.info("reference window build skipped (%s)", exc)

    return {"version": version, "model_dir": str(final_dir), "base_model": model_id,
            "n_train": len(train_items), "metrics": metrics}


__all__ = ["train_reference"]
