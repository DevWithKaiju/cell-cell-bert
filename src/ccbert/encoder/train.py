"""Fine-tuning of an encoder model with early stopping on a dev set.

Settings used in the paper: schedule-free RAdam with a constant learning rate of 1e-5, batch size 16, weight decay
1e-4, dropout 0.1, at most 30 epochs, early stopping on the dev loss (patience 3) and evaluation of the epoch with
the lowest dev loss. Inputs are truncated/padded to 256 tokens.
"""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.metrics import accuracy_score, matthews_corrcoef
from transformers import EarlyStoppingCallback, Trainer, TrainingArguments
from transformers.trainer_utils import enable_full_determinism

from ccbert.encoder.models import build_model

MAX_LENGTH = 256


def _to_dataset(df: pd.DataFrame, tokenizer) -> Dataset:
    ds = Dataset.from_pandas(df[["sentence", "label"]].astype({"label": int}).reset_index(drop=True))
    ds = ds.map(lambda b: tokenizer(b["sentence"], truncation=True, padding="max_length", max_length=MAX_LENGTH),
                batched=True)
    ds.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
    return ds


def _metrics(eval_pred):
    logits, labels = eval_pred
    return {"accuracy": accuracy_score(labels, np.argmax(logits, axis=-1))}


def finetune(train: pd.DataFrame, dev: pd.DataFrame, tests: dict[str, pd.DataFrame], model_type: str,
             model_name_or_path: str, output_dir: Path, seed: int, learning_rate: float = 1e-5, batch_size: int = 16,
             max_epochs: int = 30, weight_decay: float = 1e-4, dropout_rate: float = 0.1, patience: int = 3,
             keep_weights: bool = False) -> dict[str, pd.DataFrame]:
    """Train, then predict each test set with the best epoch.

    Writes ``training_log.csv`` and, per test set, ``{name}_predictions.csv`` (``id, label, logit_0, logit_1, pred``,
    in the row order of the test set) to ``output_dir``. Returns the predictions.
    """
    output_dir = Path(output_dir)
    # Seed before building the model so that the new head and token embeddings are initialized reproducibly
    enable_full_determinism(seed)
    model, tokenizer = build_model(model_type, model_name_or_path, dropout_rate=dropout_rate)

    args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        logging_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        num_train_epochs=max_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        optim="schedule_free_radam",
        lr_scheduler_type="constant",
        seed=seed,
        data_seed=seed,
        full_determinism=True,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=_to_dataset(train, tokenizer),
        eval_dataset=_to_dataset(dev, tokenizer),
        processing_class=tokenizer,
        compute_metrics=_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=patience)],
    )
    trainer.train()
    pd.DataFrame(trainer.state.log_history).to_csv(output_dir / "training_log.csv", index=False)

    # load_best_model_at_end: the model now holds the epoch with the lowest dev loss
    predictions = {}
    for name, df in tests.items():
        logits = trainer.predict(_to_dataset(df, tokenizer)).predictions
        pred = df[["id", "label"]].reset_index(drop=True).assign(logit_0=logits[:, 0], logit_1=logits[:, 1],
                                                                  pred=logits.argmax(axis=1))
        pred.to_csv(output_dir / f"{name}_predictions.csv", index=False)
        print(f"[{name}] accuracy {accuracy_score(pred['label'], pred['pred']):.3f}, "
              f"MCC {matthews_corrcoef(pred['label'], pred['pred']):.3f}")
        predictions[name] = pred

    if keep_weights:
        trainer.save_model(str(output_dir / "best_model"))
    shutil.rmtree(output_dir / "checkpoints")
    return predictions
