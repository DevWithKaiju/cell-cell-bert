"""Continued pretraining (masked language modelling) of PubMedBERT on the CPT corpus.

Three variants are used in the paper:

- ``R``: half of the sentences use the replacement text (``[CELL0]``/``[CELL1]``, added as tokens),
  the other half the plain sentence. Released as ``mizuno-group/ccbert-R-pretrained``.
- ``B``: half use boundary tags (``<E0>``.., added as special tokens), the other half the plain
  sentence. Released as ``mizuno-group/ccbert-B-pretrained``.
- ``notag``: every sentence is plain and no token is added (ablation of the entity markers; the
  resulting checkpoint is used for both R and B fine-tuning).

The half to keep plain is drawn with ``DataFrame.sample(frac=0.5, random_state=seed)`` over all rows
of the published corpus, as in the original run. Reproduction notes: B-CPT follows the original
procedure on the published rows (same row order and sampling). The original R and notag runs read
the same sentences from an in-house copy in a different row order (and, for R, took the plain half
from that copy), so R-CPT and notag-CPT are reproduced in procedure but not bit-for-bit.
"""

from pathlib import Path

import pandas as pd
from datasets import Dataset
from transformers import (
    BertForMaskedLM,
    BertTokenizerFast,
    DataCollatorForLanguageModeling,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

import markup  # cpt/markup.py

BASE_MODEL = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"

VARIANTS = ("R", "B", "notag")


def build_texts(corpus: pd.DataFrame, variant: str, seed: int) -> pd.Series:
    """Model input text per row of cpt_corpus.csv (unresolved rows are dropped after sampling)."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown CPT variant {variant!r}; expected one of {VARIANTS}")
    boundary = corpus["sentence"]
    plain = boundary.map(markup.strip_tags, na_action="ignore")
    if variant == "notag":
        texts = plain
    else:
        marked = boundary if variant == "B" else boundary.map(markup.to_replacement, na_action="ignore")
        plain_idx = corpus.sample(frac=0.5, random_state=seed).index
        texts = marked.copy()
        texts.loc[plain_idx] = plain.loc[plain_idx]
    return texts.dropna()


def run_cpt(corpus_csv: Path, variant: str, output_dir: Path, base_model: str = BASE_MODEL, seed: int = 42,
            learning_rate: float = 2e-5, weight_decay: float = 1e-4, warmup_ratio: float = 0.1,
            batch_size: int = 128, grad_accum: int = 4, max_epochs: int = 2, max_length: int = 128,
            limit: int | None = None):
    corpus = pd.read_csv(corpus_csv)
    texts = build_texts(corpus, variant, seed)
    if limit is not None:
        texts = texts.head(limit)
    print(f"[cpt] variant={variant}: {len(texts)} sentences (of {len(corpus)} corpus rows)")

    tokenizer = BertTokenizerFast.from_pretrained(base_model)
    if variant == "R":
        tokenizer.add_tokens(["[CELL0]", "[CELL1]"])
    elif variant == "B":
        tokenizer.add_special_tokens({"additional_special_tokens": ["<E1>", "</E1>", "<E0>", "</E0>"]})

    dataset = Dataset.from_dict({"text": texts.tolist()}).map(
        lambda b: tokenizer(b["text"], truncation=True, padding="max_length", max_length=max_length),
        batched=True, remove_columns=["text"],
    )
    split = dataset.train_test_split(test_size=0.05, seed=seed)

    model = BertForMaskedLM.from_pretrained(base_model)
    if variant != "notag":
        model.resize_token_embeddings(len(tokenizer))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=max_epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
        lr_scheduler_type="linear",
        logging_steps=200,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=200,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        dataloader_num_workers=8,
        fp16=True,
        optim="schedule_free_radam",
        seed=seed,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=split["train"],
        eval_dataset=split["test"],
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=True, mlm_probability=0.15),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=5, early_stopping_threshold=0.001)],
    )
    trainer.train()
    pd.DataFrame(trainer.state.log_history).to_csv(output_dir / "log_history.csv", index=False)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"[cpt] saved the best checkpoint (lowest eval loss) to {output_dir}")
