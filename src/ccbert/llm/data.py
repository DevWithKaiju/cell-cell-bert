"""Evaluation and training sets for the LLM settings (replacement format).

Zero-shot LLMs and the API use no training data, so the paper generated them once for every PubMed sentence and
cut each split's test set (300) out of these predictions afterwards. SemMed is evaluated on its test set.
"""

from pathlib import Path

import pandas as pd

EVAL_SETS = ["pubmed", "semmed"]


def read_split(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"id": str})
    if df["id"].duplicated().any() or df[["sentence", "label"]].isna().any().any():
        raise ValueError(f"Duplicated ids or missing values in {path}")
    if set(df["label"].unique()) != {0, 1}:
        raise ValueError(f"{path} must contain both labels 0 and 1")
    return df[["id", "sentence", "label"]].astype({"label": int})


def load_eval_set(name: str, splits_dir: Path) -> pd.DataFrame:
    """``pubmed``: all 800 PubMed sentences (split 22 train + dev + test); ``semmed``: SemMed test (300)."""
    if name == "pubmed":
        d = splits_dir / "pubmed_split22"
        df = pd.concat([read_split(d / f"{n}_replacement.csv") for n in ("train", "dev", "test")], ignore_index=True)
    elif name == "semmed":
        df = read_split(splits_dir / "semmed" / "test_replacement.csv")
    else:
        raise ValueError(f"Unknown evaluation set {name!r}; expected one of {EVAL_SETS}")
    if df["id"].duplicated().any():
        raise ValueError(f"Duplicated ids in {name}")
    return df


def load_lora_data(train_data: str, split_seed: int, splits_dir: Path):
    """(train, dev, {"pubmed": test, "semmed": test}) as for the encoders.

    ``pubmed``: PubMed train (450); ``pubmed_semmed``: + SemMed train + val (1,200). Dev is PubMed dev (50).
    """
    pm = splits_dir / f"pubmed_split{split_seed}"
    sm = splits_dir / "semmed"
    train = read_split(pm / "train_replacement.csv")
    if train_data == "pubmed_semmed":
        train = pd.concat([train] + [read_split(sm / f"{n}_replacement.csv") for n in ("train", "val")],
                          ignore_index=True)
    elif train_data != "pubmed":
        raise ValueError(f"Unknown train_data {train_data!r}")
    if train["id"].duplicated().any():
        raise ValueError("Duplicated ids in the training data")
    tests = {"pubmed": read_split(pm / "test_replacement.csv"), "semmed": read_split(sm / "test_replacement.csv")}
    return train, read_split(pm / "dev_replacement.csv"), tests
