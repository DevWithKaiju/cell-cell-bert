"""Fine-tune one encoder configuration with one training seed.

    # Main comparison (paper: 12 configurations x 2 training sets x 10 seeds on split 22)
    uv run python scripts/04_finetune_encoder.py --model_type R-ENT --pretrain cpt --train_data pubmed_semmed --seed 22

    # Alternative splits (24, 42): run scripts/02_make_splits.py --split_seeds 22 24 42 first
    uv run python scripts/04_finetune_encoder.py --model_type R-ENT --pretrain cpt --train_data pubmed --split_seed 24

    # Training-set size (paper: R-ENT + CPT, PubMed {50,100,200,450} x SemMed {0,200,400,800,1200} and PubMed 0 x SemMed 450)
    uv run python scripts/04_finetune_encoder.py --model_type R-ENT --pretrain cpt --n_pubmed 100 --n_semmed 400

Configurations: --model_type {R,B}-{CLS,ENT,HYB} and --pretrain {base,cpt}. ``base`` is PubMedBERT; ``cpt`` is the
continued-pretrained checkpoint for the markup (mizuno-group/ccbert-{R,B}-pretrained, see scripts/03_run_cpt.py).
Seeds used in the paper: 22 24 42 57 75 11 33 66 88 99.

Training data
    --train_data pubmed          PubMed train (450)
    --train_data pubmed_semmed   PubMed train + SemMed train + SemMed val ("PubMed+SemMed")
    --n_pubmed N --n_semmed M    N PubMed train rows + M SemMed (train + val) rows, half per label; the subsets are
                                 fixed across training seeds and nested (50 in 100 in 200 in 450)
The dev set is always PubMed dev (50). Test sets: PubMed test (300) and SemMed test (300).

Outputs: outputs/encoder/{run}/{model_type}-{pretrain}/{seed}/
    {pubmed,semmed}_test_predictions.csv, training_log.csv, train_ids.csv
    with {run} = split{S}/{train_data} or split{S}/pm{N}_sm{M}. A finished run is skipped.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ccbert.encoder.models import MODEL_TYPES
from ccbert.encoder.train import finetune

BASE_MODEL = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext"
CPT_MODELS = {"R": "mizuno-group/ccbert-R-pretrained", "B": "mizuno-group/ccbert-B-pretrained"}
# Subsampling seeds for the training-set size experiment (independent of the training seed)
SAMPLE_SEED_PUBMED, SAMPLE_SEED_SEMMED = 22, 1022


def read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"id": str})
    if df["id"].duplicated().any():
        raise ValueError(f"Duplicated ids in {path}")
    return df


def sample_balanced(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """n/2 rows per label: each label's rows are shuffled with ``seed`` and the first n/2 are taken."""
    if n % 2:
        raise ValueError(f"n must be even: {n}")
    rng = np.random.default_rng(seed)
    parts = []
    for label in (0, 1):
        rows = df[df["label"] == label]
        if len(rows) < n // 2:
            raise ValueError(f"Not enough rows with label {label}: {len(rows)} < {n // 2}")
        parts.append(rows.iloc[rng.permutation(len(rows))[:n // 2]])
    return pd.concat(parts, ignore_index=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_type", required=True, choices=MODEL_TYPES)
    p.add_argument("--pretrain", required=True, choices=["base", "cpt"])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--split_seed", type=int, default=22)
    p.add_argument("--train_data", choices=["pubmed", "pubmed_semmed"])
    p.add_argument("--n_pubmed", type=int)
    p.add_argument("--n_semmed", type=int)
    p.add_argument("--splits_dir", type=Path, default=Path("data/splits"))
    p.add_argument("--output_root", type=Path, default=Path("outputs/encoder"))
    p.add_argument("--keep_weights", action="store_true", help="Save the best model to best_model/")
    args = p.parse_args()
    sized = args.n_pubmed is not None or args.n_semmed is not None
    if sized == (args.train_data is not None):
        p.error("give either --train_data or --n_pubmed/--n_semmed")

    fmt = "replacement" if args.model_type.startswith("R") else "boundary"
    pm_dir, sm_dir = args.splits_dir / f"pubmed_split{args.split_seed}", args.splits_dir / "semmed"
    pm_train, pm_dev, pm_test = (read(pm_dir / f"{n}_{fmt}.csv") for n in ("train", "dev", "test"))
    sm_pool = pd.concat([read(sm_dir / f"{n}_{fmt}.csv") for n in ("train", "val")], ignore_index=True)
    sm_test = read(sm_dir / f"test_{fmt}.csv")

    if sized:
        n_pm, n_sm = args.n_pubmed or 0, args.n_semmed or 0
        run = f"pm{n_pm}_sm{n_sm}"
        train = pd.concat([sample_balanced(pm_train, n_pm, SAMPLE_SEED_PUBMED),
                           sample_balanced(sm_pool, n_sm, SAMPLE_SEED_SEMMED)], ignore_index=True)
    else:
        run = args.train_data
        train = pm_train if args.train_data == "pubmed" else pd.concat([pm_train, sm_pool], ignore_index=True)
    if train["id"].duplicated().any():
        raise ValueError("Duplicated ids in the training data")

    out = args.output_root / f"split{args.split_seed}" / run / f"{args.model_type}-{args.pretrain}" / str(args.seed)
    if (out / "pubmed_test_predictions.csv").exists():
        print(f"Skip (already finished): {out}")
        return
    out.mkdir(parents=True, exist_ok=True)
    train[["id", "label"]].to_csv(out / "train_ids.csv", index=False)

    model_path = BASE_MODEL if args.pretrain == "base" else CPT_MODELS[args.model_type[0]]
    print(f"{run} / {args.model_type}-{args.pretrain} / seed {args.seed} / {model_path}")
    print(f"train {len(train)}, dev {len(pm_dev)}, PubMed test {len(pm_test)}, SemMed test {len(sm_test)} -> {out}")
    finetune(train, pm_dev, {"pubmed_test": pm_test, "semmed_test": sm_test}, args.model_type, model_path, out,
             seed=args.seed, keep_weights=args.keep_weights)


if __name__ == "__main__":
    main()
