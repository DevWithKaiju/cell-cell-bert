"""Make the train/dev/test splits from the reconstructed corpus.

    uv run python scripts/02_make_splits.py                      # main split (seed 22)
    uv run python scripts/02_make_splits.py --split_seeds 22 24 42   # + the two alternative splits

Outputs (per split seed S):
    data/splits/semmed/{train,val,test}_{boundary,replacement}.csv     (same for every S)
    data/splits/pubmed_splitS/{train,dev,test}_{boundary,replacement}.csv
"""

import argparse
from pathlib import Path

import pandas as pd

from ccbert.data import splits


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus_dir", type=Path, default=Path("data/corpus"))
    p.add_argument("--out_dir", type=Path, default=Path("data/splits"))
    p.add_argument("--split_seeds", type=int, nargs="+", default=[22])
    args = p.parse_args()

    pubmed = splits.pubmed_boundary(pd.read_csv(args.corpus_dir / "pubmed.csv",
                                                dtype={"cell_a_id": str, "cell_b_id": str}))
    semmed = splits.semmed_boundary(pd.read_csv(args.corpus_dir / "semmed.csv"))
    for df, n in ((pubmed, 400), (semmed, 750)):
        if df["label"].value_counts().to_dict() != {0: n, 1: n}:
            raise ValueError(f"Unexpected label counts: {df['label'].value_counts().to_dict()}")

    sem_parts, removed = splits.split_semmed(semmed, pubmed)
    for name, df in sem_parts.items():
        splits.write_both_formats(df, args.out_dir / "semmed", name)
    print(f"SemMed: " + ", ".join(f"{k} {len(v)}" for k, v in sem_parts.items())
          + f" ({len(removed)} train/val rows removed: same sentence as a PubMed row)")

    for seed in args.split_seeds:
        parts = splits.split_pubmed(pubmed, seed)
        for name, df in parts.items():
            splits.write_both_formats(df, args.out_dir / f"pubmed_split{seed}", name)
        print(f"PubMed split {seed}: " + ", ".join(f"{k} {len(v)}" for k, v in parts.items()))


if __name__ == "__main__":
    main()
