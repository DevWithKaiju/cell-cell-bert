"""Continued pretraining (MLM) of PubMedBERT on the reconstructed CPT corpus.

The R and B checkpoints of the paper are released (mizuno-group/ccbert-{R,B}-pretrained), so this step is
only needed to reproduce them or for the tag ablation (--variant notag), whose checkpoint is not released.
"""

import argparse
from pathlib import Path

from cpt import VARIANTS, run_cpt  # cpt/cpt.py (run as `uv run python cpt/run_cpt.py`)

CPT_DATA_DIR = Path("data/cpt")
OUTPUT_DIR = Path("outputs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--corpus", type=Path, default=CPT_DATA_DIR / "cpt_corpus.csv")
    parser.add_argument("--output_dir", type=Path, default=None, help="Default: outputs/cpt/{variant}")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="Only the first N sentences (smoke test)")
    parser.add_argument("--max_epochs", type=int, default=2)
    args = parser.parse_args()
    run_cpt(args.corpus, args.variant, args.output_dir or OUTPUT_DIR / "cpt" / args.variant, seed=args.seed,
            max_epochs=args.max_epochs, limit=args.limit)


if __name__ == "__main__":
    main()
