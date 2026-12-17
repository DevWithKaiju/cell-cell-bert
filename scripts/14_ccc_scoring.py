"""Scoring of the CCC inference methods against the literature networks of the five datasets.

    uv run --project ccc python scripts/14_ccc_scoring.py

Needs, for every dataset, scripts/08 (cell numbers), 11 (literature network) and 12 (LIANA+ methods), and 13
(CellChat in R) for ccl4, liver and brain (for brain_lps and brain_mcao if it has been run). Metrics: precision@k
(k = 10, 20; main), AUPRC, early precision, AUROC with a permutation p-value, Spearman, and the ratios to random;
baselines: cell count and co-occurrence (see ``ccbert.ccc.scoring``).

Outputs: outputs/ccc/scoring/
    scores.csv                                dataset, min_pos, method, n_pairs, n_positive_pairs, auroc, p_auroc,
                                              auprc, auprc_random, spearman, early_precision, precision_at_{k},
                                              auprc_ratio, epr, precision_at_{k}_ratio
    precision_at_{k}.png/.svg                 per dataset x threshold (dashed: random); ccl4, liver, brain
    auroc.png/.svg, auprc_ratio.png/.svg      (same panels)
    networks_{dataset}_min{t}.png/.svg        all datasets: literature network (red), top-k pairs of the method
                                              (blue) and the pairs in both (purple) for every method

@Author: Mei Yoshikawa
"""

import argparse
from pathlib import Path

import pandas as pd

from ccbert.ccc import scoring
from ccbert.ccc.network import MIN_POSITIVE_SENTENCES
from ccbert.ccc.scrna import DATASETS, MAIN_DATASETS, N_PAIRS


def load(root: Path, ds: str):
    sc = pd.read_csv(root / ds / "methods" / "pair_scores.csv")
    if "cellchat_original" in set(sc["method"]):
        raise ValueError(f"{ds}: cellchat_original already in the LIANA+ scores")
    cellchat_r = root / ds / "cellchat_r" / "pair_scores.csv"
    if ds in MAIN_DATASETS or cellchat_r.exists():
        sc = pd.concat([sc, pd.read_csv(cellchat_r)], ignore_index=True)
    lit = pd.read_csv(root / ds / "literature" / "literature_pairs.csv")[["a", "b", "n_positive", "n_cooccur"]]
    if len(lit) != N_PAIRS[ds]:
        raise ValueError(f"{ds}: expected {N_PAIRS[ds]} literature pairs, got {len(lit)}")
    n_cells = pd.read_csv(root / ds / "scrna" / "cell_types.csv", index_col=0)["n_used"]
    return scoring.with_baselines(sc, lit, n_cells), lit[["a", "b", "n_positive"]]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output_root", type=Path, default=Path("outputs/ccc"))
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS),
                   help="datasets to score, in this order (the permutations are drawn in this order)")
    args = p.parse_args()

    out = args.output_root / "scoring"
    out.mkdir(parents=True, exist_ok=True)
    data = {ds: load(args.output_root, ds) for ds in args.datasets}
    res, bands = scoring.score_all(data, MIN_POSITIVE_SENTENCES)
    res.to_csv(out / "scores.csv", index=False)
    print(res.round(3).to_string(index=False))
    keys = [(ds, t) for ds in args.datasets if ds in MAIN_DATASETS for t in MIN_POSITIVE_SENTENCES]
    if keys:
        scoring.figures(res, bands, keys, out)
    for ds, (sc, lit) in data.items():
        for t in MIN_POSITIVE_SENTENCES:
            scoring.network_figure(ds, sc, lit, t, out / f"networks_{ds}_min{t}")


if __name__ == "__main__":
    main()
