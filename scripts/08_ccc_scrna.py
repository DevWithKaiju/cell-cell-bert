"""scRNA-seq of one CCC dataset: download, cell-type annotation and the LIANA reference network.

    uv run --project ccc python scripts/08_ccc_scrna.py --dataset ccl4
    uv run --project ccc python scripts/08_ccc_scrna.py --dataset liver
    uv run --project ccc python scripts/08_ccc_scrna.py --dataset brain
    uv run --project ccc python scripts/08_ccc_scrna.py --dataset brain_lps
    uv run --project ccc python scripts/08_ccc_scrna.py --dataset brain_mcao

Datasets: ccl4 (CCl4-injured liver, GSE212039), liver (normal liver, Liver Cell Atlas GSE192742),
brain (normal brain at 3 months, Tabula Muris Senis FACS), brain_lps (motor cortex after LPS, GSE211099),
brain_mcao (brain 24 hours after MCAO, GSE174574). The public files are downloaded to
``{data_dir}/{dataset}/`` (a download that is already there is reused). See ``ccbert.ccc.scrna`` for the settings.

Outputs: outputs/ccc/{dataset}/scrna/
    annotated.h5ad          normalized (log1p) expression with ``obs["cell_type"]`` (input of 12 and 13)
    cell_types.csv          cells per cell type before / after downsampling and the Cell Ontology ID
    liana_rank_aggregate.csv, cell_pairs.csv (directed)
    reference_pairs.csv     undirected cell-type pairs: a, b, n_sig, min_magnitude_rank, cl_a, cl_b, in_reference
    qc.csv, subclusters.csv, doublets.csv, doublet_summary.csv (ccl4 only; doublets are removed after annotation)
    qc.csv (brain_mcao: the 6 sham and MCAO mice that are clustered together)

@Author: Mei Yoshikawa
"""

import argparse
from pathlib import Path

import pandas as pd

from ccbert.ccc import scrna


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=scrna.DATASETS)
    p.add_argument("--data_dir", type=Path, default=Path("data/raw/ccc"))
    p.add_argument("--output_root", type=Path, default=Path("outputs/ccc"))
    args = p.parse_args()

    ds = args.dataset
    out = args.output_root / ds / "scrna"
    out.mkdir(parents=True, exist_ok=True)
    data_dir = args.data_dir / ds
    if ds == "ccl4":
        ad, n_before = scrna.load_ccl4(data_dir, out)
    elif ds == "liver":
        ad, n_before = scrna.load_liver(data_dir)
    elif ds == "brain":
        ad, n_before = scrna.load_brain(data_dir)
    elif ds == "brain_lps":
        ad, n_before = scrna.load_brain_lps(data_dir)
    else:
        ad, n_before = scrna.load_brain_mcao(data_dir, out)
    cl = scrna.CL[ds]
    counts = pd.DataFrame({"n_before_downsample": n_before, "n_used": ad.obs["cell_type"].value_counts()})
    counts["CL"] = counts.index.map(cl)
    if len(counts) != scrna.N_TYPES[ds] or counts["CL"].isna().any() or (counts["n_used"] < scrna.MIN_CELLS).any():
        raise ValueError(f"Unexpected cell types:\n{counts}")
    counts.to_csv(out / "cell_types.csv")
    print(counts.to_string())
    ad.write_h5ad(out / "annotated.h5ad")

    ref = scrna.reference_network(ad, cl, out)
    if len(ref) != scrna.N_PAIRS[ds]:
        raise ValueError(f"Expected {scrna.N_PAIRS[ds]} cell-type pairs, got {len(ref)}")
    print(f"{ds}: {len(counts)} cell types, {len(ref)} pairs, {int(ref['in_reference'].sum())} with significant LRs")
    print(ref.sort_values("n_sig", ascending=False).to_string())


if __name__ == "__main__":
    main()
