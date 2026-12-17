"""Cell pairs of the literature of one CCC dataset, mapped to the cell types of its scRNA-seq.

    uv run --project ccc python scripts/09_ccc_cell_pairs.py --dataset ccl4

Abstracts: ccl4 = CCl4 / carbon tetrachloride + liver + mouse words; liver = liver + mouse words; brain = brain +
mouse words; brain_lps = brain + mouse + LPS words; brain_mcao = brain + mouse + stroke (MCAO) words (title + abstract;
see ``ccbert.ccc.literature``). The word flags of all abstracts with a cell pair are computed once and cached in
``{output_root}/abstract_flags.csv``. Needs the reference network of scripts/08_ccc_scrna.py.

Inputs: rebuilt from the Hugging Face release by scripts/01_reconstruct_dataset.py --ccc
    {cell_pairs_dir}/cell_pairs.csv        all PubMed cell pairs of the released pool
    {cell_pairs_dir}/abstracts.csv.gz      title + abstract of the pool abstracts
Outputs: outputs/ccc/{dataset}/literature/
    cell_pairs.csv       pairs of two different cell types: input columns + type_A, type_B
                         (input of scripts/10_ccc_llm_predict.py)
    cell_type_map.csv    Cell Ontology ID of each mention -> cell type
    report.txt           counts

@Author: Mei Yoshikawa
"""

import argparse
from pathlib import Path

import pandas as pd

from ccbert.ccc import literature, scrna
from ccbert.ccc.scrna import DATASETS, N_PAIRS, N_TYPES


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--cell_pairs_dir", type=Path, default=Path("data/cell_pairs"))
    p.add_argument("--output_root", type=Path, default=Path("outputs/ccc"))
    args = p.parse_args()

    ds = args.dataset
    ref = pd.read_csv(args.output_root / ds / "scrna" / "reference_pairs.csv")
    n_types = len(set(ref["a"]) | set(ref["b"]))
    if n_types != N_TYPES[ds] or len(ref) != N_PAIRS[ds]:
        raise ValueError(f"Unexpected reference: {n_types} cell types, {len(ref)} pairs")

    flags_path = args.output_root / "abstract_flags.csv"
    flags = None
    if flags_path.exists():
        flags = pd.read_csv(flags_path)
        if not set(literature.PATTERNS) <= set(flags.columns):   # made with fewer word lists: compute again
            flags = None
    if flags is None:
        flags = literature.abstract_flags(args.cell_pairs_dir)
        flags_path.parent.mkdir(parents=True, exist_ok=True)
        flags.to_csv(flags_path, index=False)
    pmids = literature.select_pmids(flags, ds)

    df = literature.read_pairs(args.cell_pairs_dir, pmids)
    parents = literature.load_isa(args.output_root / "cl-basic.obo")
    use, cmap = literature.cell_pairs(df, ref, parents, literature.MANUAL[ds], scrna.MAP_TYPES.get(ds))
    out = args.output_root / ds / "literature"
    out.mkdir(parents=True, exist_ok=True)
    use.to_csv(out / "cell_pairs.csv", index=False)
    cmap.to_csv(out / "cell_type_map.csv", index=False)

    a = use[["type_A", "type_B"]].min(axis=1)
    b = use[["type_A", "type_B"]].max(axis=1)
    lines = [
        f"{ds}: selected abstracts {len(pmids)} ({' & '.join(literature.SUBSETS[ds])})",
        f"abstracts with a cell pair {df['pmid'].nunique()}, cell pairs {len(df)}",
        f"pairs between two different cell types: {len(use)} (abstracts {use['pmid'].nunique()}, "
        f"sentences {use.groupby(['pmid', 'sent_id']).ngroups})",
        f"reference pairs co-occurring in the literature: {pd.MultiIndex.from_arrays([a, b]).nunique()}/{len(ref)}",
        "", "cell-type pairs (top 30):", pd.Series(list(zip(a, b))).value_counts().head(30).to_string(),
        "", "mentions per cell type:", pd.concat([use["type_A"], use["type_B"]]).value_counts().to_string(),
    ]
    (out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
