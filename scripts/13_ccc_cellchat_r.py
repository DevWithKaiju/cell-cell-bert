"""The original CellChat (R) on one CCC dataset, scored per undirected cell-type pair.

    bash scripts/ccc/setup_cellchat_env.sh                     # once: R environment in envs/cellchat
    uv run --project ccc python scripts/13_ccc_cellchat_r.py --dataset ccl4

Writes the normalized expression of ``annotated.h5ad`` (scripts/08_ccc_scrna.py) as Matrix Market, runs
scripts/ccc/cellchat.R (standard CellChat workflow with CellChatDB.mouse: Secreted Signaling, ECM-Receptor,
Cell-Cell Contact; triMean; filterCommunication(min.cells = 20); seed 22), and counts the interactions with
pval <= 0.05 per undirected cell-type pair. Pairs without any inferred interaction get 0.
The scoring (scripts/14_ccc_scoring.py) needs it for ccl4, liver and brain; for brain_lps and brain_mcao it is used
if it has been run.

Outputs: outputs/ccc/{dataset}/cellchat_r/
    lr.csv, session_info.txt   output of cellchat.R
    pair_scores.csv            method (cellchat_original), a, b, n_sig, n_lr, cl_a, cl_b

@Author: Mei Yoshikawa
"""

import argparse
import subprocess
from pathlib import Path

import pandas as pd

from ccbert.ccc.methods import PVAL_THRESHOLD, cellchat_r_scores
from ccbert.ccc.scrna import CL, DATASETS, MIN_CELLS, N_PAIRS, SEED

R_SCRIPT = Path(__file__).resolve().parent / "ccc" / "cellchat.R"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--rscript", type=Path, default=Path("envs/cellchat/bin/Rscript"))
    p.add_argument("--output_root", type=Path, default=Path("outputs/ccc"))
    args = p.parse_args()

    import scanpy as sc
    import scipy.io
    import scipy.sparse

    if not args.rscript.exists():
        raise FileNotFoundError(f"Rscript not found (run scripts/ccc/setup_cellchat_env.sh): {args.rscript}")
    ds = args.dataset
    out = args.output_root / ds / "cellchat_r"
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    ad = sc.read_h5ad(args.output_root / ds / "scrna" / "annotated.h5ad")
    scipy.io.mmwrite(work / "matrix.mtx", scipy.sparse.csr_matrix(ad.X).T.tocoo())
    (work / "genes.tsv").write_text("\n".join(ad.var_names) + "\n")
    pd.DataFrame({"cell": ad.obs_names, "cell_type": ad.obs["cell_type"].astype(str).values}).to_csv(
        work / "meta.csv", index=False)
    print(f"{ds}: wrote {ad.n_obs} cells x {ad.n_vars} genes", flush=True)

    subprocess.run([str(args.rscript), str(R_SCRIPT), str(work), str(out), str(MIN_CELLS), str(SEED)], check=True)
    lr = pd.read_csv(out / "lr.csv")
    ref = pd.read_csv(args.output_root / ds / "scrna" / "reference_pairs.csv")
    if len(ref) != N_PAIRS[ds]:
        raise ValueError(f"Expected {N_PAIRS[ds]} reference pairs, got {len(ref)}")
    ps = cellchat_r_scores(lr, ref, CL[ds])
    ps.to_csv(out / "pair_scores.csv", index=False)
    print(f"{ds}: {len(lr)} interactions, {int((lr['pval'] <= PVAL_THRESHOLD).sum())} significant, "
          f"pairs with a significant interaction {int((ps['n_sig'] > 0).sum())}/{len(ps)}")


if __name__ == "__main__":
    main()
