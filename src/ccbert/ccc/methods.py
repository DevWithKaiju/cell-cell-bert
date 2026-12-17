"""CCC inference methods in LIANA+ and the original CellChat (R), scored per undirected cell-type pair.

Each method uses its own ligand-receptor resource; human resources are mapped to mouse genes with HCOP orthologs
(at least 3 sources, one-to-one). Methods without a resource of their own use ``mouseconsensus``. CellChat uses the
mouse database of the original package (``CellChatDB.mouse`` at a pinned commit; complexes are written as their
subunits joined by "_", and Non-protein Signaling is excluded as in CellChat v2).

Significant interactions:
    CellPhoneDB, CellChat, geometric mean (p-value from permutations)   p <= 0.05
    NATMI, Connectome, SingleCellSignalR, log2FC                        top 5 % by the method's specificity (else
                                                                        magnitude) score
    LIANA consensus (rank_aggregate, the reference network)             magnitude_rank <= 0.05
    CellChat (R)                                                        pval <= 0.05 of ``subsetCommunication(thresh = 1)``
Pair score = number of significant interactions summed over both directions (pairs of the same type are dropped).

@Author: Mei Yoshikawa
"""

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from ccbert.ccc import rda
from ccbert.ccc.scrna import EXPR_PROP, MIN_CELLS, N_PERMS, SEED

METHODS = {"cellphonedb": "cellphonedb", "cellchat": "cellchatdb_mouse", "natmi": "connectomedb2020",
           "connectome": "ramilowski2015", "singlecellsignalr": "lrdb", "logfc": "mouseconsensus",
           "geometric_mean": "mouseconsensus"}
PERMUTE = {"cellphonedb", "cellchat", "geometric_mean"}   # methods with permutation p-values
PVAL_THRESHOLD = 0.05
TOP_FRAC = 0.05
HCOP_URL = "https://storage.googleapis.com/public-download-files/hcop/human_mouse_hcop_fifteen_column.txt.gz"
HCOP_MIN_EVIDENCE = 3
# 592ba49 (2025-04-16) is the last commit that changed CellChatDB.mouse.rda; the file is identical (same git blob)
# at the commit of the R CellChat in scripts/ccc/setup_cellchat_env.sh (75253cd), so both use the same database
CELLCHATDB_MOUSE_URL = ("https://raw.githubusercontent.com/jinworks/CellChat/592ba49cf4b72130e27eb47a217faf5f84a54f07/"
                        "data/CellChatDB.mouse.rda")
CELLCHATDB_ANNOTATIONS = ["Secreted Signaling", "ECM-Receptor", "Cell-Cell Contact"]


def hcop_orthologs():
    import liana as li
    hcop = li.rs.get_hcop_orthologs(url=HCOP_URL, columns=["human_symbol", "mouse_symbol"],
                                    min_evidence=HCOP_MIN_EVIDENCE)
    return hcop.rename(columns={"human_symbol": "source", "mouse_symbol": "target"})


def cellchatdb_mouse(cache: Path):
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(CELLCHATDB_MOUSE_URL, cache)
    db = rda.read_rda(cache)["CellChatDB.mouse"]
    cx = db["complex"]
    sub = {name: [cx[f"subunit_{k}"][j] for k in range(1, 6) if cx[f"subunit_{k}"][j]]
           for j, name in enumerate(cx["_rownames"])}
    it = pd.DataFrame({k: db["interaction"][k] for k in ["ligand", "receptor", "annotation"]})
    if it["annotation"].isna().any():
        raise ValueError("CellChatDB.mouse: missing annotation")
    it = it[it["annotation"].isin(CELLCHATDB_ANNOTATIONS)]

    def to_lr(x):
        return "_".join(sub.get(x, [x]))

    res = pd.DataFrame({"ligand": it["ligand"].map(to_lr), "receptor": it["receptor"].map(to_lr)}).drop_duplicates()
    if (res == "").any().any() or res.isna().any().any():
        raise ValueError("CellChatDB.mouse: empty gene names")
    return res, len(db["interaction"]["ligand"]), len(res)


def get_resource(name: str, hcop, cellchatdb_cache: Path):
    import liana as li
    if name == "cellchatdb_mouse":
        return cellchatdb_mouse(cellchatdb_cache)
    if name not in li.rs.show_resources():
        raise ValueError(f"Resource not in LIANA: {name}")
    res = li.rs.select_resource(name)
    n_before = len(res)
    if name != "mouseconsensus":
        res = li.rs.translate_resource(res, map_df=hcop, columns=["ligand", "receptor"], replace=True, one_to_many=1)
    return res, n_before, len(res)


def summarize(res: pd.DataFrame, method: str, cl: dict) -> pd.DataFrame:
    """Undirected pair scores from a ``sig`` column of LR x source x target rows."""
    cp = res.groupby(["source", "target"], observed=True).agg(n_lr=("sig", "size"), n_sig=("sig", "sum")).reset_index()
    cp = cp[cp["source"] != cp["target"]]
    cp["a"] = cp[["source", "target"]].min(axis=1)
    cp["b"] = cp[["source", "target"]].max(axis=1)
    out = cp.groupby(["a", "b"]).agg(n_sig=("n_sig", "sum"), n_lr=("n_lr", "sum")).reset_index()
    out.insert(0, "method", method)
    out["cl_a"] = out["a"].map(cl)
    out["cl_b"] = out["b"].map(cl)
    return out


def pair_scores(res: pd.DataFrame, method: str, cl: dict):
    import liana as li
    m = getattr(li.mt, method)
    score, asc = (m.specificity, m.specificity_ascending) if m.specificity else (m.magnitude, m.magnitude_ascending)
    if score.endswith("pvals"):
        sig = res[score] <= PVAL_THRESHOLD
        rule = f"{score} <= {PVAL_THRESHOLD}"
    else:
        # the top fraction is taken among source != target rows (autocrine rows are dropped from the pair scores)
        other = res["source"] != res["target"]
        k = int(np.ceil(other.sum() * TOP_FRAC))
        order = res.loc[other, score].rank(ascending=asc, method="first")
        sig = (order <= k).reindex(res.index, fill_value=False)
        rule = f"{score} top {TOP_FRAC:.0%} of non-autocrine ({k}/{int(other.sum())})"
    return summarize(res.assign(sig=sig), method, cl), rule


def run_method(ad, method: str, resource) -> pd.DataFrame:
    import liana as li
    kw = dict(groupby="cell_type", resource=resource, expr_prop=EXPR_PROP, min_cells=MIN_CELLS, use_raw=False,
              verbose=True, inplace=True)
    if method in PERMUTE:
        kw |= dict(n_perms=N_PERMS, seed=SEED)
    getattr(li.mt, method)(ad, **kw)
    return ad.uns["liana_res"].copy()


def cellchat_r_scores(lr: pd.DataFrame, ref: pd.DataFrame, cl: dict) -> pd.DataFrame:
    """Pair scores of the original CellChat. Pairs without any inferred interaction get 0 (CellChat drops lowly
    expressed interactions before testing)."""
    for c in ["source", "target", "ligand", "receptor", "prob", "pval"]:
        if c not in lr.columns:
            raise ValueError(f"Column {c} missing from the CellChat output: {list(lr.columns)}")
    ps = summarize(lr.assign(sig=lr["pval"] <= PVAL_THRESHOLD), "cellchat_original", cl)
    extra = ps.merge(ref[["a", "b"]], on=["a", "b"], how="left", indicator=True)
    if (extra["_merge"] != "both").any():
        raise ValueError("CellChat scored cell-type pairs that are not in the reference")
    out = ref[["a", "b"]].merge(ps, on=["a", "b"], how="left")
    out["method"] = "cellchat_original"
    out[["n_sig", "n_lr"]] = out[["n_sig", "n_lr"]].fillna(0).astype(int)
    out["cl_a"] = out["a"].map(cl)
    out["cl_b"] = out["b"].map(cl)
    return out[["method", "a", "b", "n_sig", "n_lr", "cl_a", "cl_b"]]
