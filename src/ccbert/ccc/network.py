"""Literature network from the LoRA predictions and its agreement with the LIANA reference network.

A sentence is positive when at least ``MIN_VOTES`` of the ``N_SEEDS`` LoRA models answer 1. An undirected cell-type
pair is in the literature network when it has at least ``t`` positive sentences (t = 1 and 2 are reported). The
pairs of the LIANA reference are ranked by their number of significant interactions (ties: smaller
``min_magnitude_rank`` first), and "recall@k" is the fraction of the top-k LIANA pairs that are in the literature
network (equivalently, the precision@k of LIANA consensus against the literature).

@Author: Mei Yoshikawa
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
from scipy.stats import spearmanr

from ccbert.ccc import LORA_SEEDS as SEEDS
from ccbert.ccc.literature import KEYS

N_SEEDS = len(SEEDS)
MIN_VOTES = 5
MIN_POSITIVE_SENTENCES = [1, 2]
K_REPORT = {"ccl4": [10, 20, 28, 33, 66], "liver": [10, 20, 30, 45, 91], "brain": [10, 20, 30, 55],
            "brain_lps": [5, 10, 15], "brain_mcao": [10, 20, 30, 36]}
# Paper colours: LoRA green, comparisons grey
COLOR_LORA, COLOR_COOC = "#3A8F5C", "#8C8C8C"
DPI = 600
SHORT_NAME = {"endothelial cell of hepatic sinusoid": "LSEC", "hepatic stellate cell": "HSC",
              "natural killer cell": "NK cell", "plasmacytoid dendritic cell": "pDC",
              "conventional dendritic cell": "cDC", "group 1 innate lymphoid cell": "ILC1",
              "oligodendrocyte precursor cell": "OPC", "neuronal stem cell": "NSC",
              "Bergmann glial cell": "Bergmann glia", "microglial cell": "microglia"}


def load_votes(pairs: pd.DataFrame, pred_dir: Path) -> pd.Series:
    """Number of LoRA models (``pred_dir/seed{seed}/results.csv``) that answer 1 for each cell pair."""
    votes = pd.Series(0, index=pairs.index)
    for seed in SEEDS:
        path = pred_dir / f"seed{seed}" / "results.csv"
        r = pd.read_csv(path, encoding="utf-8-sig", dtype={"output": str})
        if r.duplicated(KEYS).any():
            raise ValueError(f"Duplicated cell pairs in {path}")
        m = pairs[KEYS].merge(r[KEYS + ["output"]], on=KEYS, how="left", validate="one_to_one")
        if m["output"].isna().any():
            raise ValueError(f"{int(m['output'].isna().sum())} cell pairs have no prediction in {path}")
        out = m["output"].str.strip()
        if not out.isin(["0", "1"]).all():
            raise ValueError(f"Outputs other than 0/1 in {path}: {sorted(out[~out.isin(['0', '1'])].unique())[:5]}")
        votes += out.astype(int).to_numpy()
    return votes


def ranked_reference(ref: pd.DataFrame) -> pd.DataFrame:
    ref = ref.sort_values(["n_sig", "min_magnitude_rank"], ascending=[False, True]).reset_index(drop=True)
    ref["rank"] = ref.index + 1
    return ref


def literature_pairs(pairs: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """Per LIANA pair (in LIANA rank order): co-occurring sentences, positive sentences and the network flags."""
    p = pairs.assign(a=pairs[["type_A", "type_B"]].min(axis=1), b=pairs[["type_A", "type_B"]].max(axis=1))
    lit = p.groupby(["a", "b"]).agg(n_cooccur=("positive", "size"), n_positive=("positive", "sum")).reset_index()
    if len(lit.merge(ref[["a", "b"]], on=["a", "b"])) != len(lit):
        raise ValueError("The literature has cell-type pairs that are not in the reference")
    lp = ref[["a", "b", "n_sig", "rank"]].merge(lit, on=["a", "b"], how="left").fillna(
        {"n_cooccur": 0, "n_positive": 0})
    lp["cooccur"] = lp["n_cooccur"] > 0
    for t in MIN_POSITIVE_SENTENCES:
        lp[f"lora_min{t}"] = lp["n_positive"] >= t
    return lp


def recall_curve(lp: pd.DataFrame, t: int, out_dir: Path) -> pd.DataFrame:
    lora = lp[f"lora_min{t}"]
    rk = pd.DataFrame({"k": range(1, len(lp) + 1)})
    rk["recall_lora"] = lora.cumsum().to_numpy() / rk["k"]
    rk["recall_cooccur"] = lp["cooccur"].cumsum().to_numpy() / rk["k"]
    rk["random_lora"] = lora.mean()
    rk["random_cooccur"] = lp["cooccur"].mean()
    rk.to_csv(out_dir / f"recall_at_k_min{t}.csv", index=False)
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.plot(rk["k"], rk["recall_cooccur"], color=COLOR_COOC, lw=2, label="Co-occurrence")
    ax.plot(rk["k"], rk["recall_lora"], color=COLOR_LORA, lw=2, label="LoRA (gemma-4-31B)")
    ax.axhline(lora.mean(), color=COLOR_LORA, lw=1, ls="--", alpha=0.6)
    ax.axhline(lp["cooccur"].mean(), color=COLOR_COOC, lw=1, ls="--", alpha=0.6)
    ax.set_xlabel("Top-k cell-type pairs ranked by LIANA")
    ax.set_ylabel("Recall")
    ax.set_ylim(0, 1.02)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ["png", "svg"]:
        fig.savefig(out_dir / f"recall_curve_min{t}.{ext}", dpi=DPI)
    plt.close(fig)
    return rk


def plot_network(lp: pd.DataFrame, t: int, top_k: int, out_dir: Path):
    """Left: literature network (edge width = positive sentences); right: top-k LIANA pairs (width = significant LRs).

    Node positions: Kamada-Kawai layout (unweighted) of the union of both edge sets, shared by both panels. Edges in
    both networks are drawn dark, the others light.
    """
    lit = lp[lp[f"lora_min{t}"]]
    ref = lp.nsmallest(top_k, "rank")
    cells = sorted(set(lp["a"]) | set(lp["b"]))
    union = nx.Graph()
    union.add_nodes_from(cells)
    union.add_edges_from(zip(lit["a"], lit["b"]))
    union.add_edges_from(zip(ref["a"], ref["b"]))
    pos = nx.kamada_kawai_layout(union, weight=None)
    both = {frozenset(e) for e in zip(lit["a"], lit["b"])} & {frozenset(e) for e in zip(ref["a"], ref["b"])}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    panels = [(axes[0], lit, "n_positive", COLOR_LORA, 0.15, f"Literature (LoRA, >= {t} sentences)"),
              (axes[1], ref, "n_sig", COLOR_COOC, 0.06, f"LIANA top {top_k}")]
    for ax, df, wcol, color, wscale, title in panels:
        g = nx.Graph()
        g.add_nodes_from(cells)
        for r in df.itertuples():
            g.add_edge(r.a, r.b, w=getattr(r, wcol))
        edges = list(g.edges())
        nx.draw_networkx_edges(g, pos, ax=ax, edgelist=edges, edge_color=color,
                               alpha=[0.9 if frozenset(e) in both else 0.35 for e in edges],
                               width=[0.8 + wscale * g[u][v]["w"] for u, v in edges])
        nx.draw_networkx_nodes(g, pos, ax=ax, node_color="#8FA3B8", edgecolors="white", linewidths=1.0, node_size=500)
        for n, (x, y) in pos.items():
            ax.text(x, y, SHORT_NAME.get(n, n), fontsize=7, ha="center", va="center", color="#222222",
                    bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.75))
        ax.text(0.5, -0.02, f"{title}: {len(df)} pairs", transform=ax.transAxes, ha="center", va="top", fontsize=9)
        ax.margins(0.12)
        ax.axis("off")
    fig.tight_layout()
    for ext in ["png", "svg"]:
        fig.savefig(out_dir / f"network_min{t}.{ext}", dpi=DPI)
    plt.close(fig)


def summary(dataset: str, pairs: pd.DataFrame, lp: pd.DataFrame, curves: dict) -> list[str]:
    lines = [f"{dataset}: literature network vs. LIANA reference",
             f"cell pairs {len(pairs)}, positive sentences {int(pairs['positive'].sum())}",
             f"reference pairs {len(lp)}, co-occurring in the literature {int(lp['cooccur'].sum())}"]
    for t, rk in curves.items():
        lora = lp[f"lora_min{t}"]
        lines += ["", f"[>= {t} positive sentences] pairs in the literature network: {int(lora.sum())}",
                  "k  recall_LoRA  recall_cooccur  (random: LoRA %.3f, cooccur %.3f)" % (lora.mean(), lp["cooccur"].mean())]
        for k in K_REPORT[dataset]:
            r = rk.loc[rk["k"] == k].iloc[0]
            lines.append(f"{k:<3}{r['recall_lora']:.3f}        {r['recall_cooccur']:.3f}")
    rho_l, p_l = spearmanr(lp["n_sig"], lp["n_positive"])
    rho_c, p_c = spearmanr(lp["n_sig"], lp["n_cooccur"])
    lines += ["", f"Spearman(n_sig, positive sentences)     = {rho_l:.3f} (p = {p_l:.3g})",
              f"Spearman(n_sig, co-occurring sentences) = {rho_c:.3f} (p = {p_c:.3g})"]
    return lines
