"""Scoring of CCC inference methods against the literature network.

Positive pairs: cell-type pairs with at least ``t`` positive sentences (t = 1, 2). For every method, the pair score
(number of significant interactions) is evaluated with
    precision_at_{k}  fraction of positive pairs among the top-k pairs (k = 10, 20); pairs tied with the k-th are
                      counted by the positive fraction of the tie group (expected value)
    early_precision   precision at k = number of positive pairs (first k in a stable sort)
    auprc             average precision; tied scores form one threshold
    auroc / p_auroc   AUROC (ties 0.5) and its one-sided permutation p-value
    spearman          rank correlation between the score and the number of positive sentences
and their ratios to random (= positive fraction): ``auprc_ratio``, ``epr`` (early precision ratio, as in BEELINE)
and ``precision_at_{k}_ratio``. Baselines: ``cell_count`` (product of the cell numbers of the two types) and
``cooccurrence`` (sentences in which the two types co-occur; an upper reference, since the positives are drawn from
these sentences).

@Author: Mei Yoshikawa
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

METHOD_ORDER = ["cellphonedb", "cellchat", "cellchat_original", "natmi", "connectome", "singlecellsignalr", "logfc",
                "geometric_mean", "rank_aggregate", "cell_count", "cooccurrence"]
BASELINES = {"cell_count", "cooccurrence"}
LABEL = {"cellphonedb": "CellPhoneDB", "cellchat": "CellChat (LIANA+)", "cellchat_original": "CellChat (R)",
         "natmi": "NATMI", "connectome": "Connectome", "singlecellsignalr": "SingleCellSignalR", "logfc": "log2FC",
         "geometric_mean": "Geometric mean", "rank_aggregate": "LIANA consensus",
         "cell_count": "Cell count (baseline)", "cooccurrence": "Co-occurrence (baseline)"}
TITLE = {"ccl4": "CCl4", "liver": "Normal liver", "brain": "Normal brain", "brain_lps": "Brain after LPS",
         "brain_mcao": "Brain after MCAO"}
PRECISION_K = [10, 20]
N_PERM = 10000
SEED = 22
COLOR_METHOD, COLOR_BASE, COLOR_BAND = "#3A6EA5", "#8C8C8C", "#E5E5E5"
COLOR_LIT, COLOR_CCC, COLOR_BOTH = "#E41A1C", "#377EB8", "#984EA3"   # red + blue = purple (edges in both networks)
DPI = 600
SHORT_NAME = {"endothelial cell of hepatic sinusoid": "LSEC", "hepatic stellate cell": "HSC",
              "natural killer cell": "NK", "plasmacytoid dendritic cell": "pDC",
              "conventional dendritic cell": "cDC", "group 1 innate lymphoid cell": "ILC1",
              "oligodendrocyte precursor cell": "OPC", "Bergmann glial cell": "Bergmann"}


def auroc(score, y):
    r = rankdata(score)
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auprc(score, y):
    """Average precision; pairs with the same score are one threshold."""
    df = pd.DataFrame({"s": score, "y": y}).groupby("s", sort=True)["y"].agg(["sum", "size"])[::-1]
    precision = df["sum"].cumsum() / df["size"].cumsum()
    recall_gain = df["sum"] / y.sum()
    return float((precision * recall_gain).sum())


def early_precision(score, y):
    """precision@k with k = number of positives; ties at the boundary are split as in precision_at_k."""
    return precision_at_k(score, y, int(y.sum()))


def precision_at_k(score, y, k):
    """Fraction of positives among the top k; the pairs tied with the k-th fill the remaining slots by their
    positive fraction."""
    s_k = np.sort(score)[::-1][k - 1]
    above = score > s_k
    tie = score == s_k
    return float((y[above].sum() + (k - above.sum()) * y[tie].mean()) / k)


def with_baselines(scores: pd.DataFrame, lit: pd.DataFrame, n_cells: pd.Series) -> pd.DataFrame:
    """Method scores plus the cell-count and co-occurrence baselines (columns method, a, b, n_sig)."""
    base = lit[["a", "b"]].copy()
    base["n_sig"] = base["a"].map(n_cells) * base["b"].map(n_cells)
    if base["n_sig"].isna().any():
        raise ValueError("Cell types without a cell number")
    if lit["n_cooccur"].isna().any():
        raise ValueError("Missing co-occurrence counts")
    cooc = lit[["a", "b"]].assign(n_sig=lit["n_cooccur"], method="cooccurrence")
    return pd.concat([scores[["method", "a", "b", "n_sig"]], base.assign(method="cell_count"), cooc],
                     ignore_index=True)


def score_all(data: dict, min_positive_sentences) -> tuple[pd.DataFrame, dict]:
    """``data``: dataset -> (scores with baselines, literature pairs). Datasets, thresholds and methods are visited
    in a fixed order so that the permutations are reproducible."""
    rng = np.random.default_rng(SEED)
    rows, bands = [], {}
    for ds, (sc, lit) in data.items():
        methods = [m for m in METHOD_ORDER if m in set(sc["method"])]   # CellChat (R) is not run for every dataset
        for t in min_positive_sentences:
            for method in methods:
                m = lit.merge(sc[sc["method"] == method], on=["a", "b"], how="left", validate="one_to_one")
                if m["n_sig"].isna().any():
                    raise ValueError(f"{ds}/{method}: cell-type pairs without a score")
                s = m["n_sig"].to_numpy(dtype=float)
                y = (m["n_positive"] >= t).to_numpy()
                obs = auroc(s, y)
                perm = np.array([auroc(s, rng.permutation(y)) for _ in range(N_PERM)])
                r = dict(dataset=ds, min_pos=t, method=method, n_pairs=len(y), n_positive_pairs=int(y.sum()),
                         auroc=obs, p_auroc=(np.sum(perm >= obs) + 1) / (len(perm) + 1),
                         auprc=auprc(s, y), auprc_random=y.mean(),
                         spearman=spearmanr(s, m["n_positive"]).statistic, early_precision=early_precision(s, y),
                         # precision@k is undefined (NaN) when there are fewer than k pairs
                         **{f"precision_at_{k}": precision_at_k(s, y, k) if k <= len(y) else np.nan
                            for k in PRECISION_K})
                r["auprc_ratio"] = r["auprc"] / r["auprc_random"]
                r["epr"] = r["early_precision"] / r["auprc_random"]
                for k in PRECISION_K:
                    r[f"precision_at_{k}_ratio"] = r[f"precision_at_{k}"] / r["auprc_random"]
                rows.append(r)
                bands[(ds, t)] = np.percentile(perm, [2.5, 97.5])
    return pd.DataFrame(rows), bands


def _panel_title(r, ds, t):
    return (f"{TITLE[ds]}, >= {t} sentence{'s' if t > 1 else ''}\n"
            f"({int(r['n_positive_pairs'].iloc[0])}/{int(r['n_pairs'].iloc[0])} positive pairs)")


def _dot_figure(res, keys, column, xlabel, path, xlim=None, line=None, bands=None):
    fig, axes = plt.subplots(1, len(keys), figsize=(3.4 * len(keys), 3.8 if column.startswith("precision") else 3.6),
                             sharey=True)
    for ax, (ds, t) in zip(axes, keys):
        r = res[(res.dataset == ds) & (res.min_pos == t)].set_index("method").loc[METHOD_ORDER]
        ypos = np.arange(len(r))[::-1]
        if bands is not None:
            lo, hi = bands[(ds, t)]
            ax.axvspan(lo, hi, color=COLOR_BAND, zorder=0)
        ax.axvline(r["auprc_random"].iloc[0] if line is None else line, color=COLOR_BASE, lw=0.8, ls="--", zorder=1)
        colors = [COLOR_BASE if m in BASELINES else COLOR_METHOD for m in r.index]
        ax.scatter(r[column], ypos, color=colors, s=36, zorder=3)
        ax.set_yticks(ypos, [LABEL[m] for m in r.index], fontsize=8)
        if xlim:
            ax.set_xlim(*xlim)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_title(_panel_title(r, ds, t), fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(f"{path}.{ext}", dpi=DPI)
    plt.close(fig)


def figures(res: pd.DataFrame, bands: dict, keys, out_dir):
    """Precision@k (dashed: random), AUROC (grey band: 95 % range of the permutations) and AUPRC / random."""
    for k in PRECISION_K:
        _dot_figure(res, keys, f"precision_at_{k}", f"Precision@{k}", out_dir / f"precision_at_{k}", xlim=(0, 1.0))
    _dot_figure(res, keys, "auroc", "AUROC", out_dir / "auroc", xlim=(0.2, 1.0), line=0.5, bands=bands)
    _dot_figure(res, keys, "auprc_ratio", "AUPRC / random", out_dir / "auprc_ratio", line=1.0)


def _overlap_layout(cells, lit_edges):
    """Kamada-Kawai layout of the literature network: the distance of two cell types is their shortest path length
    (hops) in the literature network. Cell types without a literature edge are left out of the layout (they would
    squeeze it) and are put on a ring around it. The layout is shared by all panels of a figure."""
    g = nx.Graph()
    g.add_edges_from(lit_edges)
    isolated = [c for c in cells if c not in g]
    if len(g) < 2:
        raise ValueError("Fewer than two cell types are connected in the literature network")
    sp = dict(nx.shortest_path_length(g))
    nodes = sorted(g.nodes)
    far = max(d for u in sp for d in sp[u].values()) + 1   # between components of the literature network
    dist = {u: {v: (0 if u == v else sp[u].get(v, far)) for v in nodes} for u in nodes}
    pos = nx.kamada_kawai_layout(g, dist=dist, scale=1.0)
    if isolated:
        r = 1.35 * max(np.hypot(*p) for p in pos.values())
        for i, c in enumerate(isolated):
            ang = 2 * np.pi * (i + 0.5) / len(isolated)
            pos[c] = np.array([r * np.cos(ang), r * np.sin(ang)])
    return pos


def _draw_overlap_panel(ax, pos, cells, lit_set, ccc_set, title):
    both = lit_set & ccc_set
    for edges, color in [(lit_set - ccc_set, COLOR_LIT), (ccc_set - lit_set, COLOR_CCC), (both, COLOR_BOTH)]:
        for e in edges:
            u, v = tuple(e)
            ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color=color, lw=1.6, alpha=0.85,
                    solid_capstyle="round", zorder=1)
    xy = np.array([pos[c] for c in cells])
    ax.scatter(xy[:, 0], xy[:, 1], s=110, color="#5F6B78", edgecolors="white", linewidths=0.8, zorder=3)
    center = xy.mean(axis=0)
    for c in cells:   # labels sit outside the node, away from the centre, with a white outline
        v = np.array(pos[c]) - center
        v = v / (np.hypot(*v) or 1.0) * 0.10
        ax.text(pos[c][0] + v[0], pos[c][1] + v[1], SHORT_NAME.get(c, c.replace(" cell", "")), fontsize=6.3,
                ha="center", va="center", color="#222222", zorder=4,
                path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
    ax.set_title(title, fontsize=8.5)
    ax.set_aspect("equal")
    ax.margins(0.12)
    ax.axis("off")


def network_figure(ds: str, sc: pd.DataFrame, lit: pd.DataFrame, t: int, path):
    """The literature network (pairs with >= t positive sentences, k edges) and the top-k pairs of every method (pairs
    tied at the k-th score are all drawn) on the same layout. Red: only in the literature; blue: only among the
    method's top pairs; purple: in both. The panel title gives the number of shared edges and the early precision
    (ties split, as in the scores table)."""
    methods = [m for m in METHOD_ORDER if m in set(sc["method"])]
    cells = sorted(set(lit["a"]) | set(lit["b"]))
    pos_pairs = lit[lit["n_positive"] >= t]
    k = len(pos_pairs)
    if k == 0:
        raise ValueError(f"{ds}: no literature edge with >= {t} positive sentences")
    lit_set = {frozenset(e) for e in zip(pos_pairs["a"], pos_pairs["b"])}
    pos = _overlap_layout(cells, list(zip(pos_pairs["a"], pos_pairs["b"])))
    fig, axes = plt.subplots(3, 4, figsize=(13.6, 11))
    for ax in axes.flat[len(methods) + 1:]:
        ax.axis("off")
    for ax, method in zip(axes.flat, methods):
        d = lit.merge(sc[sc["method"] == method], on=["a", "b"], how="left", validate="one_to_one")
        if d["n_sig"].isna().any():
            raise ValueError(f"{ds}/{method}: cell-type pairs without a score")
        s, y = d["n_sig"].to_numpy(dtype=float), (d["n_positive"] >= t).to_numpy()
        s_k = np.sort(s)[::-1][k - 1]
        top = d[s >= s_k]
        ccc_set = {frozenset(e) for e in zip(top["a"], top["b"])}
        _draw_overlap_panel(ax, pos, cells, lit_set, ccc_set, f"{LABEL[method]}\nshared {len(lit_set & ccc_set)} / "
                            f"{len(ccc_set)} (precision {early_precision(s, y):.2f})")
    leg = axes.flat[len(methods)]
    leg.axis("off")
    handles = [Line2D([0], [0], color=c, lw=2.5, label=lab) for c, lab in
               [(COLOR_LIT, "Literature only"), (COLOR_CCC, "CCC top pairs only"), (COLOR_BOTH, "Both")]]
    leg.legend(handles=handles, loc="center", frameon=False, fontsize=10, title_fontsize=9,
               title=f"{k} literature edges\n(>= {t} positive sentence{'s' if t > 1 else ''});\n"
                     f"CCC: top {k} pairs incl. ties\nrandom precision {k / len(lit):.2f}")
    fig.suptitle(TITLE[ds], fontsize=11)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(f"{path}.{ext}", dpi=DPI)
    plt.close(fig)
