"""
experiments/0050_error_analysis/experiment.py

論文の誤答解析(2026-11-19、ユーザー依頼)。PubMed test 300件で、4系統それぞれのベスト(run平均のAccuracy最大)を比べる。
  - encoder : 0037の12構成 x 学習データ2通り(10 seed)
  - LoRA    : 0041のgemma-4-31B LoRA、学習データ2通り(10 seed)
  - 公開LLM : 0028のdecoder(QA4RE、思考ありは生成seed 10、思考なしは1回)
  - API     : 0040のOpenAI API(10回)
予測の読み込みは0039の関数をそのまま使う(読めない答えは不正解、0039と同じ)。

出力(outputs/0050_error_analysis/):
  item_error_rates.csv     : 文ごとの誤答率(= runのうち間違えた割合)と文の特徴
  error_overlap.{png,svg}  : 誤答の重なり(UpSet形式)。誤答 = 半分以上のrunで間違えた文
  error_by_feature.{png,svg}: 文の特徴ごとの平均誤答率(関係の種類・文長・否定・推測・細胞間の距離)
  error_by_feature.csv
  error_examples.{csv,md}  : 誤答の実例(全系統が誤答 / encoderだけ誤答 / encoderだけ正答)
  report.txt

文の特徴の定義(どれも単純な規則で、見落としや誤検出はありうる):
  - 関係の種類: 元データのrelationship(no / change / unidirectional / bidirectional)
  - 文長: 細胞名のタグを外した元の文の語数を3等分
  - 否定・推測: 元の文に下のNEGATION_RE・SPECULATION_REの語があるか
  - 細胞間の距離: boundary形式で、先に出る細胞の終わりから後の細胞の始まりまでの語数
"""
import sys
print("Python version:", sys.version)

import os
import re
import itertools
import importlib.util
import contextlib
import warnings; warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================================
#  設定
# ============================================================================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "0050_error_analysis")
BOUNDARY_TEST = os.path.join(PROJECT_ROOT, "data", "pubmed_group_split", "split22_test300", "pubmed",
                             "test_boundary.csv")


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(PROJECT_ROOT, "experiments", rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


a0039 = _load("a0039", "0039_pubmed_encoder_decoder_analysis/experiment.py")
a0049 = _load("a0049", "0049_dataset_stats/experiment.py")

GROUPS = ["encoder", "lora", "open_llm", "api"]
GROUP_LABEL = {"encoder": "Encoder", "lora": "LLM LoRA", "open_llm": "Open LLM", "api": "OpenAI API"}
# 論文の統一配色(0039): encoder青、LoRA緑、公開LLM橙、API灰。ベストはどれも濃い方
GROUP_COLOR = {"encoder": "#0072B2", "lora": "#009E73", "open_llm": "#E69F00", "api": "#8c8c8c"}
# 誤答の重なりの棒は系統の色相と被らない色(Tol wine、2026-11-19)
COLOR_BAR = "#7B6AA8"   # 彩度を落とした紫(0039のTPRと同じ)
WRONG_THRESHOLD = 0.5   # 半分以上のrunで間違えた文を「誤答」とする(重なり・実例用)
N_EXAMPLES = 3
REL_LABEL = {"no": "No relation", "change": "Change", "unidirectional": "Unidirectional",
             "bidirectional": "Bidirectional"}
NEGATION_RE = re.compile(r"\b(not|no|without|neither|nor|never|cannot|unable|absence|lack(s|ed|ing)?|"
                         r"fail(s|ed)?)\b|n't", re.IGNORECASE)
SPECULATION_RE = re.compile(r"\b(may|might|could|possibl[ey]|potential(ly)?|likely|suggest\w*|hypothes\w*|"
                            r"whether|presumabl[ey]|putative)\b", re.IGNORECASE)

plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["font.family"] = "DejaVu Sans"


# ============================================================================
#  データ
# ============================================================================
def load_systems(test_df):
    """0039と同じ読み込み。{system名: (runs x 300)の予測}。"""
    labels = a0039.a0038.load_labels()
    systems = {f"enc:{td}:{m}": p for (td, m), p in a0039.load_encoder_preds(labels, "pubmed").items()}
    dec, _ = a0039.load_decoder_preds(test_df)
    systems.update({f"dec:{m}": p for m, p in dec.items()})
    lora, _ = a0039.load_lora_preds(test_df, "pubmed")
    systems.update(lora)
    api, _ = a0039.load_api_preds(test_df, "pubmed")
    systems.update({f"api:{c}": p for c, p in api.items()})
    return systems


def group_of(name):
    kind = name.split(":", 1)[0]
    return {"enc": "encoder", "dec": "open_llm", "api": "api"}.get(kind, "lora" if kind.startswith("lora") else None)


def pick_best(systems, y):
    """系統ごとにrun平均のAccuracyが最大のsystem。"""
    best = {}
    for g in GROUPS:
        cands = {n: float((p == y).mean()) for n, p in systems.items() if group_of(n) == g}
        if not cands:
            raise ValueError(f"No systems for group {g}")
        best[g] = max(cands, key=cands.get)
    return best


def entity_distance(sentence):
    """boundary形式の文で、先に出る細胞の終わりから後の細胞の始まりまでの語数。
    同じ細胞が複数回タグ付けされている文があるので、E0とE1の全ての組で最小の値をとる。"""
    spans = {e: [(m.start(), m.end()) for m in re.finditer(rf"<{e}>.*?</{e}>", sentence)] for e in ("E0", "E1")}
    if not spans["E0"] or not spans["E1"]:
        raise ValueError(f"Missing entity tags: {sentence}")
    dists = []
    for a, b in itertools.product(spans["E0"], spans["E1"]):
        first, second = sorted([a, b])
        if first[1] > second[0]:
            raise ValueError(f"Overlapping entity spans: {sentence}")
        dists.append(len(re.sub(r"</?E[01]>", " ", sentence[first[1]:second[0]]).split()))
    return min(dists)


def load_items(test_df):
    """テスト300件(0039と同じ並び)に、関係の種類・元の文・文の特徴を付ける。"""
    meta = a0049.load_pubmed()
    meta = meta[meta["split"] == "test"].set_index("id")
    b = pd.read_csv(BOUNDARY_TEST, dtype={"id": str}).set_index("id")
    if set(meta.index) != set(test_df["id"]) or set(b.index) != set(test_df["id"]):
        raise ValueError("Test ids differ between the label file, 0049 metadata and the boundary file")
    items = test_df[["id", "label"]].copy().reset_index(drop=True)
    items["sentence"] = meta.loc[items["id"], "sentence_orig"].to_numpy()
    items["cell_a"] = meta.loc[items["id"], "Selected_Term_A"].to_numpy()
    items["cell_b"] = meta.loc[items["id"], "Selected_Term_B"].to_numpy()
    items["relationship"] = meta.loc[items["id"], "relationship"].to_numpy()
    items["n_words"] = items["sentence"].str.split().str.len()
    items["negation"] = items["sentence"].str.contains(NEGATION_RE)
    items["speculation"] = items["sentence"].str.contains(SPECULATION_RE)
    items["entity_distance"] = b.loc[items["id"], "sentence"].map(entity_distance).to_numpy()
    if not (items["label"].to_numpy() == meta.loc[items["id"], "label"].to_numpy()).all():
        raise ValueError("Labels differ between the label file and 0049 metadata")
    return items


# ============================================================================
#  図・表
# ============================================================================
def feature_bins(items):
    """(パネル名, [(水準名, そのbool配列)])。文長・距離は3等分。"""
    panels = [("Relation type", [(REL_LABEL[r], (items["relationship"] == r).to_numpy())
                                 for r in a0049.REL_ORDER])]
    for col, title in (("n_words", "Sentence length (words)"), ("entity_distance", "Words between the two cells")):
        q = pd.qcut(items[col], 3, duplicates="raise")
        panels.append((title, [(f"{int(np.ceil(iv.left))}–{int(iv.right)}", (q == iv).to_numpy())
                               for iv in q.cat.categories]))
    panels.append(("Negation cue", [("Absent", ~items["negation"].to_numpy()), ("Present", items["negation"].to_numpy())]))
    panels.append(("Speculation cue", [("Absent", ~items["speculation"].to_numpy()),
                                       ("Present", items["speculation"].to_numpy())]))
    return panels


def plot_by_feature(items, best, run_err):
    """棒 = runごとの誤答率(その水準の文での割合)の平均、誤差棒 = runの間のSD、点 = 各run(2026-11-19、ユーザー依頼)。
    run_errは{系統: (runs x 300)の誤答(bool)}。"""
    panels = feature_bins(items)
    rows = []
    rng = np.random.default_rng(0)   # 点の横ずらし用(見た目だけ)
    fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 3.6), sharey=True,
                             gridspec_kw={"width_ratios": [len(p[1]) for p in panels]})
    width = 0.8 / len(GROUPS)
    for ax, (title, levels) in zip(axes, panels):
        for j, g in enumerate(GROUPS):
            xs = np.arange(len(levels)) + (j - (len(GROUPS) - 1) / 2) * width
            for x, (lv, mask) in zip(xs, levels):
                per_run = run_err[g][:, mask].mean(axis=1)
                mean, sd = per_run.mean(), per_run.std(ddof=1)
                ax.bar(x, mean, width=width, color=GROUP_COLOR[g], edgecolor="white", linewidth=0.8, zorder=2,
                       label=GROUP_LABEL[g] if x == xs[0] else None)
                ax.errorbar(x, mean, yerr=sd, fmt="none", ecolor="#333333", capsize=1.5, lw=0.7, zorder=3)
                ax.scatter(x + rng.uniform(-width * 0.25, width * 0.25, len(per_run)), per_run, s=3,
                           color="#333333", alpha=0.5, linewidths=0, zorder=4)
                rows.append(dict(feature=title, level=lv, n=int(mask.sum()), group=g, system=best[g],
                                 n_runs=len(per_run), mean_error_rate=mean, sd_runs=sd))
        ax.set_xticks(range(len(levels)), [f"{lv}\n(n={int(m.sum())})" for lv, m in levels], fontsize=7,
                      rotation=30 if title == "Relation type" else 0, ha="right" if title == "Relation type" else "center")
        ax.set_xlabel(title, fontsize=8)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Error rate")
    axes[0].set_ylim(bottom=0)   # 誤答率は0未満にならない(SDの誤差棒は0で切る)
    handles, labels_ = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color="#333333", alpha=0.5, marker="o", ms=3, lw=0))
    labels_.append("each run")
    fig.legend(handles, labels_, loc="upper center", ncol=len(handles), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "error_by_feature")
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "error_by_feature.csv"), index=False)
    plot_feature_sd(pd.DataFrame(rows), panels)
    print(f"[Info] Saved {os.path.join(OUT_DIR, 'error_by_feature.csv')}")


def plot_feature_sd(df, panels):
    """error_by_featureのrunの間のSD(誤答率のばらつき)だけを棒にした図(2026-11-19、ユーザー依頼)。"""
    fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 3.4), sharey=True,
                             gridspec_kw={"width_ratios": [len(p[1]) for p in panels]})
    width = 0.8 / len(GROUPS)
    for ax, (title, levels) in zip(axes, panels):
        d = df[df.feature == title].set_index(["group", "level"])
        for j, g in enumerate(GROUPS):
            xs = np.arange(len(levels)) + (j - (len(GROUPS) - 1) / 2) * width
            ax.bar(xs, [d.loc[(g, lv), "sd_runs"] for lv, _ in levels], width=width, color=GROUP_COLOR[g],
                   edgecolor="white", linewidth=0.8, zorder=2, label=GROUP_LABEL[g])
        ax.set_xticks(range(len(levels)), [f"{lv}\n(n={int(m.sum())})" for lv, m in levels], fontsize=7,
                      rotation=30 if title == "Relation type" else 0, ha="right" if title == "Relation type" else "center")
        ax.set_xlabel(title, fontsize=8)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("SD of error rate over runs")
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="upper center", ncol=len(GROUPS), frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "error_by_feature_sd")


def plot_overlap(items):
    """UpSet形式: 誤答した系統の組み合わせごとの文数(どれも誤答しない文は除く)。"""
    wrong = np.column_stack([items[f"err_{g}"].to_numpy() >= WRONG_THRESHOLD for g in GROUPS])
    combos = []
    for k in range(1, len(GROUPS) + 1):
        for c in itertools.combinations(range(len(GROUPS)), k):
            key = np.zeros(len(GROUPS), bool)
            key[list(c)] = True
            n = int((wrong == key).all(axis=1).sum())
            if n:
                combos.append((key, n))
    combos.sort(key=lambda t: -t[1])
    fig, (ax_bar, ax_dot) = plt.subplots(2, 1, figsize=(0.45 * len(combos) + 2.4, 4.2), sharex=True,
                                         gridspec_kw={"height_ratios": [2.2, 1]})
    x = np.arange(len(combos))
    ax_bar.bar(x, [n for _, n in combos], width=0.6, color=COLOR_BAR, zorder=2)
    for xi, (_, n) in zip(x, combos):
        ax_bar.text(xi, n + 0.3, str(n), ha="center", va="bottom", fontsize=7, color="#333333")
    ax_bar.set_ylabel("Sentences")
    ax_bar.grid(axis="y", color="#e5e5e5", lw=0.6, zorder=0)
    ax_bar.spines[["top", "right"]].set_visible(False)
    for gi, g in enumerate(GROUPS):
        for xi, (key, _) in zip(x, combos):
            ax_dot.scatter(xi, gi, s=36, color=GROUP_COLOR[g] if key[gi] else "#dddddd", zorder=3)
        ax_dot.text(-0.8, gi, f"{GROUP_LABEL[g]} ({int(wrong[:, gi].sum())})", ha="right", va="center",
                    fontsize=8)
    for xi, (key, _) in zip(x, combos):
        idx = np.where(key)[0]
        if len(idx) > 1:
            ax_dot.plot([xi, xi], [idx.min(), idx.max()], color="#555555", lw=1.2, zorder=2)
    ax_dot.set_yticks([])
    ax_dot.set_ylim(len(GROUPS) - 0.5, -0.5)
    ax_dot.set_xlim(-0.6, len(combos) - 0.4)
    ax_dot.spines[["top", "right", "left", "bottom"]].set_visible(False)
    # 誤答の定義を図に書く(10 runの多数決。左の括弧はその系統の誤答の文の数、2026-11-19)
    ax_bar.text(0.99, 0.97, f"Error = misclassified in ≥ {int(WRONG_THRESHOLD * 100)}% of runs (10 runs per system)\n"
                "Numbers in parentheses: sentences misclassified by each system", transform=ax_bar.transAxes,
                ha="right", va="top", fontsize=7, color="#333333")
    ax_dot.tick_params(axis="x", bottom=False, labelbottom=False)
    fig.tight_layout()
    save(fig, "error_overlap")
    return wrong, combos


def write_examples(items, wrong):
    """誤答の実例。各分類で、誤答率の合計が大きい順(同じなら文の短い順)にN_EXAMPLES件。"""
    enc = GROUPS.index("encoder")
    others = [i for i in range(len(GROUPS)) if i != enc]
    cats = {
        "All systems wrong": wrong.all(axis=1),
        "Only the encoder wrong": wrong[:, enc] & ~wrong[:, others].any(axis=1),
        "Only the encoder correct": ~wrong[:, enc] & wrong[:, others].all(axis=1),
    }
    total = sum(items[f"err_{g}"] for g in GROUPS)
    rows = []
    for cat, mask in cats.items():
        sub = items[mask].assign(_total=total[mask]).sort_values(["_total", "n_words"], ascending=[False, True])
        for r in sub.head(N_EXAMPLES).itertuples():
            rows.append({"Category": f"{cat} (n={int(mask.sum())})", "Sentence": r.sentence,
                         "Cell A": r.cell_a, "Cell B": r.cell_b, "Gold": int(r.label),
                         "Relation": REL_LABEL[r.relationship],
                         **{f"Error rate ({GROUP_LABEL[g]})": f"{getattr(r, f'err_{g}'):.1f}" for g in GROUPS}})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "error_examples.csv"), index=False)
    heads = list(df.columns)
    md = ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    md += ["| " + " | ".join(str(v).replace("|", "\\|") for v in r) + " |" for r in df.itertuples(index=False)]
    with open(os.path.join(OUT_DIR, "error_examples.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"[Info] Saved {os.path.join(OUT_DIR, 'error_examples.csv')}/.md")
    return cats


# ============================================================================
#  誤答の重なりの深掘り(2026-11-19、ユーザー依頼)
# ============================================================================
# 見落とし(正解1を0)・誤検出(正解0を1)の色は、0039のTPR(ラベル1)・TNR(ラベル0)と同じ紫・ローズ
COLOR_FN, COLOR_FP = "#7B6AA8", "#E3A1A1"
# 関係の種類の色は0049(データセットの図)と同じ
REL_COLOR = {"no": "#eeeeee", "change": "#a9bccf", "unidirectional": "#6a87a6", "bidirectional": "#2f4a66"}


def combo_groups(wrong):
    """主な組み合わせ(誤答の文だけ)。返り値は[(名前, bool配列)]。"""
    enc = GROUPS.index("encoder")
    llm = [i for i in range(len(GROUPS)) if i != enc]
    groups = [("Encoder only", wrong[:, enc] & ~wrong[:, llm].any(axis=1)),
              ("All three LLM-based\n(encoder correct)", ~wrong[:, enc] & wrong[:, llm].all(axis=1)),
              ("All four systems", wrong.all(axis=1))]
    any_wrong = wrong.any(axis=1)
    other = any_wrong & ~np.logical_or.reduce([m for _, m in groups])
    groups.append(("Other combinations", other))
    if sum(int(m.sum()) for _, m in groups) != int(any_wrong.sum()):
        raise ValueError("Combination groups do not partition the misclassified sentences")
    return groups


def plot_combo_breakdown(items, wrong):
    """主な組み合わせごとに、(a) 見落とし/誤検出、(b) 関係の種類の内訳を横の積み上げ棒で示す。"""
    groups = combo_groups(wrong)
    label = items["label"].to_numpy()
    rel = items["relationship"].to_numpy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.0), sharey=True)
    y = np.arange(len(groups))[::-1]
    rows = []
    for yi, (name, m) in zip(y, groups):
        fn, fp = int((m & (label == 1)).sum()), int((m & (label == 0)).sum())
        ax1.barh(yi, fn, color=COLOR_FN, height=0.6, zorder=2, label="Missed relation (gold 1 → 0)" if yi == y[0] else None)
        ax1.barh(yi, fp, left=fn, color=COLOR_FP, height=0.6, zorder=2,
                 label="False relation (gold 0 → 1)" if yi == y[0] else None)
        ax1.text(fn + fp + 0.5, yi, str(fn + fp), va="center", fontsize=8, color="#333333")
        left = 0
        for r in a0049.REL_ORDER:
            n = int((m & (rel == r)).sum())
            ax2.barh(yi, n, left=left, color=REL_COLOR[r], edgecolor="#555555", linewidth=0.5, height=0.6, zorder=2,
                     label=REL_LABEL[r] if yi == y[0] else None)
            left += n
            rows.append(dict(group=name.replace("\n", " "), relationship=r, n=n))
        rows.append(dict(group=name.replace("\n", " "), relationship="FN(gold 1)", n=fn))
        rows.append(dict(group=name.replace("\n", " "), relationship="FP(gold 0)", n=fp))
    ax1.set_yticks(y, [n for n, _ in groups], fontsize=8)
    for ax, xl in ((ax1, "Sentences (error type)"), (ax2, "Sentences (relation type)")):
        ax.set_xlabel(xl, fontsize=8)
        ax.grid(axis="x", color="#e5e5e5", lw=0.6, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    # 凡例は棒に重ならないよう、それぞれの図の上に置く
    ax1.legend(fontsize=7, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    ax2.legend(fontsize=7, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4)
    fig.tight_layout()
    save(fig, "error_combo_breakdown")
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "error_combo_breakdown.csv"), index=False)
    return groups


def plot_error_count_dist(items):
    """文ごとに「10 runのうち何回間違えたか」(1〜10)の分布。0回(いつも正答)の文数は凡例に書く。"""
    n_runs = {g: int(items[f"n_runs_{g}"].iloc[0]) for g in GROUPS}
    if len(set(n_runs.values())) != 1:
        raise ValueError(f"Systems have different numbers of runs: {n_runs}")
    R = next(iter(n_runs.values()))
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    width = 0.8 / len(GROUPS)
    rows = []
    for j, g in enumerate(GROUPS):
        k = np.rint(items[f"err_{g}"].to_numpy() * R).astype(int)
        counts = [int((k == c).sum()) for c in range(R + 1)]
        xs = np.arange(1, R + 1) + (j - (len(GROUPS) - 1) / 2) * width
        ax.bar(xs, counts[1:], width=width, color=GROUP_COLOR[g], edgecolor="white", linewidth=0.6, zorder=2,
               label=f"{GROUP_LABEL[g]} (never wrong: {counts[0]})")
        rows += [dict(group=g, n_wrong_runs=c, sentences=n) for c, n in enumerate(counts)]
    ax.set_xticks(range(1, R + 1))
    ax.set_xlabel(f"Number of runs (out of {R}) in which the sentence was misclassified")
    ax.set_ylabel("Sentences")
    ax.axvline(R * WRONG_THRESHOLD - 0.5, color="#999999", lw=0.8, ls="--", zorder=1)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    save(fig, "error_count_distribution")
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "error_count_distribution.csv"), index=False)


def plot_jaccard(wrong):
    """2系統ずつ、誤答の文の集合の重なり(Jaccard = 共通 / 和集合)。"""
    k = len(GROUPS)
    J = np.ones((k, k))
    for a, b in itertools.combinations(range(k), 2):
        inter = int((wrong[:, a] & wrong[:, b]).sum())
        union = int((wrong[:, a] | wrong[:, b]).sum())
        J[a, b] = J[b, a] = inter / union
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    im = ax.imshow(J, cmap="Purples", vmin=0, vmax=1)
    for a in range(k):
        for b in range(k):
            ax.text(b, a, f"{J[a, b]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if J[a, b] > 0.6 else "#222222")
    labels_ = [GROUP_LABEL[g] for g in GROUPS]
    ax.set_xticks(range(k), labels_, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(k), labels_, fontsize=8)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Jaccard index of misclassified sentences", fontsize=8)
    fig.tight_layout()
    save(fig, "error_jaccard")
    pd.DataFrame(J, index=GROUPS, columns=GROUPS).to_csv(os.path.join(OUT_DIR, "error_jaccard.csv"))
    return J


def save(fig, name):
    for ext in ("png", "svg"):
        path = os.path.join(OUT_DIR, f"{name}.{ext}")
        fig.savefig(path, dpi=600, bbox_inches="tight")
        print(f"[Info] Saved {path}")
    plt.close(fig)


# ============================================================================
#  main
# ============================================================================
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    test_df = a0039.a0038.load_labels()["R"]["pubmed"]
    y = test_df["label"].to_numpy().astype(int)
    systems = load_systems(test_df)
    best = pick_best(systems, y)
    items = load_items(test_df)
    for g in GROUPS:
        items[f"err_{g}"] = (systems[best[g]] != y).mean(axis=0)
        items[f"n_runs_{g}"] = systems[best[g]].shape[0]
    items.to_csv(os.path.join(OUT_DIR, "item_error_rates.csv"), index=False)
    print(f"[Info] Saved {os.path.join(OUT_DIR, 'item_error_rates.csv')}")

    plot_by_feature(items, best, {g: systems[best[g]] != y for g in GROUPS})
    wrong, combos = plot_overlap(items)
    groups = plot_combo_breakdown(items, wrong)
    plot_error_count_dist(items)
    J = plot_jaccard(wrong)
    cats = write_examples(items, wrong)

    path = os.path.join(OUT_DIR, "report.txt")
    with open(path, "w") as fh, contextlib.redirect_stdout(a0039.a0029._Tee(sys.__stdout__, fh)):
        print(f"PubMed test n={len(y)}、誤答 = {len(GROUPS)}系統それぞれ半分以上のrunで間違えた文\n")
        for g in GROUPS:
            e = items[f"err_{g}"]
            print(f"  {GROUP_LABEL[g]:11s} {best[g]:42s} runs={systems[best[g]].shape[0]:2d}  "
                  f"Accuracy={1 - e.mean():.3f}  誤答の文={int((e >= WRONG_THRESHOLD).sum()):3d}  "
                  f"全runで誤答={int((e == 1).sum()):3d}  全runで正答={int((e == 0).sum()):3d}")
        print(f"\n  どの系統も誤答しない文: {int((~wrong.any(axis=1)).sum())}")
        print("  誤答した系統の組み合わせ(多い順):")
        for key, n in combos:
            print(f"    {' + '.join(GROUP_LABEL[g] for g, k in zip(GROUPS, key) if k):45s} {n}")
        print()
        for cat, mask in cats.items():
            print(f"  {cat}: {int(mask.sum())}文、うちラベル1 = {int(items.loc[mask, 'label'].sum())}")
            print("    関係の種類: " + ", ".join(f"{REL_LABEL[r]} {int((items.loc[mask, 'relationship'] == r).sum())}"
                                         for r in a0049.REL_ORDER))
        print("\n  主な組み合わせの内訳(見落とし = 正解1を0、誤検出 = 正解0を1):")
        for name, m in groups:
            print(f"    {name.replace(chr(10), ' '):40s} {int(m.sum()):3d}文  見落とし {int((m & (items['label'] == 1)).sum()):3d}"
                  f"  誤検出 {int((m & (items['label'] == 0)).sum()):3d}")
        print("\n  誤答の文の重なり(Jaccard):")
        for a, b in itertools.combinations(range(len(GROUPS)), 2):
            print(f"    {GROUP_LABEL[GROUPS[a]]:11s} - {GROUP_LABEL[GROUPS[b]]:11s} {J[a, b]:.2f}")
    print(f"[Info] Saved {path}")


if __name__ == "__main__":
    main()
