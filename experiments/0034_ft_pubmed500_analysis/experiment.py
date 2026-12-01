#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
0033(PubMedで学習、テストはPubMed test_matched 300件で固定)のencoderの結果の解析。学習・推論はしない。

学習データは3通り(train_data):
  - semmed        : SemMedのみ(0027の結果。0033と同じ学習seed 5つ(22 24 42 57 75)だけ使う)
  - pubmed        : PubMed 450件のみ(0033)
  - pubmed_semmed : PubMed 450件 + SemMed 1200件を混ぜて学習(0033)
構成は12(R/B x CLS/ENT/HYB x base/CPT)。テストはPubMed test_matched 300件(主)とSemMed test 300件(参考)。

  1. 指標の集計: best_modelの予測からAccuracyとMCCを計算する(保存済みのAccuracyと一致するか確かめる)。
  2. 構成ごとの平均±SD。全構成を横に並べ、学習データごとの棒と各seedの点を重ねた図。
  3. 学習データごとの3要因分散分析(strategy x method x pretrain、0029と同じ関数・同じ対比)。
  4. 学習データの比較: 構成ごとの差(pubmed - semmed、pubmed_semmed - pubmed、pubmed_semmed - semmed、
     Welch、比較ごとに12構成でHolm)と、train_data x 構成の2要因分散分析。
  5. decoder(0028)との比較の図: 学習データごとのencoderのベスト構成(PubMed matchedのAccuracyの平均が最大)と、
     LLM 11モデルを同じPubMed matched 300件で並べる。
"""
import sys
print("Python version:", sys.version)

import os
import importlib.util
import contextlib
import warnings; warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.metrics import accuracy_score, matthews_corrcoef


# ============================================================================
#  設定
# ============================================================================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
EXP_OUTPUT_DIR = os.path.join(OUTPUTS_DIR, "0034_ft_pubmed500_analysis")
os.makedirs(EXP_OUTPUT_DIR, exist_ok=True)

RUN_DIR_0033 = os.path.join(OUTPUTS_DIR, "0033_ft_pubmed500")

# 0029の関数(ラベルの読み込み、0027の集計、decoderの集計、分散分析・対比)をそのまま使う
_spec = importlib.util.spec_from_file_location(
    "ft_fixed_split_analysis_0029",
    os.path.join(PROJECT_ROOT, "experiments", "0029_ft_fixed_split_analysis", "experiment.py"))
a0029 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(a0029)

SEEDS = [22, 24, 42, 57, 75]   # 0033の学習seed。0027(10 seed)からも同じ5つだけ使う
STRATEGIES = a0029.STRATEGIES
METHODS = a0029.METHODS
PRETRAINS = ["base", "CPT"]    # 0033ではnotagを回していない
MODELS = [f"{s}-{m}-{p}" for s in STRATEGIES for p in PRETRAINS for m in METHODS]
TRAIN_DATA = ["semmed", "pubmed", "pubmed_semmed"]
TRAIN_LABEL = {"semmed": "SemMed only (0027)", "pubmed": "PubMed 450",
               "pubmed_semmed": "PubMed 450 + SemMed 1200"}
TESTS = ["pubmed_matched", "semmed"]
TEST_LABEL = {"pubmed_matched": "PubMed test_matched (n=300)", "semmed": "SemMed test (n=300, reference)"}
METRICS = ["accuracy", "mcc"]
# 学習データの比較(差 = 前 - 後)
TRAIN_PAIRS = [("pubmed", "semmed"), ("pubmed_semmed", "pubmed"), ("pubmed_semmed", "semmed")]
BEST_SELECT = ("pubmed_matched", "accuracy")

# 0029と同じ色の考え方(dataviz skill categorical)。SemMedのみは比較の基準なので灰色
COLOR_TRAIN = {"semmed": "#9a9a9a", "pubmed": "#2a78d6", "pubmed_semmed": "#eb6834"}
COLOR_INK = a0029.COLOR_INK


# ============================================================================
#  1. 指標の集計
# ============================================================================
def collect_0033(labels):
    """0033の予測から指標を計算する。0033のPubMedテストはtest_fullの行順のままmatchedのidだけを残したもの。"""
    rows = []
    for model in MODELS:
        strategy, method, pretrain = model.split("-")
        lab = labels[strategy]
        y_semmed = lab["semmed"]["label"].to_numpy().astype(int)
        # matched_idxはtest_matchedの行順なので、test_fullの行順(0033の順)に並べ直す
        y_pubmed = lab["pubmed"]["label"].to_numpy().astype(int)[np.sort(lab["matched_idx"])]
        for train_data in ("pubmed", "pubmed_semmed"):
            for seed in SEEDS:
                run_dir = os.path.join(RUN_DIR_0033, train_data, model, str(seed))
                pairs = {"semmed": (y_semmed, a0029.read_pred(run_dir, "semmed", len(y_semmed))),
                         "pubmed_matched": (y_pubmed, a0029.read_pred(run_dir, "pubmed", len(y_pubmed)))}
                for dataset, test in (("semmed", "semmed"), ("pubmed", "pubmed_matched")):
                    saved = pd.read_csv(os.path.join(run_dir, f"{dataset}_metrics_best.csv"))["test_accuracy"].item()
                    acc = accuracy_score(*pairs[test])
                    if abs(saved - acc) > 1e-6:
                        raise ValueError(f"Accuracy mismatch {train_data}/{model}/{seed}/{dataset}: "
                                         f"saved {saved}, computed {acc}")
                for test, (y, p) in pairs.items():
                    rows.append(dict(train_data=train_data, model=model, strategy=strategy, method=method,
                                     pretrain=pretrain, seed=seed, test=test, n=len(y),
                                     accuracy=accuracy_score(y, p), mcc=matthews_corrcoef(y, p)))
    return pd.DataFrame(rows)


def collect_all(labels):
    df_0027 = a0029.collect_metrics(labels)
    df_0027 = df_0027[df_0027.model.isin(MODELS) & df_0027.seed.isin(SEEDS) & df_0027.test.isin(TESTS)]
    df = pd.concat([df_0027.assign(train_data="semmed"), collect_0033(labels)], ignore_index=True)
    counts = df.groupby(["train_data", "model", "test"]).size()
    if len(counts) != len(TRAIN_DATA) * len(MODELS) * len(TESTS) or (counts != len(SEEDS)).any():
        raise ValueError(f"Unbalanced runs:\n{counts[counts != len(SEEDS)]}")
    return df


def summarize(df):
    long = df.melt(id_vars=["train_data", "model", "strategy", "method", "pretrain", "seed", "test"],
                   value_vars=METRICS, var_name="metric")
    out = (long.groupby(["metric", "test", "train_data", "model", "strategy", "method", "pretrain"])["value"]
           .agg(mean="mean", sd="std", n="count").reset_index())
    out["ci_half"] = stats.t.ppf(0.975, out["n"] - 1) * out["sd"] / np.sqrt(out["n"])
    return out


# ============================================================================
#  4. 学習データの比較
# ============================================================================
def welch(x, y):
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    se = np.sqrt(vx + vy)
    dof = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    diff = x.mean() - y.mean()
    h = stats.t.ppf(0.975, dof) * se
    return dict(diff=diff, ci_lo=diff - h, ci_hi=diff + h, t=diff / se, p=2 * stats.t.sf(abs(diff / se), dof))


def compare_train_data(df, value):
    """構成ごとの学習データ間の差(Welch)。Holmは比較(a-b)ごとに12構成で行う。"""
    rows = []
    for a, b in TRAIN_PAIRS:
        sub = []
        for model in MODELS:
            x = df[(df.train_data == a) & (df.model == model)][value].to_numpy()
            y = df[(df.train_data == b) & (df.model == model)][value].to_numpy()
            sub.append(dict(comparison=f"{a} - {b}", model=model, **welch(x, y)))
        sub = pd.DataFrame(sub)
        sub["p_holm"] = a0029.holm(sub["p"])
        rows.append(sub)
    return pd.concat(rows, ignore_index=True)


def anova_train_data(df, value):
    """train_data x 構成(12)の2要因分散分析(Type III)。学習データの効果が構成によって変わるかを見る。"""
    d = df.rename(columns={value: "y"})
    fit = smf.ols("y ~ C(train_data,Sum)*C(model,Sum)", data=d).fit()
    aov = sm.stats.anova_lm(fit, typ=3)
    # statsmodelsの版によって項の名前に空白が入る("C(train_data, Sum)")ので取り除く
    aov.index = [i.replace(" ", "") for i in aov.index]
    ss_res = float(aov.loc["Residual", "sum_sq"])
    rows = []
    for term, name in (("C(train_data,Sum)", "train_data"), ("C(model,Sum)", "model"),
                       ("C(train_data,Sum):C(model,Sum)", "train_data:model")):
        ss = float(aov.loc[term, "sum_sq"])
        rows.append(dict(term=name, df=int(aov.loc[term, "df"]), F=float(aov.loc[term, "F"]),
                         p=float(aov.loc[term, "PR(>F)"]), eta2_G=ss / (ss + ss_res)))
    return pd.DataFrame(rows), float(fit.df_resid)


# ============================================================================
#  図
# ============================================================================
def plot_all_models(df, summary, metric):
    """行=テスト。12構成ごとに学習データ3通りの棒(平均、誤差棒=SD)と各seedの点。y軸は0〜1。"""
    rng = np.random.default_rng(0)   # 点の横ずらし用(見た目だけ)
    width = 0.26
    x = np.arange(len(MODELS))
    fig, axes = plt.subplots(len(TESTS), 1, figsize=(13, 8), sharex=True)
    for ax, test in zip(axes, TESTS):
        n_below = 0
        for k, td in enumerate(TRAIN_DATA):
            s = (summary[(summary.metric == metric) & (summary.test == test) & (summary.train_data == td)]
                 .set_index("model").loc[MODELS])
            xs = x + (k - 1) * width
            ax.bar(xs, s["mean"], width=width, color=COLOR_TRAIN[td], edgecolor="white", linewidth=1.5,
                   zorder=2, label=f"{TRAIN_LABEL[td]} (mean ± SD)")
            ax.errorbar(xs, s["mean"], yerr=s["sd"], fmt="none", ecolor=COLOR_INK, capsize=2, lw=1, zorder=3)
            for i, model in enumerate(MODELS):
                pts = df[(df.test == test) & (df.train_data == td) & (df.model == model)][metric].to_numpy()
                n_below += int((pts < 0).sum())
                ax.scatter(xs[i] + rng.uniform(-0.07, 0.07, len(pts)), pts, s=8, color=COLOR_INK, alpha=0.6,
                           linewidths=0, zorder=4)
        if n_below:
            ax.text(0.99, 0.02, f"{n_below} seed values < 0 not shown", transform=ax.transAxes,
                    ha="right", fontsize=8, color=COLOR_INK)
        ax.axvline(len(MODELS) / 2 - 0.5, color=COLOR_INK, lw=0.8)
        ax.set_ylim(0, 1)
        ax.set_title(TEST_LABEL[test], fontsize=10, color=COLOR_INK)
        ax.set_ylabel("Accuracy" if metric == "accuracy" else "MCC")
        ax.grid(axis="y", color="#e5e5e5", lw=0.6, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xticks(x, MODELS, rotation=60, ha="right", fontsize=8)
    handles, lbls = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=COLOR_INK, alpha=0.6, marker="o", lw=0))
    lbls.append("each seed")
    axes[0].legend(handles, lbls, fontsize=8, frameon=False, ncol=4, loc="upper left")
    fig.suptitle(f"{metric}: all configurations by training data ({len(SEEDS)} training seeds)", fontsize=11)
    fig.tight_layout()
    path = os.path.join(EXP_OUTPUT_DIR, f"all_models_{metric}.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Info] Saved {path}")


def plot_interaction(summary, metric, test):
    """行=学習データ、列=strategy。x=method、線=pretrain(平均と95%CI)。"""
    scale = 100 if metric == "accuracy" else 1
    fig, axes = plt.subplots(len(TRAIN_DATA), len(STRATEGIES), figsize=(8, 9), sharey=True)
    x = np.arange(len(METHODS))
    for i, td in enumerate(TRAIN_DATA):
        for j, s in enumerate(STRATEGIES):
            ax = axes[i, j]
            for k, p in enumerate(PRETRAINS):
                sub = (summary[(summary.metric == metric) & (summary.test == test) & (summary.train_data == td)
                               & (summary.strategy == s) & (summary.pretrain == p)]
                       .set_index("method").loc[METHODS])
                ax.errorbar(x + (k - 0.5) * 0.08, sub["mean"] * scale, yerr=sub["ci_half"] * scale,
                            color=a0029.COLOR_PRETRAIN[p], lw=2, marker="o", ms=6, capsize=3, label=p)
            ax.set_xticks(x, METHODS)
            ax.set_title(f"{s} / {TRAIN_LABEL[td]}", fontsize=9, color=COLOR_INK)
            ax.grid(axis="y", color="#e5e5e5", lw=0.6)
            ax.spines[["top", "right"]].set_visible(False)
            if j == 0:
                ax.set_ylabel("Accuracy (%)" if metric == "accuracy" else "MCC")
    axes[0, 0].legend(title="pretrain", fontsize=8, title_fontsize=8, frameon=False)
    fig.suptitle(f"{metric} on {TEST_LABEL[test]}: mean and 95% CI over {len(SEEDS)} training seeds", fontsize=11)
    fig.tight_layout()
    path = os.path.join(EXP_OUTPUT_DIR, f"interaction_{test}_{metric}.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Info] Saved {path}")


def plot_best_encoder_vs_decoder(df, dec, best_models, metric):
    """PubMed matched 300件。学習データごとのencoderのベスト構成と、decoder 11モデル(並び順は0029と同じ決め方)。"""
    test = "pubmed_matched"
    rng = np.random.default_rng(0)
    key = dec[dec.test == test].groupby("model")[BEST_SELECT[1]].mean()
    order = []
    for thinking in (False, True):
        group = [m for m, _, t in a0029.DECODER_MODELS if t == thinking]
        order += sorted(group, key=lambda m: -key[m])
    is_thinking = {m: t for m, _, t in a0029.DECODER_MODELS}

    vals = [df[(df.test == test) & (df.train_data == td) & (df.model == best_models[td])][metric].to_numpy()
            for td in TRAIN_DATA]
    vals += [dec[(dec.test == test) & (dec.model == m)][metric].to_numpy() for m in order]
    colors = [COLOR_TRAIN[td] for td in TRAIN_DATA]
    colors += [a0029.COLOR_THINKING if is_thinking[m] else "#c8c8c8" for m in order]
    names = [f"{best_models[td]}\n({TRAIN_LABEL[td]})" for td in TRAIN_DATA] + [m.split("_", 1)[1] for m in order]
    means = [v.mean() for v in vals]
    sds = [v.std(ddof=1) if len(v) > 1 else 0.0 for v in vals]
    x = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(x, means, width=0.75, color=colors, edgecolor="white", linewidth=2, zorder=2)
    ax.errorbar(x, means, yerr=sds, fmt="none", ecolor=COLOR_INK, capsize=3, lw=1, zorder=3)
    n_below = 0
    for i, v in enumerate(vals):
        n_below += int((v < 0).sum())
        if len(v) > 1:
            ax.scatter(i + rng.uniform(-0.2, 0.2, len(v)), v, s=10, color=COLOR_INK, alpha=0.6,
                       linewidths=0, zorder=4)
        ax.text(i, max(means[i], 0) + 0.02, f"{means[i]:.3f}", ha="center", fontsize=7, color=COLOR_INK, zorder=5)
    if n_below:
        ax.text(0.99, 0.02, f"{n_below} values < 0 not shown", transform=ax.transAxes,
                ha="right", fontsize=8, color=COLOR_INK)
    ax.axvline(len(TRAIN_DATA) - 0.5, color=COLOR_INK, lw=0.8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy" if metric == "accuracy" else "MCC")
    ax.set_xticks(x, names, rotation=60, ha="right", fontsize=8)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR_TRAIN[td], label=f"encoder: {TRAIN_LABEL[td]}")
               for td in TRAIN_DATA]
    handles += [plt.Rectangle((0, 0), 1, 1, color="#c8c8c8", label="LLM, greedy (1 run)"),
                plt.Rectangle((0, 0), 1, 1, color=a0029.COLOR_THINKING,
                              label=f"LLM, thinking ({len(a0029.GEN_SEEDS)} gen seeds)")]
    ax.legend(handles=handles, fontsize=7, frameon=False, ncol=3, loc="upper left")
    ax.set_title(f"{metric} on {TEST_LABEL[test]}: best encoder per training data vs LLMs (QA4RE)",
                 fontsize=10, color=COLOR_INK)
    fig.tight_layout()
    path = os.path.join(EXP_OUTPUT_DIR, f"best_encoder_vs_decoder_{metric}.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Info] Saved {path}")


# ============================================================================
#  レポート
# ============================================================================
def report_anova(title, metric, aov, con, mse, df_res):
    scale, unit = (100, "pt") if metric == "accuracy" else (1, "")
    print("=" * 90)
    print(f"  {title} / {metric}")
    print("=" * 90)
    print(f"[分散分析] 12構成 x {len(SEEDS)} seed, ブロックなし, 残差SD = {np.sqrt(mse) * scale:.2f}{unit}"
          f" (df={df_res:.0f})")
    print(f"  {'term':28s}{'df':>3s}{'F':>9s}{'p':>11s}{'p_holm':>11s}{'eta2_G':>9s}{'p(seed block)':>15s}")
    for r in aov.itertuples():
        print(f"  {r.term:28s}{r.df:>3d}{r.F:>9.3f}{r.p:>11.4g}{r.p_holm:>11.4g} {a0029.stars(r.p_holm):<3s}"
              f"{r.eta2_G:>6.3f}{r.p_seed_block:>15.4g}")
    for fam in ["main", "interaction", "interaction_by_method",
                "simple_strategy", "simple_method", "simple_pretrain"]:
        sub = con[con.family == fam]
        print(f"\n[{fam}] (Holm within family, n={len(sub)})")
        for r in sub.itertuples():
            print(f"  {r.contrast:62s}{r.diff * scale:>+8.2f} [{r.ci_lo * scale:+.2f}, {r.ci_hi * scale:+.2f}]"
                  f"  p={r.p:.3g} holm={r.p_holm:.3g} {a0029.stars(r.p_holm)}")
    print()


def report_train_data(test, metric, summary, comp, aov2, df_res2):
    scale = 100 if metric == "accuracy" else 1
    print("=" * 90)
    print(f"  学習データの比較: {TEST_LABEL[test]} / {metric}")
    print("=" * 90)
    s = (summary[(summary.metric == metric) & (summary.test == test)]
         .pivot(index="model", columns="train_data", values="mean").loc[MODELS, TRAIN_DATA])
    print("[構成ごとの平均]")
    print(f"  {'model':14s}" + "".join(f"{td:>16s}" for td in TRAIN_DATA))
    for model, r in s.iterrows():
        print(f"  {model:14s}" + "".join(f"{r[td] * scale:>16.2f}" for td in TRAIN_DATA))
    print(f"  {'(12構成の平均)':14s}" + "".join(f"{s[td].mean() * scale:>16.2f}" for td in TRAIN_DATA))
    print(f"\n[train_data x 構成の分散分析] (Type III, 残差df={df_res2:.0f})")
    for r in aov2.itertuples():
        print(f"  {r.term:20s} df={r.df:<3d} F={r.F:8.3f} p={r.p:.4g} eta2_G={r.eta2_G:.3f}")
    for comparison, sub in comp.groupby("comparison", sort=False):
        print(f"\n[{comparison}] (構成ごと、Welch、Holm over {len(sub)})")
        for r in sub.itertuples():
            print(f"  {r.model:14s}{r.diff * scale:>+8.2f} [{r.ci_lo * scale:+.2f}, {r.ci_hi * scale:+.2f}]"
                  f"  p={r.p:.3g} holm={r.p_holm:.3g} {a0029.stars(r.p_holm)}")
    print()


if __name__ == "__main__":
    labels = a0029.load_labels()
    df = collect_all(labels)
    df.to_csv(os.path.join(EXP_OUTPUT_DIR, "all_metrics_raw.csv"), index=False)
    summary = summarize(df)
    summary.to_csv(os.path.join(EXP_OUTPUT_DIR, "summary_by_config.csv"), index=False)
    print(f"[Info] Collected {len(df)} rows ({len(TRAIN_DATA)} train data x {len(MODELS)} models x "
          f"{len(SEEDS)} seeds x {len(TESTS)} tests)")

    aov_all, con_all, comp_all, aov2_all = [], [], [], []
    report_path = os.path.join(EXP_OUTPUT_DIR, "statistical_report.txt")
    with open(report_path, "w") as fh, contextlib.redirect_stdout(a0029._Tee(sys.__stdout__, fh)):
        for metric in METRICS:
            for test in TESTS:
                d = df[df.test == test]
                comp = compare_train_data(d, metric)
                aov2, df_res2 = anova_train_data(d, metric)
                report_train_data(test, metric, summary, comp, aov2, df_res2)
                comp_all.append(comp.assign(metric=metric, test=test))
                aov2_all.append(aov2.assign(metric=metric, test=test))
                for td in TRAIN_DATA:
                    sub = d[d.train_data == td]
                    aov, mse, df_res = a0029.anova(sub, metric)
                    con = a0029.contrasts(sub, metric, mse, df_res)
                    report_anova(f"{TRAIN_LABEL[td]} / {TEST_LABEL[test]}", metric, aov, con, mse, df_res)
                    aov_all.append(aov.assign(metric=metric, test=test, train_data=td))
                    con_all.append(con.assign(metric=metric, test=test, train_data=td))
    print(f"[Info] Saved {report_path}")
    pd.concat(aov_all, ignore_index=True).to_csv(os.path.join(EXP_OUTPUT_DIR, "anova.csv"), index=False)
    pd.concat(con_all, ignore_index=True).to_csv(os.path.join(EXP_OUTPUT_DIR, "contrasts.csv"), index=False)
    pd.concat(comp_all, ignore_index=True).to_csv(
        os.path.join(EXP_OUTPUT_DIR, "train_data_comparison.csv"), index=False)
    pd.concat(aov2_all, ignore_index=True).to_csv(
        os.path.join(EXP_OUTPUT_DIR, "train_data_anova.csv"), index=False)

    # decoder: 学習データごとのencoderのベスト構成と並べる
    dec, parse_summary = a0029.collect_decoder_metrics(labels)
    dec.to_csv(os.path.join(EXP_OUTPUT_DIR, "decoder_metrics_raw.csv"), index=False)
    sel = summary[(summary.test == BEST_SELECT[0]) & (summary.metric == BEST_SELECT[1])]
    best_models = {td: sel[sel.train_data == td].set_index("model")["mean"].idxmax() for td in TRAIN_DATA}
    for td in TRAIN_DATA:
        print(f"[Info] Best encoder ({TRAIN_LABEL[td]}, {BEST_SELECT[0]} {BEST_SELECT[1]}): {best_models[td]}")

    for metric in METRICS:
        plot_all_models(df, summary, metric)
        plot_best_encoder_vs_decoder(df, dec, best_models, metric)
        for test in TESTS:
            plot_interaction(summary, metric, test)
