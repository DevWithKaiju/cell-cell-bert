#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
experiments/0038_ft_pubmed_main_analysis/experiment.py

0037(PubMed 800件を主にしたencoderの本番)の結果の解析。学習・推論はしない。

学習データは2通り(train_data): pubmed(PubMed train 450件)、pubmed_semmed(+ SemMed 1200件 = train 1080 + val 120、計1650件。
2026-11-09に1080件から変更。1080件の結果は0037の_pubmed_semmed_sm1080/にあり、このスクリプトでは読まない)。
構成は12(R/B x CLS/ENT/HYB x base/CPT)、学習seedは10。
テストはPubMed test 300件(主、0035の分割)とSemMed test 300件(参考、0026の分割)。

  1. 指標の集計: best_modelの予測からAccuracy・MCC・F1(陽性クラス)・macro F1・陽性予測率を計算する
     (保存済みのAccuracyと一致するか確かめる)。training_log.csvから、dev lossが最小のepoch(best)と止まったepochも拾う。
  2. 構成ごとの平均・SD・95%CI・最小・最大。
  3. 学習データごとの3要因分散分析(strategy x method x pretrain、0029と同じ関数・同じ対比)。
  4. 学習データの比較: 構成ごとの差(pubmed_semmed - pubmed、Welch、12構成でHolm)と、
     train_data x 構成の2要因分散分析(0034と同じ関数)。
  5. 図: 全構成の棒+各seedの点、交互作用の図、学習のepoch数の分布。

decoder(QA4RE)との比較は、0028を新しいテストで回し直してから足す(このスクリプトでは読まない)。
"""
import sys
print("Python version:", sys.version)

import os
import argparse
import importlib.util
import contextlib
import warnings; warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef


# ============================================================================
#  設定
# ============================================================================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
EXP_OUTPUT_DIR = os.path.join(OUTPUTS_DIR, "0038_ft_pubmed_main_analysis")
RUN_DIR_0037 = os.path.join(OUTPUTS_DIR, "0037_ft_pubmed_main")
DATA_ROOT = os.environ.get("DATASET_DIR", os.path.join(PROJECT_ROOT, "data"))
PUBMED_TEST_DIR = os.path.join(DATA_ROOT, "pubmed_group_split", "split22_test300", "pubmed")
SEMMED_TEST_DIR = os.path.join(DATA_ROOT, "fixed_split", "split22_train1200_test300", "semmed")


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(PROJECT_ROOT, "experiments", rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# 0029: 分散分析・対比・Holm・予測の読み込み。0034: 学習データの比較(Welch、train_data x 構成の分散分析)
a0029 = _load("ft_fixed_split_analysis_0029", "0029_ft_fixed_split_analysis/experiment.py")
a0034 = _load("ft_pubmed500_analysis_0034", "0034_ft_pubmed500_analysis/experiment.py")

SEEDS_ALL = [22, 24, 42, 57, 75, 11, 33, 66, 88, 99]   # 0037の学習seed
STRATEGIES = a0029.STRATEGIES
METHODS = a0029.METHODS
PRETRAINS = ["base", "CPT"]
MODELS = [f"{s}-{m}-{p}" for s in STRATEGIES for p in PRETRAINS for m in METHODS]
SUFFIX = a0029.SUFFIX
TRAIN_DATA = ["pubmed", "pubmed_semmed"]
TRAIN_LABEL = {"pubmed": "PubMed", "pubmed_semmed": "PubMed+SemMed"}
TRAIN_PAIRS = [("pubmed_semmed", "pubmed")]   # 差 = 前 - 後
# 学習データの件数。1 epochのstep数(= ceil(件数 / batch 16))で、古い1080件のrunが混ざっていないことを確かめる
N_TRAIN = {"pubmed": 450, "pubmed_semmed": 1650}
BATCH_SIZE = 16
TESTS = ["pubmed", "semmed"]
TEST_LABEL = {"pubmed": "PubMed test (n=300)", "semmed": "SemMed test (n=300, reference)"}
TEST_SIZE = 300
METRICS = ["accuracy", "mcc", "f1"]          # 主な指標(分散分析・比較を行う)
EXTRA_METRICS = ["f1_macro", "pred_pos_rate", "tpr", "tnr"]  # 集計だけ(tpr・tnrは表用、2026-11-19)
METRIC_LABEL = {"accuracy": "Accuracy", "mcc": "MCC", "f1": "F1 (positive)",
                "f1_macro": "macro F1", "pred_pos_rate": "predicted positive rate"}
BEST_SELECT = ("pubmed", "accuracy")

# 論文の図で統一する配色(2026-11-18): 系統=色相(encoder青、LoRA緑、公開LLM橙、API灰)、学習データ=明度
# (PubMedは明るく、+SemMedは濃く)。色相はOkabe-Ito(色覚の多様性に配慮した配色)から取る
COLOR_TRAIN = {"pubmed": "#8fc1e3", "pubmed_semmed": "#0072B2"}
COLOR_INK = a0029.COLOR_INK


# ============================================================================
#  1. 指標の集計
# ============================================================================
def load_labels():
    """テストの正解ラベル。R形式とB形式で行の並び(id)とラベルが同じことを確かめる。"""
    labels = {}
    for strategy in STRATEGIES:
        sfx = SUFFIX[strategy]
        lab = {"pubmed": pd.read_csv(os.path.join(PUBMED_TEST_DIR, f"test_{sfx}.csv"), dtype={"id": str}),
               "semmed": pd.read_csv(os.path.join(SEMMED_TEST_DIR, f"test_{sfx}.csv"), dtype={"id": str})}
        for test, df in lab.items():
            if len(df) != TEST_SIZE or not df["id"].is_unique:
                raise ValueError(f"Unexpected {test} test ({sfx}): n={len(df)}, unique ids={df['id'].is_unique}")
            if set(df["label"].unique()) != {0, 1}:
                raise ValueError(f"Unexpected labels in {test} test ({sfx}): {sorted(df['label'].unique())}")
        labels[strategy] = lab
    for test in TESTS:
        r, b = labels["R"][test], labels["B"][test]
        if not (r["id"].equals(b["id"]) and r["label"].equals(b["label"])):
            raise ValueError(f"R/B test files differ in id or label order ({test})")
    return labels


def read_epochs(run_dir, n_train, max_epochs=30):
    """training_log.csvから、dev lossが最小のepoch(best_modelのepoch)と最後のepochを返す。
    1 epoch目のstep数が学習データの件数と合うことも確かめる。"""
    log = pd.read_csv(os.path.join(run_dir, "training_log.csv"))
    ev = log.dropna(subset=["eval_loss"])
    if ev.empty or ev["epoch"].duplicated().any():
        raise ValueError(f"Unexpected eval rows in training_log: {run_dir}")
    steps = int(ev.loc[ev["epoch"] == 1.0, "step"].item())
    if steps != -(-n_train // BATCH_SIZE):
        raise ValueError(f"Steps per epoch {steps} do not match {n_train} training rows: {run_dir}")
    best = ev.loc[ev["eval_loss"].idxmin()]
    stop = float(ev["epoch"].max())
    if stop > max_epochs:
        raise ValueError(f"Trained beyond max_epochs ({stop}): {run_dir}")
    return dict(best_epoch=int(best["epoch"]), stop_epoch=int(stop),
                best_dev_loss=float(best["eval_loss"]), best_dev_accuracy=float(best["eval_accuracy"]))


def metrics(y, p):
    return dict(accuracy=accuracy_score(y, p), mcc=matthews_corrcoef(y, p),
                f1=f1_score(y, p, pos_label=1, zero_division=0),
                f1_macro=f1_score(y, p, average="macro", zero_division=0),
                pred_pos_rate=float(p.mean()),
                tpr=float(p[y == 1].mean()), tnr=float(1 - p[y == 0].mean()))


def collect(labels, seeds):
    rows, epoch_rows = [], []
    for train_data in TRAIN_DATA:
        for model in MODELS:
            strategy, method, pretrain = model.split("-")
            for seed in seeds:
                run_dir = os.path.join(RUN_DIR_0037, train_data, model, str(seed))
                ep = read_epochs(run_dir, N_TRAIN[train_data])
                epoch_rows.append(dict(train_data=train_data, model=model, seed=seed, **ep))
                for test in TESTS:
                    y = labels[strategy][test]["label"].to_numpy().astype(int)
                    p = a0029.read_pred(run_dir, test, len(y))
                    # 0037が保存したAccuracyと一致するか(予測とラベルの行の対応が正しいことの確認)
                    saved = pd.read_csv(os.path.join(run_dir, f"{test}_metrics_best.csv"))["test_accuracy"].item()
                    m = metrics(y, p)
                    if abs(saved - m["accuracy"]) > 1e-6:
                        raise ValueError(f"Accuracy mismatch {train_data}/{model}/{seed}/{test}: "
                                         f"saved {saved}, computed {m['accuracy']}")
                    rows.append(dict(train_data=train_data, model=model, strategy=strategy, method=method,
                                     pretrain=pretrain, seed=seed, test=test, n=len(y), **m))
    df = pd.DataFrame(rows)
    counts = df.groupby(["train_data", "model", "test"]).size()
    if len(counts) != len(TRAIN_DATA) * len(MODELS) * len(TESTS) or (counts != len(seeds)).any():
        raise ValueError(f"Unbalanced runs:\n{counts[counts != len(seeds)]}")
    return df, pd.DataFrame(epoch_rows)


def summarize(df):
    long = df.melt(id_vars=["train_data", "model", "strategy", "method", "pretrain", "seed", "test"],
                   value_vars=METRICS + EXTRA_METRICS, var_name="metric")
    out = (long.groupby(["metric", "test", "train_data", "model", "strategy", "method", "pretrain"])["value"]
           .agg(mean="mean", sd="std", min="min", max="max", n="count").reset_index())
    out["ci_half"] = stats.t.ppf(0.975, out["n"] - 1) * out["sd"] / np.sqrt(out["n"])
    return out


# ============================================================================
#  図
# ============================================================================
def plot_all_models(df, summary, metric, n_seeds):
    """行=テスト。12構成ごとに学習データ2通りの棒(平均、誤差棒=SD)と各seedの点。"""
    rng = np.random.default_rng(0)   # 点の横ずらし用(見た目だけ)
    width = 0.38
    x = np.arange(len(MODELS))
    fig, axes = plt.subplots(len(TESTS), 1, figsize=(12, 8), sharex=True)
    for ax, test in zip(axes, TESTS):
        n_below = 0
        for k, td in enumerate(TRAIN_DATA):
            s = (summary[(summary.metric == metric) & (summary.test == test) & (summary.train_data == td)]
                 .set_index("model").loc[MODELS])
            xs = x + (k - 0.5) * width
            ax.bar(xs, s["mean"], width=width, color=COLOR_TRAIN[td], edgecolor="white", linewidth=1.5,
                   zorder=2, label=f"{TRAIN_LABEL[td]} (mean ± SD)")
            ax.errorbar(xs, s["mean"], yerr=s["sd"], fmt="none", ecolor=COLOR_INK, capsize=2, lw=1, zorder=3)
            for i, model in enumerate(MODELS):
                pts = df[(df.test == test) & (df.train_data == td) & (df.model == model)][metric].to_numpy()
                n_below += int((pts < 0).sum())
                ax.scatter(xs[i] + rng.uniform(-0.1, 0.1, len(pts)), pts, s=8, color=COLOR_INK, alpha=0.6,
                           linewidths=0, zorder=4)
        if n_below:
            ax.text(0.99, 0.02, f"{n_below} seed values < 0 not shown", transform=ax.transAxes,
                    ha="right", fontsize=8, color=COLOR_INK)
        ax.axvline(len(MODELS) / 2 - 0.5, color=COLOR_INK, lw=0.8)
        ax.set_ylim(0, 1)
        ax.set_title(TEST_LABEL[test], fontsize=10, color=COLOR_INK)
        ax.set_ylabel(METRIC_LABEL[metric])
        ax.grid(axis="y", color="#e5e5e5", lw=0.6, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xticks(x, MODELS, rotation=60, ha="right", fontsize=8)
    handles, lbls = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=COLOR_INK, alpha=0.6, marker="o", lw=0))
    lbls.append("each seed")
    axes[0].legend(handles, lbls, fontsize=8, frameon=False, ncol=3, loc="upper left")
    # 論文の図なのでタイトルは付けない(説明はキャプションに書く、2026-11-19)
    fig.tight_layout()
    path = os.path.join(EXP_OUTPUT_DIR, f"all_models_{metric}.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Info] Saved {path}")


def plot_interaction(summary, metric, test, n_seeds):
    """行=学習データ、列=strategy。x=method、線=pretrain(平均と95%CI)。"""
    fig, axes = plt.subplots(len(TRAIN_DATA), len(STRATEGIES), figsize=(8, 6.5), sharey=True)
    x = np.arange(len(METHODS))
    for i, td in enumerate(TRAIN_DATA):
        for j, s in enumerate(STRATEGIES):
            ax = axes[i, j]
            for k, p in enumerate(PRETRAINS):
                sub = (summary[(summary.metric == metric) & (summary.test == test) & (summary.train_data == td)
                               & (summary.strategy == s) & (summary.pretrain == p)]
                       .set_index("method").loc[METHODS])
                ax.errorbar(x + (k - 0.5) * 0.08, sub["mean"], yerr=sub["ci_half"],
                            color=a0029.COLOR_PRETRAIN[p], lw=2, marker="o", ms=6, capsize=3, label=p)
            ax.set_xticks(x, METHODS)
            ax.set_title(f"{s} / {TRAIN_LABEL[td]}", fontsize=9, color=COLOR_INK)
            ax.grid(axis="y", color="#e5e5e5", lw=0.6)
            ax.spines[["top", "right"]].set_visible(False)
            if j == 0:
                ax.set_ylabel(METRIC_LABEL[metric])
    axes[0, 0].legend(title="pretrain", fontsize=8, title_fontsize=8, frameon=False)
    # 論文の図なのでタイトルは付けない(説明はキャプションに書く、2026-11-19)
    fig.tight_layout()
    path = os.path.join(EXP_OUTPUT_DIR, f"interaction_{test}_{metric}.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Info] Saved {path}")


def plot_epochs(epochs):
    """構成ごとのbest epoch(dev lossが最小)の分布。学習データごとに箱ひげ。"""
    fig, axes = plt.subplots(len(TRAIN_DATA), 1, figsize=(12, 6), sharex=True, sharey=True)
    for ax, td in zip(axes, TRAIN_DATA):
        data = [epochs[(epochs.train_data == td) & (epochs.model == m)]["best_epoch"].to_numpy() for m in MODELS]
        ax.boxplot(data, widths=0.5, medianprops=dict(color=COLOR_TRAIN[td], lw=2),
                   flierprops=dict(markersize=3))
        ax.set_title(TRAIN_LABEL[td], fontsize=10, color=COLOR_INK)
        ax.set_ylabel("best epoch (min dev loss)")
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xticks(np.arange(1, len(MODELS) + 1), MODELS, rotation=60, ha="right", fontsize=8)
    fig.tight_layout()
    path = os.path.join(EXP_OUTPUT_DIR, "best_epoch.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Info] Saved {path}")


def read_loss_curve(run_dir):
    """training_log.csvから、epochごとのtrain loss(そのepochの平均)とdev lossを返す。"""
    log = pd.read_csv(os.path.join(run_dir, "training_log.csv"))
    tr = log.dropna(subset=["loss"])[["epoch", "loss"]]
    ev = log.dropna(subset=["eval_loss"])[["epoch", "eval_loss"]]
    if tr["epoch"].duplicated().any() or ev["epoch"].duplicated().any():
        raise ValueError(f"train/eval lossがepochあたり1行ではない: {run_dir}")
    cur = tr.merge(ev, on="epoch", how="outer", validate="one_to_one").sort_values("epoch")
    if cur.isna().any().any():
        raise ValueError(f"train lossとdev lossのepochが揃っていない: {run_dir}")
    return cur


def plot_loss_curves(seeds):
    """学習データごとに、12構成のtrain loss・dev lossの推移を描く。線はseedごと。"""
    curves = {(td, m, s): read_loss_curve(os.path.join(RUN_DIR_0037, td, m, str(s)))
              for td in TRAIN_DATA for m in MODELS for s in seeds}
    ymax = max(max(c["loss"].max(), c["eval_loss"].max()) for c in curves.values()) * 1.05
    rows = [(s, p) for s in STRATEGIES for p in PRETRAINS]
    for td in TRAIN_DATA:
        # 1 epochのstep数が学習データで違う(29 / 104)ので、横軸の範囲は学習データごとに決める
        max_ep = max(int(c["epoch"].max()) for k, c in curves.items() if k[0] == td)
        fig, axes = plt.subplots(len(rows), len(METHODS), figsize=(11, 11), sharex=True, sharey=True)
        for (s, p), ax_row in zip(rows, axes):
            for meth, ax in zip(METHODS, ax_row):
                model = f"{s}-{meth}-{p}"
                runs = [curves[(td, model, seed)] for seed in seeds]
                for col, color in (("loss", "#9a9a9a"), ("eval_loss", COLOR_TRAIN[td])):
                    for c in runs:
                        ax.plot(c["epoch"], c[col], color=color, lw=0.9, alpha=0.6)
                for c in runs:
                    b = c.loc[c["eval_loss"].idxmin()]
                    ax.scatter(b["epoch"], b["eval_loss"], s=14, color=COLOR_INK, zorder=4)
                ax.set_title(model, fontsize=9, color=COLOR_INK)
                ax.set_xlim(0.5, max_ep + 0.5)
                ax.set_ylim(0, ymax)
                ax.grid(color="#e5e5e5", lw=0.6)
                ax.spines[["top", "right"]].set_visible(False)
        for ax in axes[-1]:
            ax.set_xlabel("epoch")
        for ax in axes[:, 0]:
            ax.set_ylabel("loss")
        handles = [plt.Line2D([], [], color="#9a9a9a", lw=1.5),
                   plt.Line2D([], [], color=COLOR_TRAIN[td], lw=1.5),
                   plt.Line2D([], [], color=COLOR_INK, marker="o", ms=4, lw=0)]
        # 論文の図なのでタイトルは付けない(説明はキャプションに書く、2026-11-19)
        fig.legend(handles, ["train loss", "dev loss", "min dev loss (best model)"],
                   loc="upper center", bbox_to_anchor=(0.5, 0.975), ncol=3, frameon=False)
        fig.tight_layout(rect=(0, 0, 1, 0.945))
        path = os.path.join(EXP_OUTPUT_DIR, f"loss_curves_{td}.png")
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"[Info] Saved {path}")


# ============================================================================
#  レポート
# ============================================================================
TABLE_METRICS = [("accuracy", "Accuracy"), ("mcc", "MCC")]


def write_config_table(summary, comp, test, n_seeds, metrics=None, suffix=""):
    """12構成ごとに1行。指標ごとに PubMed / PubMed+SemMed(平均 ± SD over 学習seed)と Δ(+SemMed - PubMed)を並べる。
    Δの印はtrain_data_comparison(Welchのt検定、Holm補正)の p_holm: * < 0.05, ** < 0.01, *** < 0.001。"""
    metrics = metrics or TABLE_METRICS
    s = summary[summary.test == test].set_index(["train_data", "model", "metric"])
    c = comp[comp.test == test].set_index(["metric", "model"])
    star = lambda p: "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
    sub = [TRAIN_LABEL[td] for td in TRAIN_DATA] + ["Δ"]
    caption = (f"Encoder performance on {TEST_LABEL[test].split(' (')[0]} (n=300) for the 12 configurations, "
               f"by training data. Mean $\\pm$ SD over {n_seeds} training seeds; "
               f"$\\Delta$ = PubMed+SemMed $-$ PubMed (Holm-adjusted: * $p<0.05$, ** $p<0.01$, *** $p<0.001$).")
    rows, md_rows, tex_rows = [], [], []
    for model in MODELS:
        row, cells = dict(configuration=model), [model]
        for k, h in metrics:
            for td in TRAIN_DATA:
                r = s.loc[(td, model, k)]
                if int(r["n"]) != n_seeds:
                    raise ValueError(f"{td}/{model}/{k}: expected {n_seeds} seeds, got {int(r['n'])}")
                row[f"{h} {TRAIN_LABEL[td]}"] = f"{r['mean']:.3f} ± {r['sd']:.3f}"
            d = c.loc[(k, model)]
            diff = s.loc[("pubmed_semmed", model, k), "mean"] - s.loc[("pubmed", model, k), "mean"]
            if abs(diff - d["diff"]) > 1e-9:
                raise ValueError(f"{model}/{k}: Δ mismatch {diff} vs {d['diff']}")
            row[f"{h} Δ"] = f"{diff:+.3f}{star(d['p_holm'])}"
            cells += [row[f"{h} {x}"] for x in sub]
        rows.append(row)
        md_rows.append("| " + " | ".join(cells) + " |")
        tex_rows.append(" & ".join(x.replace("±", "$\\pm$") for x in cells) + " \\\\")
    md = [f"<!-- {caption} -->",
          "| Configuration | " + " | ".join(f"{h} ({x})" for _, h in metrics for x in sub) + " |",
          "|" + "---|" * (1 + len(sub) * len(metrics))] + md_rows
    tex = ["\\begin{table}[t]", "\\centering", "\\small", f"\\caption{{{caption}}}",
           "\\begin{tabular}{l " + "c c r " * len(metrics) + "}", "\\toprule",
           " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{h}}}" for _, h in metrics) + " \\\\",
           " ".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(metrics))),
           "Configuration & " + " & ".join(x.replace("Δ", "$\\Delta$") for _ in metrics for x in sub)
           + " \\\\", "\\midrule"] + tex_rows + ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    base = os.path.join(EXP_OUTPUT_DIR, f"table_all_configs_{test}{suffix}")
    pd.DataFrame(rows).to_csv(base + ".csv", index=False)
    with open(base + ".md", "w") as fh:
        fh.write("\n".join(md) + "\n")
    with open(base + ".tex", "w") as fh:
        fh.write("\n".join(tex) + "\n")
    print(f"[Info] Saved {base}.csv/.md/.tex")


def report_overview(summary, epochs):
    print("=" * 90)
    print("  構成ごとの平均 ± SD [最小, 最大](PubMed test)")
    print("=" * 90)
    for td in TRAIN_DATA:
        print(f"\n[{TRAIN_LABEL[td]}]")
        print(f"  {'model':14s}" + "".join(f"{METRIC_LABEL[m]:>26s}" for m in METRICS)
              + f"{'pos rate':>10s}{'best ep':>9s}{'stop ep':>9s}")
        for model in MODELS:
            s = summary[(summary.test == "pubmed") & (summary.train_data == td) & (summary.model == model)]
            s = s.set_index("metric")
            e = epochs[(epochs.train_data == td) & (epochs.model == model)]
            cells = "".join(f"{s.loc[m, 'mean']:>9.3f} ± {s.loc[m, 'sd']:.3f} [{s.loc[m, 'min']:.2f},{s.loc[m, 'max']:.2f}]"
                            for m in METRICS)
            print(f"  {model:14s}{cells}{s.loc['pred_pos_rate', 'mean']:>10.3f}"
                  f"{e['best_epoch'].mean():>9.1f}{e['stop_epoch'].mean():>9.1f}")
    print()


def report_anova(title, metric, aov, con, mse, df_res, n_seeds):
    print("=" * 90)
    print(f"  {title} / {metric}")
    print("=" * 90)
    print(f"[分散分析] 12構成 x {n_seeds} seed, ブロックなし, 残差SD = {np.sqrt(mse):.4f} (df={df_res:.0f})")
    print(f"  {'term':28s}{'df':>3s}{'F':>9s}{'p':>11s}{'p_holm':>11s}{'eta2_G':>9s}{'p(seed block)':>15s}")
    for r in aov.itertuples():
        print(f"  {r.term:28s}{r.df:>3d}{r.F:>9.3f}{r.p:>11.4g}{r.p_holm:>11.4g} {a0029.stars(r.p_holm):<3s}"
              f"{r.eta2_G:>6.3f}{r.p_seed_block:>15.4g}")
    for fam in ["main", "interaction", "interaction_by_method",
                "simple_strategy", "simple_method", "simple_pretrain"]:
        sub = con[con.family == fam]
        print(f"\n[{fam}] (Holm within family, n={len(sub)})")
        for r in sub.itertuples():
            print(f"  {r.contrast:62s}{r.diff:>+8.4f} [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]"
                  f"  p={r.p:.3g} holm={r.p_holm:.3g} {a0029.stars(r.p_holm)}")
    print()


def report_train_data(test, metric, summary, comp, aov2, df_res2):
    print("=" * 90)
    print(f"  学習データの比較: {TEST_LABEL[test]} / {metric}")
    print("=" * 90)
    s = (summary[(summary.metric == metric) & (summary.test == test)]
         .pivot(index="model", columns="train_data", values="mean").loc[MODELS, TRAIN_DATA])
    print("[構成ごとの平均]")
    print(f"  {'model':14s}" + "".join(f"{td:>16s}" for td in TRAIN_DATA))
    for model, r in s.iterrows():
        print(f"  {model:14s}" + "".join(f"{r[td]:>16.4f}" for td in TRAIN_DATA))
    print(f"  {'(12構成の平均)':14s}" + "".join(f"{s[td].mean():>16.4f}" for td in TRAIN_DATA))
    print(f"\n[train_data x 構成の分散分析] (Type III, 残差df={df_res2:.0f})")
    for r in aov2.itertuples():
        print(f"  {r.term:20s} df={r.df:<3d} F={r.F:8.3f} p={r.p:.4g} eta2_G={r.eta2_G:.3f}")
    for comparison, sub in comp.groupby("comparison", sort=False):
        print(f"\n[{comparison}] (構成ごと、Welch、Holm over {len(sub)})")
        for r in sub.itertuples():
            print(f"  {r.model:14s}{r.diff:>+8.4f} [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]"
                  f"  p={r.p:.3g} holm={r.p_holm:.3g} {a0029.stars(r.p_holm)}")
    print()


def main():
    parser = argparse.ArgumentParser()
    # 全seedがそろう前に途中経過を見るとき用(例: --n_seeds 5 で最初の5 seed)。既定は10 seed全部
    parser.add_argument("--n_seeds", type=int, default=len(SEEDS_ALL), choices=range(2, len(SEEDS_ALL) + 1))
    args = parser.parse_args()
    seeds = SEEDS_ALL[:args.n_seeds]
    os.makedirs(EXP_OUTPUT_DIR, exist_ok=True)

    # 0034の比較関数はモジュールの定数(MODELS・TRAIN_PAIRS)を参照するので、0037の水準に合わせる
    if a0034.MODELS != MODELS:
        raise ValueError(f"0034 MODELS differ from 0037: {a0034.MODELS}")
    a0034.TRAIN_PAIRS = TRAIN_PAIRS
    # 0029の対比(contrasts)はLEVELSのpretrainを使う。base/CPTであること
    if a0029.LEVELS["pretrain"] != PRETRAINS:
        raise ValueError(f"0029 LEVELS['pretrain'] is not {PRETRAINS}: {a0029.LEVELS['pretrain']}")

    labels = load_labels()
    df, epochs = collect(labels, seeds)
    df.to_csv(os.path.join(EXP_OUTPUT_DIR, "all_metrics_raw.csv"), index=False)
    epochs.to_csv(os.path.join(EXP_OUTPUT_DIR, "epochs_raw.csv"), index=False)
    summary = summarize(df)
    summary.to_csv(os.path.join(EXP_OUTPUT_DIR, "summary_by_config.csv"), index=False)
    print(f"[Info] Collected {len(df)} rows ({len(TRAIN_DATA)} train data x {len(MODELS)} models x "
          f"{len(seeds)} seeds x {len(TESTS)} tests), seeds={seeds}")

    aov_all, con_all, comp_all, aov2_all = [], [], [], []
    report_path = os.path.join(EXP_OUTPUT_DIR, "statistical_report.txt")
    with open(report_path, "w") as fh, contextlib.redirect_stdout(a0029._Tee(sys.__stdout__, fh)):
        print(f"seeds: {seeds}\n")
        report_overview(summary, epochs)
        sel = summary[(summary.test == BEST_SELECT[0]) & (summary.metric == BEST_SELECT[1])]
        for td in TRAIN_DATA:
            best = sel[sel.train_data == td].set_index("model")["mean"].idxmax()
            print(f"[Info] Best encoder ({TRAIN_LABEL[td]}, {BEST_SELECT[0]} {BEST_SELECT[1]}): {best}")
        print()
        for metric in METRICS:
            for test in TESTS:
                d = df[df.test == test]
                comp = a0034.compare_train_data(d, metric)
                aov2, df_res2 = a0034.anova_train_data(d, metric)
                report_train_data(test, metric, summary, comp, aov2, df_res2)
                comp_all.append(comp.assign(metric=metric, test=test))
                aov2_all.append(aov2.assign(metric=metric, test=test))
                for td in TRAIN_DATA:
                    sub = d[d.train_data == td]
                    aov, mse, df_res = a0029.anova(sub, metric)
                    con = a0029.contrasts(sub, metric, mse, df_res)
                    report_anova(f"{TRAIN_LABEL[td]} / {TEST_LABEL[test]}", metric, aov, con, mse, df_res,
                                 len(seeds))
                    aov_all.append(aov.assign(metric=metric, test=test, train_data=td))
                    con_all.append(con.assign(metric=metric, test=test, train_data=td))
    print(f"[Info] Saved {report_path}")
    pd.concat(aov_all, ignore_index=True).to_csv(os.path.join(EXP_OUTPUT_DIR, "anova.csv"), index=False)
    pd.concat(con_all, ignore_index=True).to_csv(os.path.join(EXP_OUTPUT_DIR, "contrasts.csv"), index=False)
    pd.concat(comp_all, ignore_index=True).to_csv(
        os.path.join(EXP_OUTPUT_DIR, "train_data_comparison.csv"), index=False)
    pd.concat(aov2_all, ignore_index=True).to_csv(
        os.path.join(EXP_OUTPUT_DIR, "train_data_anova.csv"), index=False)

    for metric in METRICS:
        plot_all_models(df, summary, metric, len(seeds))
        for test in TESTS:
            plot_interaction(summary, metric, test, len(seeds))
    plot_epochs(epochs)
    plot_loss_curves(seeds)
    for test in TESTS:
        write_config_table(summary, pd.concat(comp_all, ignore_index=True), test, len(seeds))
    # 本文に表で載せる場合の版: Accuracyだけ(PubMed test)。Acc+MCCの版はSI用(2026-11-19)
    write_config_table(summary, pd.concat(comp_all, ignore_index=True), "pubmed", len(seeds),
                       metrics=[("accuracy", "Accuracy")], suffix="_main")


if __name__ == "__main__":
    main()
