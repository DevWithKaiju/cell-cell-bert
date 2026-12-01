#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
experiments/0046_ft_pubmed_datasize_analysis/experiment.py

0043(学習データの件数を変えたencoder、R-ENT-CPTのみ)の解析。学習・推論はしない。
条件: PubMed {50, 100, 200, 450} x SemMed {0, 200, 400, 800, 1200}の20条件 + SemMedのみ450件(pm0_sm450)、各学習seed 10。
テスト: PubMed test 300件(主、出力は直下)とSemMed test 300件(参考、semmed/)。

  1. 指標: 0039と同じAccuracy・MCC・F1(陽性)・TPR・TNR。予測から計算し、保存済みのAccuracyと照合する。
     各runのtrain_ids.csvが条件どおりの件数・ラベル比で、全seedで同じ行であることも確かめる。
     best epoch・止まったepochも集計する。
  2. bootstrap(0039の関数、B=10000、seed 0): テスト300件を全条件共通に復元抽出(paired)し、学習seedも復元抽出して平均。
  3. 比較(差 = a - b、族ごと・指標ごとにHolm):
       - pubmed_reduce: PubMedを減らすとどこまで落ちるか(pm{50,100,200}_sm0 - pm450_sm0、Holm 3)
       - semmed_add:pm{p}: PubMedの件数ごとに、SemMedを足した効果(pm{p}_sm{s} - pm{p}_sm0、Holm 4)
       - catch_up: 少ないPubMed + SemMedがPubMed 450件のみに届くか(pm{50,100,200}_sm{s>0} - pm450_sm0、Holm 12)
       - equal_size: 件数をそろえた比較(pm0_sm450 - pm450_sm0)
       - vs_0037: 同じ学習データの0037(R-ENT-CPT)との一致の確認(pm450_sm0 - 0037 PubMedのみ、
         pm450_sm1200 - 0037 +SemMed、Holm 2)。行の並びとseedごとの乱数の流れだけが違うので、差は誤差の範囲のはず
  4. 図: 横軸PubMedの件数、SemMedの件数ごとの線(点 = 10 seedの平均、エラーバー = seedのSD)。
     SemMedのみ450件は横の破線。指標ごとに1枚と、TPR・TNRを並べた図。

--allow_partial: 10 seedが揃った条件だけで解析し、outputs/.../partial/に出す(0043の途中経過の確認用)。
   揃っていない条件は名前を表示して除き、それを含む比較は飛ばす。
"""
import sys
import argparse
print("Python version:", sys.version)

import os
import importlib.util
import contextlib
import warnings; warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================================
#  設定
# ============================================================================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
EXP_OUTPUT_DIR = os.path.join(OUTPUTS_DIR, "0046_ft_pubmed_datasize_analysis")
RUN_DIR_0043 = os.path.join(OUTPUTS_DIR, "0043_ft_pubmed_datasize")


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(PROJECT_ROOT, "experiments", rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# 0039: 指標・bootstrap・比較の関数。0038/0029(0039経由): ラベル・予測の読み込み、epoch、Holm
a0039 = _load("pubmed_encoder_decoder_analysis_0039", "0039_pubmed_encoder_decoder_analysis/experiment.py")
a0038 = a0039.a0038
a0029 = a0039.a0029

# 0043と同じ条件(0043のexperiment.pyはtorchを読み込むのでimportせず、ここで定義してディレクトリと照合する)
N_PUBMED = [50, 100, 200, 450]
N_SEMMED = [0, 200, 400, 800, 1200]
CONDITIONS = {f"pm{p}_sm{s}": (p, s) for p in N_PUBMED for s in N_SEMMED} | {"pm0_sm450": (0, 450)}
SEMMED_ONLY = "pm0_sm450"
MODEL_TYPE = "R-ENT-CPT"
SEEDS = a0038.SEEDS_ALL
TESTS = a0038.TESTS
TEST_NAME = a0039.TEST_NAME
METRICS = a0039.METRICS
METRIC_LABEL = a0039.METRIC_LABEL
BAR_METRICS = a0039.BAR_METRICS
N_BOOT = a0039.N_BOOT
BOOT_SEED = a0039.BOOT_SEED
REF_0037 = {"pm450_sm0": "pubmed", "pm450_sm1200": "pubmed_semmed"}   # 同じ学習データの0037の学習データ名

COLOR_INK = a0029.COLOR_INK
# SemMed 0件はPubMedのみの明るい青(0038と同じ)、SemMedの件数が増えるほど濃い青(件数 = 量なので1色相の段階。
# 論文の図の「+SemMedは濃い青」と揃える)
COLOR_SEMMED = {0: a0038.COLOR_TRAIN["pubmed"], 200: "#5aa2d4", 400: "#2b84c2", 800: "#0f6aa6", 1200: "#0b4f80"}
COLOR_SEMMED_ONLY = "#7a7a7a"


def cond_name(p, s):
    return f"pm{p}_sm{s}"


# ============================================================================
#  1. 読み込みと確認
# ============================================================================
def check_conditions_dir():
    """0043の出力に、想定外の条件のディレクトリがないことを確かめる。"""
    found = {d for d in os.listdir(RUN_DIR_0043) if os.path.isdir(os.path.join(RUN_DIR_0043, d))}
    unknown = found - set(CONDITIONS)
    if unknown:
        raise ValueError(f"Unknown condition directories in {RUN_DIR_0043}: {sorted(unknown)}")


def run_dir(cond, seed):
    return os.path.join(RUN_DIR_0043, cond, MODEL_TYPE, str(seed))


def is_complete(cond):
    return all(os.path.exists(os.path.join(run_dir(cond, s), "pubmed_metrics_best.csv")) for s in SEEDS)


def check_train_ids(cond):
    """train_ids.csvが条件どおりの件数・ラベル比で、全seedで同じ行(抜き出しは学習seedによらず固定)か。"""
    n_pm, n_sm = CONDITIONS[cond]
    ref = None
    for seed in SEEDS:
        ids = pd.read_csv(os.path.join(run_dir(cond, seed), "train_ids.csv"), dtype={"id": str})
        counts = ids["source"].value_counts().to_dict()
        expected = {k: v for k, v in (("pubmed", n_pm), ("semmed", n_sm)) if v > 0}
        if counts != expected or ids["label"].sum() * 2 != len(ids) or ids["id"].duplicated().any():
            raise ValueError(f"Unexpected train_ids in {cond} seed {seed}: {counts}, positives={ids['label'].sum()}")
        if ref is None:
            ref = ids
        elif not ids.equals(ref):
            raise ValueError(f"train_ids differ across seeds in {cond} (seed {seed})")
    return ref


def load_preds(cond, test, y):
    """(10 x 300)の予測。保存済みのAccuracyとの一致も確かめる。"""
    runs = []
    for seed in SEEDS:
        d = run_dir(cond, seed)
        p = a0029.read_pred(d, test, len(y))
        saved = float(pd.read_csv(os.path.join(d, f"{test}_metrics_best.csv"))["test_accuracy"].item())
        if not np.isclose((p == y).mean(), saved, atol=1e-9):
            raise ValueError(f"Accuracy mismatch in {d} ({test}): recomputed {(p == y).mean()} vs saved {saved}")
        runs.append(p)
    return np.vstack(runs)


def load_preds_0037(td, test, y):
    runs = [a0029.read_pred(os.path.join(a0038.RUN_DIR_0037, td, MODEL_TYPE, str(s)), test, len(y)) for s in SEEDS]
    return np.vstack(runs)


def collect_epochs(conds):
    rows = []
    for cond in conds:
        n_train = sum(CONDITIONS[cond])
        for seed in SEEDS:
            rows.append(dict(condition=cond, seed=seed, n_train=n_train, **a0038.read_epochs(run_dir(cond, seed), n_train)))
    return pd.DataFrame(rows)


# ============================================================================
#  2. 比較
# ============================================================================
def comparison_pairs():
    """(族, a, b)の一覧(差 = a - b)。"""
    pairs = [("pubmed_reduce", cond_name(p, 0), "pm450_sm0") for p in N_PUBMED[:-1]]
    for p in N_PUBMED:
        pairs += [(f"semmed_add:pm{p}", cond_name(p, s), cond_name(p, 0)) for s in N_SEMMED[1:]]
    pairs += [("catch_up", cond_name(p, s), "pm450_sm0") for p in N_PUBMED[:-1] for s in N_SEMMED[1:]]
    pairs.append(("equal_size", SEMMED_ONLY, "pm450_sm0"))
    # PubMed 450固定でSemMedを1段増やしたときの差(頭打ちかを見る、2026-11-19)
    pairs += [("semmed_step:pm450", cond_name(450, b), cond_name(450, a)) for a, b in zip(N_SEMMED[1:], N_SEMMED[2:])]
    pairs += [("vs_0037", cond, f"0037:{td}") for cond, td in REF_0037.items()]
    return pairs


# ============================================================================
#  図
# ============================================================================
def plot_bars(ax, summary, runs, metric, conds):
    """PubMedの件数ごとの群に、SemMedの件数ごとの棒(平均、誤差棒=SD)と各seedの点。右端にSemMedのみ450件。
    y軸は0〜1(MCCで0未満のseedは数を注記する)。"""
    s = summary[summary.metric == metric].set_index("system")
    rng = np.random.default_rng(0)   # 点の横ずらし用(見た目だけ)
    width = 0.8 / len(N_SEMMED)
    n_below = 0
    groups = [(i, p, sm) for i, p in enumerate(N_PUBMED) for sm in N_SEMMED]
    if SEMMED_ONLY in conds:
        groups.append((len(N_PUBMED), 0, None))
    labeled = set()
    for i, p, sm in groups:
        cond = SEMMED_ONLY if sm is None else cond_name(p, sm)
        if cond not in conds:
            continue
        x = i if sm is None else i + (N_SEMMED.index(sm) - (len(N_SEMMED) - 1) / 2) * width
        color = COLOR_SEMMED_ONLY if sm is None else COLOR_SEMMED[sm]
        label = "SemMed 450 only" if sm is None else (f"+SemMed {sm}" if sm else "PubMed only")
        ax.bar(x, s.loc[cond, "point"], width=width, color=color, edgecolor="white", linewidth=1, zorder=2,
               label=None if label in labeled else label)
        labeled.add(label)
        ax.errorbar(x, s.loc[cond, "point"], yerr=s.loc[cond, "sd_runs"], fmt="none", ecolor=COLOR_INK,
                    capsize=1.5, lw=0.8, zorder=3)
        pts = runs[runs.system == cond][metric].to_numpy()
        if len(pts) != len(SEEDS):
            raise ValueError(f"Expected {len(SEEDS)} runs for {cond}, got {len(pts)}")
        n_below += int((pts < 0).sum())
        ax.scatter(x + rng.uniform(-width * 0.25, width * 0.25, len(pts)), pts, s=6, color=COLOR_INK,
                   alpha=0.55, linewidths=0, zorder=4)
    if n_below:
        ax.text(0.99, 0.02, f"{n_below} seed values < 0 not shown", transform=ax.transAxes, ha="right",
                fontsize=7, color=COLOR_INK)
    ticks = list(range(len(N_PUBMED))) + ([len(N_PUBMED)] if SEMMED_ONLY in conds else [])
    ax.set_xticks(ticks, [f"PubMed {p}" for p in N_PUBMED] + (["SemMed 450\nonly"] if SEMMED_ONLY in conds else []))
    ax.set_ylim(0, 1)
    ax.set_ylabel(METRIC_LABEL[metric])
    ax.grid(axis="y", color="#e5e5e5", lw=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)


def legend_handles(ax):
    handles, labels_ = ax.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=COLOR_INK, alpha=0.55, marker="o", ms=3, lw=0))
    labels_.append("each seed")
    return handles, labels_


def plot_metric(summary, runs, metric, conds, test, out_dir):
    fig, ax = plt.subplots(figsize=(10, 4.8))
    plot_bars(ax, summary, runs, metric, conds)
    ax.legend(*legend_handles(ax), fontsize=7, frameon=False, ncol=8, loc="lower center",
              bbox_to_anchor=(0.5, 1.0))
    # 論文の図なのでタイトルは付けない(説明はキャプションに書く、2026-11-19)
    fig.tight_layout()
    path = os.path.join(out_dir, f"datasize_{metric}.png")
    fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[Info] Saved {path}")


def star(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def plot_pm450(summary, runs, metric, out_dir):
    """PubMed 450件に固定し、足すSemMedの件数だけを変えた図(2026-11-19、ユーザー依頼)。
    棒 = 平均、誤差棒 = 学習seedのSD、点 = 各seed。棒の上は平均の値。"""
    s = summary[summary.metric == metric].set_index("system")
    conds = [cond_name(450, sm) for sm in N_SEMMED]
    rng = np.random.default_rng(0)   # 点の横ずらし用(見た目だけ)
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    for i, (sm, cond) in enumerate(zip(N_SEMMED, conds)):
        v = s.loc[cond, "point"]
        ax.bar(i, v, width=0.7, color=COLOR_SEMMED[sm], edgecolor="white", linewidth=1, zorder=2)
        ax.errorbar(i, v, yerr=s.loc[cond, "sd_runs"], fmt="none", ecolor=COLOR_INK, capsize=3, lw=1, zorder=3)
        pts = runs[runs.system == cond][metric].to_numpy()
        if len(pts) != len(SEEDS):
            raise ValueError(f"Expected {len(SEEDS)} runs for {cond}, got {len(pts)}")
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(pts)), pts, s=7, color=COLOR_INK, alpha=0.55, linewidths=0,
                   zorder=4)
        top = max(v + s.loc[cond, "sd_runs"], pts.max())
        # 差の数字は図に書かない(表に書く、2026-11-19ユーザー判断)
        ax.text(i, top + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7, color=COLOR_INK)
    ax.set_xticks(range(len(N_SEMMED)), ["0\n(PubMed only)"] + [str(sm) for sm in N_SEMMED[1:]])
    ax.set_xlabel("SemMed sentences added to PubMed 450")
    ax.set_ylim(0, 1)
    ax.set_ylabel(METRIC_LABEL[metric])
    ax.grid(axis="y", color="#e5e5e5", lw=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "svg"):
        path = os.path.join(out_dir, f"pm450_semmed_{metric}.{ext}")
        fig.savefig(path, dpi=600, bbox_inches="tight")
        print(f"[Info] Saved {path}")
    plt.close(fig)


def write_pm450_table(summary, comp, test, out_dir):
    """PubMed 450固定・SemMedの件数ごとの表。平均 ± SD(学習seed)と、SemMedなしとの差 [95% CI](bootstrap、Holm)。"""
    s = summary.set_index(["system", "metric"])
    c = comp[comp.family == "semmed_add:pm450"].set_index(["a", "metric"])
    mets = [("accuracy", "Accuracy"), ("mcc", "MCC")]
    heads = ["SemMed added"] + [x for _, h in mets for x in (h, f"Δ{h} vs 0 [95% CI]")]
    rows = []
    for sm in N_SEMMED:
        cond = cond_name(450, sm)
        row = [str(sm)]
        for k, _ in mets:
            row.append(f"{s.loc[(cond, k), 'point']:.3f} ± {s.loc[(cond, k), 'sd_runs']:.3f}")
            if sm == 0:
                row.append("–")
            else:
                r = c.loc[(cond, k)]
                row.append(f"{r['diff']:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]{'' if r.p_holm >= 0.05 else star(r.p_holm)}")
        rows.append(row)
    caption = (f"Effect of adding SemMed sentences to the 450 PubMed training sentences (R-ENT-CPT, {TEST_NAME[test]} "
               f"test, n=300). Mean $\\pm$ SD over {len(SEEDS)} training seeds; $\\Delta$ vs no SemMed with 95% CI "
               f"from a bootstrap over test items and seeds, Holm-adjusted (* $p<0.05$, ** $p<0.01$, *** $p<0.001$).")
    base = os.path.join(out_dir, "table_pm450_semmed")
    pd.DataFrame(rows, columns=heads).to_csv(base + ".csv", index=False)
    md = [f"<!-- {caption} -->", "| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    tex = ["\\begin{table}[t]", "\\centering", "\\small", f"\\caption{{{caption}}}",
           "\\begin{tabular}{r c c c c}", "\\toprule",
           " & ".join(h.replace("Δ", "$\\Delta$").replace("%", "\\%") for h in heads) + " \\\\", "\\midrule"]
    tex += [" & ".join(x.replace("±", "$\\pm$").replace("–", "--") for x in r) + " \\\\" for r in rows]
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    with open(base + ".md", "w") as fh:
        fh.write("\n".join(md) + "\n")
    with open(base + ".tex", "w") as fh:
        fh.write("\n".join(tex) + "\n")
    print(f"[Info] Saved {base}.csv/.md/.tex")


def plot_class_recall(summary, runs, conds, test, out_dir):
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    for ax, metric in zip(axes, ["tpr", "tnr"]):
        plot_bars(ax, summary, runs, metric, conds)
        ax.set_title(METRIC_LABEL[metric], fontsize=10, color=COLOR_INK)
    # 論文の図なのでタイトルは付けない(説明はキャプションに書く、2026-11-19)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.legend(*legend_handles(axes[0]), fontsize=7, frameon=False, ncol=8, loc="upper center",
               bbox_to_anchor=(0.5, 0.955))
    path = os.path.join(out_dir, "datasize_class_recall.png")
    fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[Info] Saved {path}")


# ============================================================================
#  main
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="0043(学習データの件数を変えたencoder)の解析。")
    parser.add_argument("--allow_partial", action="store_true",
                        help="10 seedが揃った条件だけで解析し、出力先をpartial/にする(途中経過の確認用)。")
    args = parser.parse_args()

    check_conditions_dir()
    complete = [c for c in CONDITIONS if is_complete(c)]
    missing = [c for c in CONDITIONS if c not in complete]
    if missing and not args.allow_partial:
        raise FileNotFoundError(f"Incomplete conditions (use --allow_partial to analyze the rest): {missing}")
    if missing:
        print(f"[Warn] 10 seedが揃っていないので除く条件: {missing}")
    if not complete:
        raise FileNotFoundError("No complete condition")
    root = os.path.join(EXP_OUTPUT_DIR, "partial") if missing else EXP_OUTPUT_DIR

    for cond in complete:
        check_train_ids(cond)
    epochs = collect_epochs(complete)
    labels = a0038.load_labels()
    for test in TESTS:
        out_dir = root if test == "pubmed" else os.path.join(root, "semmed")
        os.makedirs(out_dir, exist_ok=True)
        analyze(labels, test, complete, missing, epochs, out_dir)


def analyze(labels, test, conds, missing, epochs, out_dir):
    y = labels["R"][test]["label"].to_numpy().astype(int)
    systems = {c: load_preds(c, test, y) for c in conds}
    systems.update({f"0037:{td}": load_preds_0037(td, test, y) for td in REF_0037.values()})

    run_rows, by_run = [], {}
    for name, p in systems.items():
        m = a0039.run_metrics(p, y, np.ones((1, len(y))))
        by_run[name] = {k: v[0] for k, v in m.items()}
        for r in range(p.shape[0]):
            run_rows.append(dict(system=name, seed=SEEDS[r], **{k: float(v[0, r]) for k, v in m.items()}))
    runs = pd.DataFrame(run_rows)
    runs.to_csv(os.path.join(out_dir, "metrics_by_run.csv"), index=False)

    point = {name: a0039.point_estimate(p, y) for name, p in systems.items()}
    rng = np.random.default_rng(BOOT_SEED)
    item_idx = rng.integers(0, len(y), size=(N_BOOT, len(y)))
    item_w = np.zeros((N_BOOT, len(y)))
    np.add.at(item_w, (np.repeat(np.arange(N_BOOT), len(y)), item_idx.ravel()), 1.0)
    boot = {name: a0039.bootstrap(p, y, item_w, rng) for name, p in systems.items()}

    ep = epochs.groupby("condition")[["best_epoch", "stop_epoch"]].mean()
    sum_rows = []
    for name, p in systems.items():
        n_pm, n_sm = CONDITIONS.get(name, (np.nan, np.nan))
        for metric in METRICS:
            sum_rows.append(dict(system=name, n_pubmed=n_pm, n_semmed=n_sm, n_runs=p.shape[0], metric=metric,
                                 point=point[name][metric], sd_runs=float(np.std(by_run[name][metric], ddof=1)),
                                 ci_lo=float(np.percentile(boot[name][metric], 2.5)),
                                 ci_hi=float(np.percentile(boot[name][metric], 97.5)),
                                 mean_best_epoch=ep.loc[name, "best_epoch"] if name in ep.index else np.nan,
                                 mean_stop_epoch=ep.loc[name, "stop_epoch"] if name in ep.index else np.nan))
    summary = pd.DataFrame(sum_rows)
    summary.to_csv(os.path.join(out_dir, "summary_bootstrap.csv"), index=False)

    comp, skipped = [], []
    for fam, a, b in comparison_pairs():
        if a in systems and b in systems:
            comp += a0039.compare(fam, a, b, point, boot)
        else:
            skipped.append(f"{fam}: {a} - {b}")
    comp = pd.DataFrame(comp)
    comp["p_holm"] = np.nan
    for _, idx in comp.groupby(["family", "metric"]).groups.items():
        comp.loc[idx, "p_holm"] = a0029.holm(comp.loc[idx, "p"])
    comp.to_csv(os.path.join(out_dir, "comparisons_bootstrap.csv"), index=False)

    report_path = os.path.join(out_dir, "report.txt")
    with open(report_path, "w") as fh, contextlib.redirect_stdout(a0029._Tee(sys.__stdout__, fh)):
        print(f"{TEST_NAME[test]} test n={len(y)} (陽性 {int(y.sum())}), R-ENT-CPT x 学習seed {len(SEEDS)}, "
              f"bootstrap B={N_BOOT} (seed {BOOT_SEED})、項目はpaired、学習seedも復元抽出")
        if missing:
            print(f"[途中経過] 除いた条件: {missing}")
            print(f"[途中経過] 飛ばした比較: {skipped}")
        print()
        print("=" * 100)
        print("  点推定 [bootstrapの95%CI](SD = 学習seedのSD)、best/stop = dev loss最小・止まったepochの平均")
        print("=" * 100)
        print(f"  {'system':16s}" + "".join(f"{METRIC_LABEL[m][:14]:>30s}" for m in METRICS) + f"{'best':>7s}{'stop':>6s}")
        for name in systems:
            s = summary[summary.system == name].set_index("metric")
            print(f"  {name:16s}" + "".join(
                f"{s.loc[m, 'point']:>8.3f}±{s.loc[m, 'sd_runs']:.3f} [{s.loc[m, 'ci_lo']:.3f},{s.loc[m, 'ci_hi']:.3f}]"
                for m in METRICS) + f"{s['mean_best_epoch'].iloc[0]:>7.1f}{s['mean_stop_epoch'].iloc[0]:>6.1f}")
        print()
        for (fam, metric), sub in comp.groupby(["family", "metric"], sort=False):
            print("=" * 100)
            print(f"  {fam} / {metric}(差 = a - b、paired bootstrap、Holm over {len(sub)})")
            print("=" * 100)
            for r in sub.itertuples():
                print(f"  {r.a:16s} - {r.b:20s}{r.diff:>+8.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]"
                      f"  p={r.p:.4f} holm={r.p_holm:.4f} {a0029.stars(r.p_holm)}")
            print()
    print(f"[Info] Saved {report_path}")

    for metric in BAR_METRICS:
        plot_metric(summary, runs, metric, conds, test, out_dir)
    plot_class_recall(summary, runs, conds, test, out_dir)
    if all(cond_name(450, sm) in conds for sm in N_SEMMED):
        for metric in ("accuracy", "mcc"):
            plot_pm450(summary, runs, metric, out_dir)
        write_pm450_table(summary, comp, test, out_dir)


if __name__ == "__main__":
    main()
