"""Robustness of the system comparison across three PubMed splits (22, 24, 42; LoRA not included).

    uv run python scripts/17_analyze_resplit.py [--splits 22 24 42]

Reads the encoder runs of each split (outputs/encoder/split{22,24,42}/...; scripts/04 with --split_seed), the
zero-shot LLMs (scripts/05) and the first API run (scripts/07, --rep 0). Writes outputs/analysis/resplit/.

  1. Per split (split{S}/): the same metrics, bootstrap (B=10000, seed 0), comparisons and figures as
     scripts/16.
  2. Comparisons (Holm per family): the best encoder either selected on the split's own test set
     (best_selected) or fixed to the configuration selected on split 22 (best_fixed); the top open LLMs are fixed
     to the split-22 ranking.
  3. Pooled estimate over the three splits: mean over splits; the bootstrap resamples the 800 PubMed sentences
     and every split's test set shares those weights (the test sets overlap by about 110 sentences).
  4. Encoder-only analysis per split (ANOVA, contrasts, training-data comparison) and across splits.

@Author: Mei Yoshikawa
"""
import os
import sys
import argparse
import contextlib
import itertools
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ccbert.analysis import common
from ccbert.analysis import encoders
from ccbert.analysis import inputs
from ccbert.analysis import systems as system_cmp

EXP_OUTPUT_DIR = str(inputs.ANALYSIS_DIR / "resplit")
SPLITS = [22, 24, 42]
REF_SPLIT = 22
TEST_SIZE = 300
POOL_BOOT_SEED = 1
# Splits are replicates of the same setup, so they use shades of a single brown that clash neither with the system
# family hues (blue, green, yellow-orange, grey) nor with the TPR/TNR colours (purple, rose) of the main comparison.
# Split 22, used in the main text, is the darkest
SPLIT_COLORS = {22: "#6B4C35", 24: "#A0785A", 42: "#D8C3A5"}

METRICS, METRIC_LABEL, BAR_METRICS = system_cmp.METRICS, system_cmp.METRIC_LABEL, system_cmp.BAR_METRICS
TRAIN_DATA, TRAIN_LABEL, MODELS, SEEDS = system_cmp.TRAIN_DATA, system_cmp.TRAIN_LABEL, system_cmp.MODELS, system_cmp.SEEDS
DEC_NAMES = [m for m, _ in system_cmp.DECODER_MODELS]
API_CONDITIONS = system_cmp.API_CONDITIONS
SELECT = system_cmp.BEST_SELECT_METRIC
ENC_METRICS = encoders.METRICS   # metrics of the encoder-only ANOVA (accuracy, mcc, f1; same as the encoder analysis)
# Position of each factor in the configuration name (strategy-method-pretrain). Bootstrap factor comparisons are
# (factor, a, b) with diff = a - b
FACTOR_INDEX = {"strategy": 0, "method": 1, "pretrain": 2}
FACTOR_LEVELS = {"strategy": encoders.STRATEGIES, "method": encoders.METHODS, "pretrain": encoders.PRETRAINS}
FACTOR_PAIRS = [("method", "ENT", "CLS"), ("method", "HYB", "CLS"), ("method", "HYB", "ENT"),
                ("strategy", "B", "R"), ("pretrain", "CPT", "base")]


# ============================================================================
#  1. Loading
# ============================================================================
def load_split_labels(split):
    """PubMed test set of the split (R and B formats).
    Both formats must have the same ids and labels in the same order."""
    labels = {strategy: inputs.test_set("pubmed", strategy, split) for strategy in encoders.STRATEGIES}
    if not (labels["R"]["id"].equals(labels["B"]["id"]) and labels["R"]["label"].equals(labels["B"]["label"])):
        raise ValueError(f"R/B test files differ in id or label order (split{split})")
    return labels


def load_encoder_preds(split, labels):
    """{"enc:<train_data>:<config>": (10 x 300) predictions}.
    Checks that the labels in the prediction files match the test."""
    preds = {}
    for td in TRAIN_DATA:
        for model in MODELS:
            y = labels[model.split("-")[0]]["label"].to_numpy().astype(int)
            runs = [inputs.read_pred(inputs.encoder_run_dir(split, td, model, seed), "pubmed", y) for seed in SEEDS]
            preds[f"enc:{td}:{model}"] = np.vstack(runs)
    return preds


def load_api_preds(test_df):
    """{"api:<condition>": (1 x 300) predictions} and parse counts. Only the first API run (--rep 0) is used.
    The split's test rows are taken by id from the results on all 800 PubMed sentences."""
    y = test_df["label"].to_numpy().astype(int)
    preds, parse_rows = {}, []
    for cond in API_CONDITIONS:
        res = system_cmp.read_api(cond, "pubmed", 0, test_df)
        pred = inputs.parse_outputs(res)
        bad = pred == -1
        pred[bad] = 1 - y[bad]   # unparsable answers count as wrong
        parse_rows.append(dict(model=f"api:{cond}", thinking=None, gen_seed=0, n=len(y), n_unparsed=int(bad.sum())))
        preds[f"api:{cond}"] = pred[None, :]
    return preds, pd.DataFrame(parse_rows)


def load_split(split):
    labels = load_split_labels(split)
    test_df = labels["R"]
    systems = load_encoder_preds(split, labels)
    dec_preds, parse = system_cmp.load_decoder_preds(test_df)
    systems.update({f"dec:{m}": p for m, p in dec_preds.items()})
    api_preds, api_parse = load_api_preds(test_df)
    systems.update(api_preds)
    return test_df, systems, pd.concat([parse, api_parse], ignore_index=True)


# ============================================================================
#  2. Metrics and comparisons
# ============================================================================
def best_configs(point):
    return {td: max(MODELS, key=lambda m: point[f"enc:{td}:{m}"][SELECT]) for td in TRAIN_DATA}


def add_derived(point, boot, best_selected, best_fixed):
    """Add the mean of the 12 configurations, the configuration mean per factor level
    (enc:<train_data>:<factor>=<level>) and aliases for the best encoder
    (enc:<train_data>:best_selected / best_fixed)."""
    for td in TRAIN_DATA:
        names = [f"enc:{td}:{m}" for m in MODELS]
        point[f"enc:{td}:mean12"] = {k: float(np.mean([point[n][k] for n in names])) for k in METRICS}
        boot[f"enc:{td}:mean12"] = {k: np.mean([boot[n][k] for n in names], axis=0) for k in METRICS}
        for factor, idx in FACTOR_INDEX.items():
            for level in FACTOR_LEVELS[factor]:
                sub = [f"enc:{td}:{m}" for m in MODELS if m.split("-")[idx] == level]
                if len(sub) != len(MODELS) // len(FACTOR_LEVELS[factor]):
                    raise ValueError(f"Unexpected number of configs for {factor}={level}: {sub}")
                point[f"enc:{td}:{factor}={level}"] = {k: float(np.mean([point[n][k] for n in sub])) for k in METRICS}
                boot[f"enc:{td}:{factor}={level}"] = {k: np.mean([boot[n][k] for n in sub], axis=0) for k in METRICS}
        for mode, best in (("selected", best_selected), ("fixed", best_fixed)):
            point[f"enc:{td}:best_{mode}"] = point[f"enc:{td}:{best[td]}"]
            boot[f"enc:{td}:best_{mode}"] = boot[f"enc:{td}:{best[td]}"]


def make_comparisons(point, boot, ref):
    """ref holds the comparison partners fixed on split 22 (dec_order: open-LLM ranking). Holm per family and metric."""
    comp = []
    for mode in ("selected", "fixed"):
        for td in TRAIN_DATA:
            for m in DEC_NAMES:
                comp += system_cmp.compare(f"encoder_vs_decoder:{td}:{mode}", f"enc:{td}:best_{mode}", f"dec:{m}", point, boot)
        for td in TRAIN_DATA:
            for c in API_CONDITIONS:
                comp += system_cmp.compare(f"encoder_vs_api:{td}:{mode}", f"enc:{td}:best_{mode}", f"api:{c}", point, boot)
        comp += system_cmp.compare(f"train_data_best:{mode}", f"enc:pubmed_semmed:best_{mode}",
                              f"enc:pubmed:best_{mode}", point, boot)
    comp += system_cmp.compare("train_data_mean12", "enc:pubmed_semmed:mean12", "enc:pubmed:mean12", point, boot)
    for model in MODELS:
        comp += system_cmp.compare("train_data", f"enc:pubmed_semmed:{model}", f"enc:pubmed:{model}", point, boot)
    for a, b in itertools.combinations(ref["dec_order"][:system_cmp.N_TOP_DECODERS], 2):
        comp += system_cmp.compare("decoder_top", f"dec:{a}", f"dec:{b}", point, boot)
    for c in API_CONDITIONS:
        comp += system_cmp.compare("open_best_vs_api", f"dec:{ref['dec_order'][0]}", f"api:{c}", point, boot)
    for td in TRAIN_DATA:
        for factor, a, b in FACTOR_PAIRS:
            comp += system_cmp.compare(f"encoder_factor:{td}", f"enc:{td}:{factor}={a}", f"enc:{td}:{factor}={b}",
                                  point, boot)
    comp = pd.DataFrame(comp)
    comp["p_holm"] = np.nan
    for _, idx in comp.groupby(["family", "metric"]).groups.items():
        comp.loc[idx, "p_holm"] = common.holm(comp.loc[idx, "p"])
    return comp


def item_weights_from_idx(idx, n_items):
    w = np.zeros((idx.shape[0], n_items))
    np.add.at(w, (np.repeat(np.arange(idx.shape[0]), idx.shape[1]), idx.ravel()), 1.0)
    return w


def print_comparisons(comp):
    for (fam, metric), sub in comp.groupby(["family", "metric"], sort=False):
        print("=" * 100)
        print(f"  {fam} / {metric}(diff = a - b, paired bootstrap, Holm over {len(sub)})")
        print("=" * 100)
        for r in sub.itertuples():
            print(f"  {r.a:45s} - {r.b:45s}{r.diff:>+8.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]"
                  f"  p={r.p:.4f} holm={r.p_holm:.4f} {common.stars(r.p_holm)}")
        print()


# ============================================================================
#  3. Per-split analysis
# ============================================================================
def analyze_split(split, ref):
    """If ref is None, this is split 22 (the reference): build ref from its own results and return it."""
    out_dir = os.path.join(EXP_OUTPUT_DIR, f"split{split}")
    os.makedirs(out_dir, exist_ok=True)
    test_df, systems, parse = load_split(split)
    y = test_df["label"].to_numpy().astype(int)
    parse.to_csv(os.path.join(out_dir, "decoder_parse_summary.csv"), index=False)

    run_rows, by_run = [], {}
    for name, p in systems.items():
        m = system_cmp.run_metrics(p, y, np.ones((1, len(y))))
        by_run[name] = {k: v[0] for k, v in m.items()}
        for r in range(p.shape[0]):
            run_rows.append(dict(system=name, run=r, **{k: float(v[0, r]) for k, v in m.items()}))
    pd.DataFrame(run_rows).to_csv(os.path.join(out_dir, "metrics_by_run.csv"), index=False)

    # Same procedure and random-number consumption order as the main comparison (encoder → decoder → API)
    point = {name: system_cmp.point_estimate(p, y) for name, p in systems.items()}
    rng = np.random.default_rng(system_cmp.BOOT_SEED)
    item_w = item_weights_from_idx(rng.integers(0, len(y), size=(system_cmp.N_BOOT, len(y))), len(y))
    boot = {name: system_cmp.bootstrap(p, y, item_w, rng) for name, p in systems.items()}

    summary = pd.DataFrame([
        dict(system=name, n_runs=p.shape[0], metric=metric, point=point[name][metric],
             sd_runs=float(np.std(by_run[name][metric], ddof=1)) if p.shape[0] > 1 else np.nan,
             ci_lo=float(np.percentile(boot[name][metric], 2.5)),
             ci_hi=float(np.percentile(boot[name][metric], 97.5)))
        for name, p in systems.items() for metric in METRICS])
    summary.to_csv(os.path.join(out_dir, "summary_bootstrap.csv"), index=False)

    best = best_configs(point)
    dec_order = sorted(DEC_NAMES, key=lambda m: -point[f"dec:{m}"][SELECT])
    api_order = sorted(API_CONDITIONS, key=lambda c: -point[f"api:{c}"][SELECT])
    if ref is None:
        if split != REF_SPLIT:
            raise ValueError(f"The reference must come from split{REF_SPLIT}")
        ref = dict(best=best, dec_order=dec_order, api_order=api_order)
    add_derived(point, boot, best, ref["best"])
    comp = make_comparisons(point, boot, ref)
    comp.to_csv(os.path.join(out_dir, "comparisons_bootstrap.csv"), index=False)

    report_path = os.path.join(out_dir, "report.txt")
    with open(report_path, "w") as fh, contextlib.redirect_stdout(common._Tee(sys.__stdout__, fh)):
        print(f"split{split} PubMed test n={len(y)} (positive {int(y.sum())}), bootstrap B={system_cmp.N_BOOT} "
              f"(seed {system_cmp.BOOT_SEED}), items paired; runs are also resampled for multi-run systems")
        print(f"Best encoder configuration (selected by {SELECT} on this split's test set, best_selected): {best}")
        print(f"Fixed encoder configuration (selected on split{REF_SPLIT}, best_fixed): {ref['best']}")
        print(f"Open-LLM ranking (this split): {dec_order[:system_cmp.N_TOP_DECODERS]}")
        print(f"Comparison partners (fixed by the split{REF_SPLIT} ranking): top 3 "
              f"{ref['dec_order'][:system_cmp.N_TOP_DECODERS]}, best {ref['dec_order'][0]}\n")
        print("[Unparsable decoder/API answers (counted as wrong)]")
        for r in parse[parse.n_unparsed > 0].itertuples():
            print(f"  {r.model} gen_seed={r.gen_seed}: {r.n_unparsed}")
        print()
        print("=" * 100)
        print("  Point estimate [bootstrap 95% CI]")
        print("=" * 100)
        order = ([f"enc:{td}:{m}" for td in TRAIN_DATA for m in MODELS]
                 + [f"dec:{m}" for m in dec_order] + [f"api:{c}" for c in api_order])
        print(f"  {'system':52s}{'runs':>5s}" + "".join(f"{METRIC_LABEL[m]:>26s}" for m in METRICS))
        for name in order:
            s = summary[summary.system == name].set_index("metric")
            print(f"  {name:52s}{int(s['n_runs'].iloc[0]):>5d}" + "".join(
                f"{s.loc[m, 'point']:>10.3f} [{s.loc[m, 'ci_lo']:.3f}, {s.loc[m, 'ci_hi']:.3f}]" for m in METRICS))
        print()
        print_comparisons(comp)
    print(f"[Info] Saved {report_path}")

    # Figures use the main-comparison plotting functions (without LoRA). The best encoder and the ordering come from
    # this split's results. Per-run values are overlaid as points
    by_run = {name: {k: v[0] for k, v in system_cmp.run_metrics(p, y, np.ones((1, len(y)))).items()}
              for name, p in systems.items()}
    for metric in BAR_METRICS:
        system_cmp.plot_best_vs_decoder(summary, best, dec_order, [*api_order], metric, "pubmed", out_dir, False, by_run)
    system_cmp.plot_class_recall(summary, best, dec_order, api_order, "pubmed", out_dir, False, by_run)
    system_cmp.plot_abstract(summary, best, dec_order, api_order, "pubmed", out_dir, None, by_run)
    enc = analyze_encoder(split, out_dir, systems, y)
    return ref, dict(test_df=test_df, systems=systems, summary=summary.assign(split=split), comp=comp,
                     best=best, point=point, enc=enc)


# ============================================================================
#  4. Pooled estimate over the three splits
# ============================================================================
def pooled_bootstrap(results, ref):
    """Resample the 800 PubMed sentences; every split's test set shares those weights. Runs are resampled per split.
    Returns the mean over the three splits."""
    full_ids = inputs.full_pubmed()["id"]
    pos = pd.Series(np.arange(len(full_ids)), index=full_ids)
    rng = np.random.default_rng(POOL_BOOT_SEED)
    w800 = item_weights_from_idx(rng.integers(0, len(full_ids), size=(system_cmp.N_BOOT, len(full_ids))), len(full_ids))
    points, boots = [], []
    for res in results.values():
        y = res["test_df"]["label"].to_numpy().astype(int)
        item_w = w800[:, pos.loc[res["test_df"]["id"]].to_numpy()]
        point = {name: system_cmp.point_estimate(p, y) for name, p in res["systems"].items()}
        boot = {name: system_cmp.bootstrap(p, y, item_w, rng) for name, p in res["systems"].items()}
        add_derived(point, boot, res["best"], ref["best"])
        points.append(point)
        boots.append(boot)
    point = {n: {k: float(np.mean([p[n][k] for p in points])) for k in METRICS} for n in points[0]}
    boot = {n: {k: np.mean([b[n][k] for b in boots], axis=0) for k in METRICS} for n in boots[0]}
    return point, boot


def plot_splits(by_split, pooled, ref, metric, splits):
    """Bars of each split's value per system (encoder fixed to the configuration selected on split 22).
    The numbers on top are the means over the three splits."""
    dec_order = sorted(DEC_NAMES, key=lambda m: -pooled.loc[(f"dec:{m}", SELECT), "point"])
    api_order = sorted(API_CONDITIONS, key=lambda c: -pooled.loc[(f"api:{c}", SELECT), "point"])
    names = ([f"enc:{td}:{ref['best'][td]}" for td in TRAIN_DATA] + [f"dec:{m}" for m in dec_order]
             + [f"api:{c}" for c in api_order])
    labels = ([f"{ref['best'][td]}\n({TRAIN_LABEL[td]})" for td in TRAIN_DATA]
              + [m.split("_", 1)[1] for m in dec_order] + api_order)
    x = np.arange(len(names))
    w = 0.8 / len(splits)
    fig, ax = plt.subplots(figsize=(15, 4.8))
    for i, split in enumerate(splits):
        v = by_split[(by_split.split == split) & (by_split.metric == metric)].set_index("system").loc[names, "point"]
        ax.bar(x + (i - (len(splits) - 1) / 2) * w, v, width=w, color=SPLIT_COLORS[split],
               edgecolor="white", linewidth=0.5, label=f"split {split}" + (" (current)" if split == REF_SPLIT else ""),
               zorder=2)
    for i, name in enumerate(names):
        top = by_split[(by_split.system == name) & (by_split.metric == metric)]["point"].max()
        ax.text(i, top + 0.015, f"{pooled.loc[(name, metric), 'point']:.3f}", ha="center", fontsize=7,
                color=system_cmp.COLOR_INK)
    for b in (len(TRAIN_DATA), len(TRAIN_DATA) + len(dec_order)):
        ax.axvline(b - 0.5, color=system_cmp.COLOR_INK, lw=0.8)
    # Fix the left/right margins to the bar width (automatic limits leave a gap on the left)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylim(0, 1)
    ax.set_ylabel(METRIC_LABEL[metric])
    ax.set_xticks(x, labels, rotation=60, ha="right", fontsize=8)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False, ncol=len(splits), loc="lower center", bbox_to_anchor=(0.5, 1.0))
    # No title: this is a paper figure, so the description goes in the caption
    fig.tight_layout()
    path = os.path.join(EXP_OUTPUT_DIR, f"splits_{metric}.png")
    fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[Info] Saved {path}")


def write_split_tables(by_split, splits):
    """Per metric, a table with rows = systems and columns = splits (mean ± SD over runs);
    same numbers as the splits_* / encoder_splits_* figures."""
    s = by_split.set_index(["system", "metric", "split"])
    systems = list(dict.fromkeys(by_split["system"]))   # order of the summary (encoder → decoder → API)
    for metric in system_cmp.TABLE_METRICS:
        rows = []
        for name in systems:
            n_runs = {sp: int(s.loc[(name, metric, sp), "n_runs"]) for sp in splits}
            if len(set(n_runs.values())) != 1:
                raise ValueError(f"{name}: run counts differ between splits: {n_runs}")
            group, label = system_cmp.system_label(name)
            n = n_runs[splits[0]]
            rows.append(dict(group=group, name=label, n_runs=n,
                             **{f"split{sp}": system_cmp.fmt_mean_sd(s.loc[(name, metric, sp), "point"],
                                                                s.loc[(name, metric, sp), "sd_runs"], n)
                                for sp in splits}))
        system_cmp.write_table(rows, [(f"split{sp}", f"Split {sp}") for sp in splits],
                          os.path.join(EXP_OUTPUT_DIR, f"table_by_split_{metric}"),
                          f"{system_cmp.TABLE_METRIC_HEAD[metric]} on PubMed test (n=300) of each split. "
                          f"Mean $\\pm$ SD over runs; single-run systems show the value only.")


def summarize_pooled(results, ref, splits):
    by_split = pd.concat([r["summary"] for r in results.values()], ignore_index=True)
    by_split.to_csv(os.path.join(EXP_OUTPUT_DIR, "summary_by_split.csv"), index=False)
    write_split_tables(by_split, splits)
    point, boot = pooled_bootstrap(results, ref)
    systems = list(results[REF_SPLIT]["systems"])
    pooled = pd.DataFrame([dict(system=n, metric=k, point=point[n][k],
                                ci_lo=float(np.percentile(boot[n][k], 2.5)),
                                ci_hi=float(np.percentile(boot[n][k], 97.5)))
                           for n in systems for k in METRICS])
    wide = by_split.pivot_table(index=["system", "metric"], columns="split", values="point")
    wide.columns = [f"point_split{s}" for s in wide.columns]
    pooled = pooled.merge(wide.reset_index(), on=["system", "metric"])
    pooled.to_csv(os.path.join(EXP_OUTPUT_DIR, "pooled_summary.csv"), index=False)

    comp = make_comparisons(point, boot, ref)
    key = ["family", "a", "b", "metric"]
    cons = comp.rename(columns={c: f"{c}_pooled" for c in ("diff", "ci_lo", "ci_hi", "p", "p_holm")})
    for split in splits:
        c = results[split]["comp"][key + ["diff", "p_holm"]]
        cons = cons.merge(c.rename(columns={"diff": f"diff_split{split}", "p_holm": f"p_holm_split{split}"}),
                          on=key, how="left", validate="one_to_one")
    diffs = cons[[f"diff_split{s}" for s in splits]].to_numpy()
    cons["same_sign"] = (np.sign(diffs) == np.sign(cons["diff_pooled"].to_numpy())[:, None]).all(axis=1)
    cons["n_sig_splits"] = (cons[[f"p_holm_split{s}" for s in splits]] < 0.05).sum(axis=1)
    cons.to_csv(os.path.join(EXP_OUTPUT_DIR, "consistency.csv"), index=False)

    report_path = os.path.join(EXP_OUTPUT_DIR, "report.txt")
    pooled_i = pooled.set_index(["system", "metric"])
    with open(report_path, "w") as fh, contextlib.redirect_stdout(common._Tee(sys.__stdout__, fh)):
        print(f"PubMed test (300 sentences) of three splits (split {splits}). Pooled estimate = mean over splits; the "
              f"bootstrap resamples the 800 PubMed sentences and every split's test set shares the weights "
              f"(B={system_cmp.N_BOOT}, seed {POOL_BOOT_SEED})")
        print(f"Fixed encoder configuration (selected on split{REF_SPLIT}): {ref['best']}")
        for split in splits:
            print(f"  Best selected on split{split}: {results[split]['best']}")
        print()
        print("=" * 100)
        print("  Accuracy: point estimate per split and mean over the three splits [95% CI]")
        print("=" * 100)
        order = ([f"enc:{td}:{m}" for td in TRAIN_DATA for m in MODELS] + [f"dec:{m}" for m in DEC_NAMES]
                 + [f"api:{c}" for c in API_CONDITIONS])
        print(f"  {'system':45s}" + "".join(f"{f'split{s}':>10s}" for s in splits) + "   mean [95%CI]")
        for name in order:
            r = pooled_i.loc[(name, "accuracy")]
            print(f"  {name:45s}" + "".join(f"{r[f'point_split{s}']:>10.3f}" for s in splits)
                  + f"   {r['point']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]")
        print()
        print("=" * 100)
        print("  Replication of comparisons (Accuracy): diff per split (Holm-adjusted p) and pooled diff")
        print("=" * 100)
        for fam, sub in cons[cons.metric == "accuracy"].groupby("family", sort=False):
            print(f"  [{fam}]")
            for r in sub.itertuples():
                per = "  ".join(f"{getattr(r, f'diff_split{s}'):+.3f}({getattr(r, f'p_holm_split{s}'):.3f})"
                                for s in splits)
                print(f"    {r.a:38s} - {r.b:38s} {per}  | pooled {r.diff_pooled:+.3f} "
                      f"[{r.ci_lo_pooled:+.3f}, {r.ci_hi_pooled:+.3f}] holm={r.p_holm_pooled:.4f} "
                      f"{common.stars(r.p_holm_pooled)}{'' if r.same_sign else '  (sign differs across splits)'}")
            print()
        print("(Pooled comparisons, all metrics)")
        print_comparisons(comp)
    print(f"[Info] Saved {report_path}")

    for metric in BAR_METRICS:
        plot_splits(by_split, pooled_i, ref, metric, splits)


# ============================================================================
#  5. Encoder-only analysis (the configuration analysis of the encoder analysis, per split)
# ============================================================================
def encoder_runs(split, systems, y):
    """Per-run encoder metrics (same columns as the encoder analysis) and epochs from training_log.csv.
    Predictions were already checked against the saved values when loaded."""
    rows, epoch_rows = [], []
    for td in TRAIN_DATA:
        for model in MODELS:
            strategy, method, pretrain = model.split("-")
            for seed, p in zip(SEEDS, systems[f"enc:{td}:{model}"], strict=True):
                run_dir = inputs.encoder_run_dir(split, td, model, seed)
                ep = encoders.read_epochs(run_dir, encoders.N_TRAIN[td])
                epoch_rows.append(dict(train_data=td, model=model, seed=seed, **ep))
                rows.append(dict(train_data=td, model=model, strategy=strategy, method=method, pretrain=pretrain,
                                 seed=seed, test="pubmed", n=len(y), **encoders.metrics(y, p)))
    return pd.DataFrame(rows), pd.DataFrame(epoch_rows)


def plot_encoder_all_models(df, summary, metric, split, out_dir):
    """For each of the 12 configurations, one bar per training set (mean, error bar = SD) plus one point per seed
    (the PubMed test row of the encoder analysis all_models figure)."""
    rng = np.random.default_rng(0)   # horizontal jitter for the points (cosmetic only)
    width = 0.38
    x = np.arange(len(MODELS))
    fig, ax = plt.subplots(figsize=(12, 4.5))
    n_below = 0
    for k, td in enumerate(TRAIN_DATA):
        s = summary[(summary.metric == metric) & (summary.train_data == td)].set_index("model").loc[MODELS]
        xs = x + (k - 0.5) * width
        ax.bar(xs, s["mean"], width=width, color=encoders.COLOR_TRAIN[td], edgecolor="white", linewidth=1.5,
               zorder=2, label=f"{TRAIN_LABEL[td]} (mean ± SD)")
        ax.errorbar(xs, s["mean"], yerr=s["sd"], fmt="none", ecolor=system_cmp.COLOR_INK, capsize=2, lw=1, zorder=3)
        for i, model in enumerate(MODELS):
            pts = df[(df.train_data == td) & (df.model == model)][metric].to_numpy()
            n_below += int((pts < 0).sum())
            ax.scatter(xs[i] + rng.uniform(-0.1, 0.1, len(pts)), pts, s=8, color=system_cmp.COLOR_INK, alpha=0.6,
                       linewidths=0, zorder=4)
    if n_below:
        ax.text(0.99, 0.02, f"{n_below} seed values < 0 not shown", transform=ax.transAxes, ha="right",
                fontsize=8, color=system_cmp.COLOR_INK)
    ax.axvline(len(MODELS) / 2 - 0.5, color=system_cmp.COLOR_INK, lw=0.8)
    ax.set_ylim(0, 1)
    ax.set_ylabel(METRIC_LABEL[metric])
    ax.set_xticks(x, MODELS, rotation=60, ha="right", fontsize=8)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    handles, lbls = ax.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=system_cmp.COLOR_INK, alpha=0.6, marker="o", lw=0))
    lbls.append("each seed")
    ax.legend(handles, lbls, fontsize=8, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    # No title: this is a paper figure, so the description goes in the caption
    fig.tight_layout()
    path = os.path.join(out_dir, f"encoder_all_models_{metric}.png")
    fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[Info] Saved {path}")


def analyze_encoder(split, out_dir, systems, y):
    """Run the ANOVA, contrasts and training-data comparison of the encoder analysis on this split's PubMed test."""
    df, epochs = encoder_runs(split, systems, y)
    summary = encoders.summarize(df)
    df.to_csv(os.path.join(out_dir, "encoder_metrics_raw.csv"), index=False)
    epochs.to_csv(os.path.join(out_dir, "encoder_epochs_raw.csv"), index=False)
    summary.to_csv(os.path.join(out_dir, "encoder_summary_by_config.csv"), index=False)
    aov_all, con_all, comp_all, aov2_all = [], [], [], []
    report_path = os.path.join(out_dir, "encoder_statistical_report.txt")
    with open(report_path, "w") as fh, contextlib.redirect_stdout(common._Tee(sys.__stdout__, fh)):
        print(f"split{split} PubMed test n={len(y)}, encoder 12 configurations x 2 training sets x "
              f"{len(SEEDS)} training seeds (same analysis as the encoder analysis; error reflects "
              f"training-seed variation only, not test items)\n")
        encoders.report_overview(summary, epochs)
        for metric in ENC_METRICS:
            comp = common.compare_train_data(df, metric)
            aov2, df_res2 = common.anova_train_data(df, metric)
            encoders.report_train_data("pubmed", metric, summary, comp, aov2, df_res2)
            comp_all.append(comp.assign(metric=metric))
            aov2_all.append(aov2.assign(metric=metric))
            for td in TRAIN_DATA:
                sub = df[df.train_data == td]
                aov, mse, df_res = common.anova(sub, metric)
                con = common.contrasts(sub, metric, mse, df_res)
                encoders.report_anova(f"{TRAIN_LABEL[td]} / split{split} PubMed test (n={len(y)})", metric,
                                   aov, con, mse, df_res, len(SEEDS))
                aov_all.append(aov.assign(metric=metric, train_data=td))
                con_all.append(con.assign(metric=metric, train_data=td))
    print(f"[Info] Saved {report_path}")
    res = dict(aov=pd.concat(aov_all, ignore_index=True), con=pd.concat(con_all, ignore_index=True),
               comp=pd.concat(comp_all, ignore_index=True), aov2=pd.concat(aov2_all, ignore_index=True),
               summary=summary)
    for key, name in (("aov", "anova"), ("con", "contrasts"), ("comp", "train_data_comparison"),
                      ("aov2", "train_data_anova")):
        res[key].to_csv(os.path.join(out_dir, f"encoder_{name}.csv"), index=False)
    for metric in ENC_METRICS:
        plot_encoder_all_models(df, summary, metric, split, out_dir)
    return res


def plot_encoder_splits(results, metric, splits):
    """Rows = training data. For each of the 12 configurations, one bar per split (mean of 10 seeds, error bar = SD)."""
    width = 0.8 / len(splits)
    x = np.arange(len(MODELS))
    fig, axes = plt.subplots(len(TRAIN_DATA), 1, figsize=(12, 7), sharex=True)
    for ax, td in zip(axes, TRAIN_DATA):
        for i, split in enumerate(splits):
            s = results[split]["enc"]["summary"]
            s = s[(s.metric == metric) & (s.train_data == td)].set_index("model").loc[MODELS]
            xs = x + (i - (len(splits) - 1) / 2) * width
            ax.bar(xs, s["mean"], width=width, color=SPLIT_COLORS[split], edgecolor="white", linewidth=0.5,
                   zorder=2, label=f"split {split}" + (" (current)" if split == REF_SPLIT else ""))
            ax.errorbar(xs, s["mean"], yerr=s["sd"], fmt="none", ecolor=system_cmp.COLOR_INK, capsize=1.5, lw=0.8,
                        zorder=3)
        ax.axvline(len(MODELS) / 2 - 0.5, color=system_cmp.COLOR_INK, lw=0.8)
        ax.set_ylim(0, 1)
        ax.set_ylabel(METRIC_LABEL[metric])
        ax.set_title(TRAIN_LABEL[td], fontsize=10, color=system_cmp.COLOR_INK)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xticks(x, MODELS, rotation=60, ha="right", fontsize=8)
    axes[0].legend(fontsize=8, frameon=False, ncol=len(splits), loc="lower center", bbox_to_anchor=(0.5, 1.08))
    # No title: this is a paper figure, so the description goes in the caption
    fig.tight_layout()
    path = os.path.join(EXP_OUTPUT_DIR, f"encoder_splits_{metric}.png")
    fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[Info] Saved {path}")


def summarize_encoder_splits(results, splits):
    """Put the per-split contrasts (ANOVA-based) and training-data comparisons (Welch) side by side.
    Uses only the analysed splits."""
    os.makedirs(EXP_OUTPUT_DIR, exist_ok=True)
    tables = {}
    for kind, key, cols in (("contrasts", "con", ["metric", "train_data", "family", "contrast"]),
                            ("train_data", "comp", ["metric", "comparison", "model"])):
        wide = None
        for split in splits:
            t = results[split]["enc"][key][cols + ["diff", "p_holm"]].rename(
                columns={"diff": f"diff_split{split}", "p_holm": f"p_holm_split{split}"})
            wide = t if wide is None else wide.merge(t, on=cols, how="outer", validate="one_to_one")
        if wide.isna().any().any():
            raise ValueError(f"Encoder {kind} rows differ between splits")
        diffs = wide[[f"diff_split{s}" for s in splits]].to_numpy()
        wide["same_sign"] = (np.sign(diffs) == np.sign(diffs[:, :1])).all(axis=1)
        wide["n_sig_splits"] = (wide[[f"p_holm_split{s}" for s in splits]] < 0.05).sum(axis=1)
        wide.to_csv(os.path.join(EXP_OUTPUT_DIR, f"encoder_{kind}_by_split.csv"), index=False)
        tables[kind] = wide

    report_path = os.path.join(EXP_OUTPUT_DIR, "encoder_report.txt")
    per = lambda r: "  ".join(f"{getattr(r, f'diff_split{s}'):+.4f}({getattr(r, f'p_holm_split{s}'):.3f}"
                              f"{common.stars(getattr(r, f'p_holm_split{s}')):<3s})" for s in splits)
    with open(report_path, "w") as fh, contextlib.redirect_stdout(common._Tee(sys.__stdout__, fh)):
        print(f"Encoder-only comparisons per split (split {splits}). PubMed test 300 sentences, "
              f"12 configurations x {len(SEEDS)} training seeds.")
        print("Each cell is diff(Holm-adjusted p). Error reflects training-seed variation only.")
        print("Comparisons that include test-item variation are in each split's report.txt and in the families")
        print("encoder_factor:* / train_data* of the three-split summary (consistency.csv).\n")
        for metric in ENC_METRICS:
            print("=" * 100)
            print(f"  {metric}: mean per configuration (mean of 12)")
            print("=" * 100)
            for td in TRAIN_DATA:
                vals = []
                for split in splits:
                    s = results[split]["enc"]["summary"]
                    vals.append(s[(s.metric == metric) & (s.train_data == td)]["mean"].mean())
                print(f"  {TRAIN_LABEL[td]:22s}" + "  ".join(f"split{s} {v:.4f}" for s, v in zip(splits, vals)))
            print()
            for td in TRAIN_DATA:
                print(f"  [Factor effects / {TRAIN_LABEL[td]}] (ANOVA contrasts main, Holm 5)")
                sub = tables["contrasts"][(tables["contrasts"].metric == metric)
                                          & (tables["contrasts"].train_data == td)
                                          & (tables["contrasts"].family == "main")]
                for r in sub.itertuples():
                    print(f"    {r.contrast:20s} {per(r)}{'' if r.same_sign else '  (sign differs across splits)'}")
                print()
            print("  [pubmed_semmed - pubmed] (per configuration, Welch, Holm 12)")
            sub = tables["train_data"][tables["train_data"].metric == metric]
            for r in sub.itertuples():
                print(f"    {r.model:20s} {per(r)}{'' if r.same_sign else '  (sign differs across splits)'}")
            print()
        print("(All contrasts, including interactions and simple effects, are in encoder_contrasts_by_split.csv)")
    print(f"[Info] Saved {report_path}")
    for metric in ENC_METRICS:
        plot_encoder_splits(results, metric, splits)


# ============================================================================
#  Main
# ============================================================================
def main():
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(
        description="Replicate the system comparison (without LoRA) on other splits of the 800 PubMed sentences.")
    parser.add_argument("--splits", type=int, nargs="+", default=SPLITS, choices=SPLITS,
                        help=f"Splits to analyse (split{REF_SPLIT} is the reference and must be included).")
    args = parser.parse_args()
    splits = [s for s in SPLITS if s in args.splits]
    if REF_SPLIT not in splits or len(set(args.splits)) != len(args.splits):
        raise ValueError(f"--splits must contain {REF_SPLIT} and no duplicates: {args.splits}")
    # The comparison functions in common use common's constants (MODELS, TRAIN_PAIRS, LEVELS); they must match the
    # encoder levels
    if (common.MODELS != MODELS or common.TRAIN_PAIRS != encoders.TRAIN_PAIRS
            or common.LEVELS["pretrain"] != encoders.PRETRAINS):
        raise ValueError("common.MODELS / TRAIN_PAIRS / LEVELS differ from the encoder levels")
    ref, results = None, {}
    for split in splits:   # split 22 first (it fixes the comparison partners)
        ref, results[split] = analyze_split(split, ref)
    summarize_encoder_splits(results, splits)
    if splits == SPLITS:
        summarize_pooled(results, ref, splits)
    else:
        print(f"[Info] Not all splits ({SPLITS}) were analysed, so the pooled estimate is skipped")


if __name__ == "__main__":
    main()
