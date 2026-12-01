#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
experiments/0045_pubmed_resplit_analysis/experiment.py

0039の結果(best_encoder_vs_decoder_accuracyの図に出るもの、LoRAを除く)が、PubMed 800件の分割を変えても
変わらないかを見る解析(2026-11-09)。学習・推論はしない。

分割: split22(今の分割、encoderは0037)、split24・split42(0035の--split_seed、encoderは0044)。
テストは各分割のPubMed test 300件(SemMed testは分割によらず同じなので扱わない)。
  - encoder: 学習データ2 x 12構成 x 学習seed 10。保存済みのAccuracyと一致しなければ止まる。
  - 公開LLM 12モデル(0028): PubMed 800件の予測から、その分割のテストのidで切り出す(0039と同じ関数)。
  - OpenAI API 8条件(0040): pubmed(split22のテスト300件)とpubmed_rest(残り500件)をつないで800件にし、idで切り出す。

1. 分割ごとの解析(split{seed}/): 0039と同じ指標・bootstrap(B=10000、seed 0、項目はpaired、複数runはrunも復元抽出)・図。
   図は0039の関数で描くので、encoderのベストと並び順はその分割の成績で決まる(0039の図をその分割で描いたもの)。
   split22の値は0039(LoRA以外)と一致する(乱数の消費順も同じ)。
2. 比較(族ごとにHolm)。分割をまたいで同じ比較を並べられるよう、相手は次のように決める:
   - encoderのベストは2通り: best_selected(その分割のテストのAccuracyで選ぶ。0039と同じ選び方)と
     best_fixed(split22で選んだ構成に固定。テストで選ぶ甘さが他の分割には入らない)。
   - 公開LLMの上位3・ベストは、split22の順位で固定する(0039の比較と同じ相手を他の分割でも検定する)。
   族: encoder_vs_decoder:{学習データ}:{selected|fixed}、encoder_vs_api:{学習データ}:{selected|fixed}、
       train_data_best:{selected|fixed}(+SemMedのベスト - PubMedのみのベスト。要旨図の矢印)、train_data_mean12、
       train_data(構成ごと)、decoder_top、open_best_vs_api。
3. 3分割をまとめた推定(直下): 指標は3分割の平均。bootstrapはPubMed 800件を復元抽出し、各分割のテストは
   その重みを共有する(分割どうしのテストは約110件重なるので、分割ごとに別々に抽出すると幅を狭く見積もるため)。
   runの抽出は分割ごと。分割は3通りだけなので、分割を変量とした分散の推定はしない(平均と、向きがそろうかを見る)。
   出力: summary_by_split.csv、pooled_summary.csv、consistency.csv(比較ごとに各分割の差・Holm後p値とまとめた推定)、
   splits_{accuracy,mcc,f1}.png(システムごとに3分割の棒を並べる。encoderはbest_fixed)、report.txt。

4. encoderだけの解析(2026-11-10追加、0038の構成の分析を分割ごとに): PubMed testのみ。
   - 分割ごと(split{seed}/encoder_*): 0038と同じ3要因分散分析(strategy x method x pretrain)・対比、
     学習データの比較(Welch + Holm 12構成、train_data x 構成の分散分析)。誤差はseedのばらつきだけ。
     図 encoder_all_models_{metric}.png(12構成 x 学習データの棒、誤差棒=SD、点=各seed)。
   - bootstrapの比較に族 encoder_factor:{学習データ}を足す(要因の水準ごとの構成平均の差: ENT-CLS、HYB-CLS、
     HYB-ENT、B-R、CPT-base、Holm 5)。テスト項目のばらつきも含む。3分割のまとめ(consistency.csv)にも入る。
     既存の比較・乱数の消費順は変わらない(既存のbootstrap標本の平均から作るだけ)。
   - 分割をまたいだ並べ(直下、解析した分割だけで出す): encoder_contrasts_by_split.csv、
     encoder_train_data_by_split.csv、encoder_report.txt、encoder_splits_{metric}.png。

--splits 22 のように分割を絞れる(split22は基準なので必ず含める)。まとめた推定は全分割があるときだけ出す。
"""
import sys
import argparse
print("Python version:", sys.version)

import os
import importlib.util
import contextlib
import itertools
import warnings; warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================================
#  設定
# ============================================================================
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
EXP_OUTPUT_DIR = os.path.join(OUTPUTS_DIR, "0045_pubmed_resplit_analysis")
DATA_ROOT = os.environ.get("DATASET_DIR", os.path.join(PROJECT_ROOT, "data"))
SPLITS = [22, 24, 42]
REF_SPLIT = 22
RUN_DIRS = {22: os.path.join(OUTPUTS_DIR, "0037_ft_pubmed_main"),
            24: os.path.join(OUTPUTS_DIR, "0044_ft_pubmed_resplit", "split24"),
            42: os.path.join(OUTPUTS_DIR, "0044_ft_pubmed_resplit", "split42")}
TEST_SIZE = 300
POOL_BOOT_SEED = 1
# 分割は同じものの繰り返しなので、系統の色相(青・緑・黄〜橙・灰)と被らない赤〜紫系にする(2026-11-19、ユーザー依頼。
# 以前は無彩色の濃淡)。TPR/TNR(0039の紫・ローズ)とも分けるため、ブラウン1色の濃淡にする。本文で使う
# split 22がいちばん濃い(2026-11-19、ユーザー依頼)
SPLIT_COLORS = {22: "#6B4C35", 24: "#A0785A", 42: "#D8C3A5"}


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(PROJECT_ROOT, "experiments", rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# 0039: 指標・bootstrap・比較・図・decoderの読み込み。0038・0029は0039経由
a0039 = _load("pubmed_encoder_decoder_analysis_0039", "0039_pubmed_encoder_decoder_analysis/experiment.py")
a0038, a0029 = a0039.a0038, a0039.a0029
METRICS, METRIC_LABEL, BAR_METRICS = a0039.METRICS, a0039.METRIC_LABEL, a0039.BAR_METRICS
TRAIN_DATA, TRAIN_LABEL, MODELS, SEEDS = a0039.TRAIN_DATA, a0039.TRAIN_LABEL, a0039.MODELS, a0039.SEEDS
DEC_NAMES = [m for m, _, _ in a0039.DECODER_MODELS]
API_CONDITIONS = a0039.API_CONDITIONS
SELECT = a0039.BEST_SELECT_METRIC
a0034 = a0038.a0034
ENC_METRICS = a0038.METRICS   # encoderだけの分散分析の指標(accuracy・mcc・f1、0038と同じ)
# 構成名(strategy-method-pretrain)の何番目が各要因か。bootstrapの要因の比較は(要因, a, b)で差 = a - b
FACTOR_INDEX = {"strategy": 0, "method": 1, "pretrain": 2}
FACTOR_LEVELS = {"strategy": a0038.STRATEGIES, "method": a0038.METHODS, "pretrain": a0038.PRETRAINS}
FACTOR_PAIRS = [("method", "ENT", "CLS"), ("method", "HYB", "CLS"), ("method", "HYB", "ENT"),
                ("strategy", "B", "R"), ("pretrain", "CPT", "base")]


# ============================================================================
#  1. 読み込み
# ============================================================================
def load_split_labels(split):
    """その分割のPubMed test(R形式・B形式)。行の並び(id)とラベルが両形式で同じことを確かめる。"""
    test_dir = os.path.join(DATA_ROOT, "pubmed_group_split", f"split{split}_test300", "pubmed")
    labels = {}
    for strategy in a0038.STRATEGIES:
        df = pd.read_csv(os.path.join(test_dir, f"test_{a0038.SUFFIX[strategy]}.csv"), dtype={"id": str})
        if len(df) != TEST_SIZE or not df["id"].is_unique or set(df["label"].unique()) != {0, 1}:
            raise ValueError(f"Unexpected test file (split{split}, {strategy}): n={len(df)}")
        labels[strategy] = df
    if not (labels["R"]["id"].equals(labels["B"]["id"]) and labels["R"]["label"].equals(labels["B"]["label"])):
        raise ValueError(f"R/B test files differ in id or label order (split{split})")
    return labels


def load_encoder_preds(split, labels):
    """{"enc:<学習データ>:<構成>": (10 x 300)の予測}。保存済みのAccuracyと照合する。"""
    preds = {}
    for td in TRAIN_DATA:
        for model in MODELS:
            y = labels[model.split("-")[0]]["label"].to_numpy().astype(int)
            runs = []
            for seed in SEEDS:
                run_dir = os.path.join(RUN_DIRS[split], td, model, str(seed))
                pred = a0029.read_pred(run_dir, "pubmed", TEST_SIZE)
                saved = pd.read_csv(os.path.join(run_dir, "pubmed_metrics_best.csv"))["test_accuracy"].item()
                if abs((pred == y).mean() - saved) > 1e-9:
                    raise ValueError(f"Accuracy from predictions differs from the saved one: {run_dir}")
                runs.append(pred)
            preds[f"enc:{td}:{model}"] = np.vstack(runs)
    return preds


def load_api_preds(test_df):
    """{"api:<条件>": (1 x 300)の予測}と読み取りの集計。split22のテスト300件にないidがあれば、残り500件(pubmed_rest)も
    つないで800件にしてから切り出す(つないだ800件がPubMed 800件と一致することを確かめる)。"""
    full_ids = set(pd.read_csv(a0039.FULL_TEST_PATH, dtype={"id": str})["id"])
    y = test_df["label"].to_numpy().astype(int)
    preds, parse_rows = {}, []
    for cond in API_CONDITIONS:
        read = lambda t: pd.read_csv(os.path.join(a0039.API_DIR, cond, t, "results.csv"),
                                     dtype={"id": str, "output": str}, encoding="utf-8-sig")
        res = read("pubmed")
        if not set(test_df["id"]) <= set(res["id"]):
            res = pd.concat([res, read("pubmed_rest")], ignore_index=True)
            if not res["id"].is_unique or set(res["id"]) != full_ids:
                raise ValueError(f"API pubmed + pubmed_rest do not make up PubMed 800: {cond}")
        res = res.set_index("id").loc[test_df["id"]]
        if (not np.array_equal(res["label"].to_numpy().astype(int), y)
                or not np.array_equal(res["sentence"].to_numpy(), test_df["sentence"].to_numpy())):
            raise ValueError(f"API rows do not match the test (sentence or label): {cond}")
        pred = res["output"].fillna("").apply(
            a0029.decoder_result_analysis_0016.parse_prediction).to_numpy(copy=True)
        bad = pred == -1
        pred[bad] = 1 - y[bad]   # 読めない答えは不正解にする
        parse_rows.append(dict(model=f"api:{cond}", thinking=None, gen_seed=0, n=len(y), n_unparsed=int(bad.sum())))
        preds[f"api:{cond}"] = pred[None, :]
    return preds, pd.DataFrame(parse_rows)


def load_split(split):
    labels = load_split_labels(split)
    test_df = labels["R"]
    systems = load_encoder_preds(split, labels)
    dec_preds, parse = a0039.load_decoder_preds(test_df)
    systems.update({f"dec:{m}": p for m, p in dec_preds.items()})
    api_preds, api_parse = load_api_preds(test_df)
    systems.update(api_preds)
    return test_df, systems, pd.concat([parse, api_parse], ignore_index=True)


# ============================================================================
#  2. 指標・比較
# ============================================================================
def best_configs(point):
    return {td: max(MODELS, key=lambda m: point[f"enc:{td}:{m}"][SELECT]) for td in TRAIN_DATA}


def add_derived(point, boot, best_selected, best_fixed):
    """12構成の平均、要因の水準ごとの構成平均(enc:<学習データ>:<要因>=<水準>)、
    encoderのベストの別名(enc:<学習データ>:best_selected / best_fixed)を足す。"""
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
    """refはsplit22で決めた相手(dec_order: 公開LLMの順位)。族ごと・指標ごとにHolm。"""
    comp = []
    for mode in ("selected", "fixed"):
        for td in TRAIN_DATA:
            for m in DEC_NAMES:
                comp += a0039.compare(f"encoder_vs_decoder:{td}:{mode}", f"enc:{td}:best_{mode}", f"dec:{m}", point, boot)
        for td in TRAIN_DATA:
            for c in API_CONDITIONS:
                comp += a0039.compare(f"encoder_vs_api:{td}:{mode}", f"enc:{td}:best_{mode}", f"api:{c}", point, boot)
        comp += a0039.compare(f"train_data_best:{mode}", f"enc:pubmed_semmed:best_{mode}",
                              f"enc:pubmed:best_{mode}", point, boot)
    comp += a0039.compare("train_data_mean12", "enc:pubmed_semmed:mean12", "enc:pubmed:mean12", point, boot)
    for model in MODELS:
        comp += a0039.compare("train_data", f"enc:pubmed_semmed:{model}", f"enc:pubmed:{model}", point, boot)
    for a, b in itertools.combinations(ref["dec_order"][:a0039.N_TOP_DECODERS], 2):
        comp += a0039.compare("decoder_top", f"dec:{a}", f"dec:{b}", point, boot)
    for c in API_CONDITIONS:
        comp += a0039.compare("open_best_vs_api", f"dec:{ref['dec_order'][0]}", f"api:{c}", point, boot)
    for td in TRAIN_DATA:
        for factor, a, b in FACTOR_PAIRS:
            comp += a0039.compare(f"encoder_factor:{td}", f"enc:{td}:{factor}={a}", f"enc:{td}:{factor}={b}",
                                  point, boot)
    comp = pd.DataFrame(comp)
    comp["p_holm"] = np.nan
    for _, idx in comp.groupby(["family", "metric"]).groups.items():
        comp.loc[idx, "p_holm"] = a0029.holm(comp.loc[idx, "p"])
    return comp


def item_weights_from_idx(idx, n_items):
    w = np.zeros((idx.shape[0], n_items))
    np.add.at(w, (np.repeat(np.arange(idx.shape[0]), idx.shape[1]), idx.ravel()), 1.0)
    return w


def print_comparisons(comp):
    for (fam, metric), sub in comp.groupby(["family", "metric"], sort=False):
        print("=" * 100)
        print(f"  {fam} / {metric}(差 = a - b、paired bootstrap、Holm over {len(sub)})")
        print("=" * 100)
        for r in sub.itertuples():
            print(f"  {r.a:45s} - {r.b:45s}{r.diff:>+8.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]"
                  f"  p={r.p:.4f} holm={r.p_holm:.4f} {a0029.stars(r.p_holm)}")
        print()


# ============================================================================
#  3. 分割ごとの解析
# ============================================================================
def analyze_split(split, ref):
    """refがNoneならsplit22(基準)として、自分の結果からrefを作って返す。"""
    out_dir = os.path.join(EXP_OUTPUT_DIR, f"split{split}")
    os.makedirs(out_dir, exist_ok=True)
    test_df, systems, parse = load_split(split)
    y = test_df["label"].to_numpy().astype(int)
    parse.to_csv(os.path.join(out_dir, "decoder_parse_summary.csv"), index=False)

    run_rows, by_run = [], {}
    for name, p in systems.items():
        m = a0039.run_metrics(p, y, np.ones((1, len(y))))
        by_run[name] = {k: v[0] for k, v in m.items()}
        for r in range(p.shape[0]):
            run_rows.append(dict(system=name, run=r, **{k: float(v[0, r]) for k, v in m.items()}))
    pd.DataFrame(run_rows).to_csv(os.path.join(out_dir, "metrics_by_run.csv"), index=False)

    # 0039と同じ手順・同じ乱数の消費順(encoder → decoder → API)
    point = {name: a0039.point_estimate(p, y) for name, p in systems.items()}
    rng = np.random.default_rng(a0039.BOOT_SEED)
    item_w = item_weights_from_idx(rng.integers(0, len(y), size=(a0039.N_BOOT, len(y))), len(y))
    boot = {name: a0039.bootstrap(p, y, item_w, rng) for name, p in systems.items()}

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
    with open(report_path, "w") as fh, contextlib.redirect_stdout(a0029._Tee(sys.__stdout__, fh)):
        print(f"split{split} PubMed test n={len(y)} (陽性 {int(y.sum())}), bootstrap B={a0039.N_BOOT} "
              f"(seed {a0039.BOOT_SEED}), 項目はpaired、複数runのシステムはrunも復元抽出")
        print(f"encoderのベスト構成(この分割のテストの{SELECT}で選ぶ, best_selected): {best}")
        print(f"encoderの固定構成(split{REF_SPLIT}で選んだもの, best_fixed): {ref['best']}")
        print(f"公開LLMの順位(この分割): {dec_order[:a0039.N_TOP_DECODERS]}")
        print(f"比較の相手(split{REF_SPLIT}の順位で固定): 上位3 {ref['dec_order'][:a0039.N_TOP_DECODERS]}、"
              f"ベスト {ref['dec_order'][0]}\n")
        print("[decoder・APIの読めない答え(不正解として数えた件数)]")
        for r in parse[parse.n_unparsed > 0].itertuples():
            print(f"  {r.model} gen_seed={r.gen_seed}: {r.n_unparsed}")
        print()
        print("=" * 100)
        print("  点推定 [bootstrapの95%CI]")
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

    # 図は0039の関数で描く(LoRAなし)。encoderのベストと並び順はこの分割の成績。runごとの値を点で重ねる(2026-11-17)
    by_run = {name: {k: v[0] for k, v in a0039.run_metrics(p, y, np.ones((1, len(y)))).items()}
              for name, p in systems.items()}
    for metric in BAR_METRICS:
        a0039.plot_best_vs_decoder(summary, best, dec_order, [*api_order], metric, "pubmed", out_dir, False, by_run)
    a0039.plot_class_recall(summary, best, dec_order, api_order, "pubmed", out_dir, False, by_run)
    a0039.plot_abstract(summary, best, dec_order, api_order, "pubmed", out_dir, None, by_run)
    enc = analyze_encoder(split, out_dir, systems, y)
    return ref, dict(test_df=test_df, systems=systems, summary=summary.assign(split=split), comp=comp,
                     best=best, point=point, enc=enc)


# ============================================================================
#  4. 3分割をまとめた推定
# ============================================================================
def pooled_bootstrap(results, ref):
    """PubMed 800件を復元抽出し、各分割のテストはその重みを共有する。runの抽出は分割ごと。返り値は3分割の平均。"""
    full_ids = pd.read_csv(a0039.FULL_TEST_PATH, dtype={"id": str})["id"]
    pos = pd.Series(np.arange(len(full_ids)), index=full_ids)
    rng = np.random.default_rng(POOL_BOOT_SEED)
    w800 = item_weights_from_idx(rng.integers(0, len(full_ids), size=(a0039.N_BOOT, len(full_ids))), len(full_ids))
    points, boots = [], []
    for split, res in results.items():
        y = res["test_df"]["label"].to_numpy().astype(int)
        item_w = w800[:, pos.loc[res["test_df"]["id"]].to_numpy()]
        point = {name: a0039.point_estimate(p, y) for name, p in res["systems"].items()}
        boot = {name: a0039.bootstrap(p, y, item_w, rng) for name, p in res["systems"].items()}
        add_derived(point, boot, res["best"], ref["best"])
        points.append(point)
        boots.append(boot)
    point = {n: {k: float(np.mean([p[n][k] for p in points])) for k in METRICS} for n in points[0]}
    boot = {n: {k: np.mean([b[n][k] for b in boots], axis=0) for k in METRICS} for n in boots[0]}
    return point, boot


def plot_splits(by_split, pooled, ref, metric, splits):
    """システムごとに各分割の値を並べた棒(encoderはsplit22で選んだ構成に固定)。上の数字は3分割の平均。"""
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
                color=a0039.COLOR_INK)
    for b in (len(TRAIN_DATA), len(TRAIN_DATA) + len(dec_order)):
        ax.axvline(b - 0.5, color=a0039.COLOR_INK, lw=0.8)
    # 左右の余白を棒の幅に合わせて固定する(自動だと左端に空きが出る、0039と同じ)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylim(0, 1)
    ax.set_ylabel(METRIC_LABEL[metric])
    ax.set_xticks(x, labels, rotation=60, ha="right", fontsize=8)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False, ncol=len(splits), loc="lower center", bbox_to_anchor=(0.5, 1.0))
    # 論文の図なのでタイトルは付けない(説明はキャプションに書く、2026-11-19)
    fig.tight_layout()
    path = os.path.join(EXP_OUTPUT_DIR, f"splits_{metric}.png")
    fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[Info] Saved {path}")


def write_split_tables(by_split, splits):
    """指標ごとに、行=システム、列=分割(平均 ± SD over runs)の表(図 splits_* / encoder_splits_* と同じ数値)。"""
    s = by_split.set_index(["system", "metric", "split"])
    systems = list(dict.fromkeys(by_split["system"]))   # summaryの並び(encoder → decoder → API)
    for metric in a0039.TABLE_METRICS:
        rows = []
        for name in systems:
            n_runs = {sp: int(s.loc[(name, metric, sp), "n_runs"]) for sp in splits}
            if len(set(n_runs.values())) != 1:
                raise ValueError(f"{name}: run counts differ between splits: {n_runs}")
            group, label = a0039.system_label(name)
            n = n_runs[splits[0]]
            rows.append(dict(group=group, name=label, n_runs=n,
                             **{f"split{sp}": a0039.fmt_mean_sd(s.loc[(name, metric, sp), "point"],
                                                                s.loc[(name, metric, sp), "sd_runs"], n)
                                for sp in splits}))
        a0039.write_table(rows, [(f"split{sp}", f"Split {sp}") for sp in splits],
                          os.path.join(EXP_OUTPUT_DIR, f"table_by_split_{metric}"),
                          f"{a0039.TABLE_METRIC_HEAD[metric]} on PubMed test (n=300) of each split. "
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
    with open(report_path, "w") as fh, contextlib.redirect_stdout(a0029._Tee(sys.__stdout__, fh)):
        print(f"3分割(split {splits})のPubMed test 300件。まとめた推定 = 3分割の平均、bootstrapはPubMed 800件を"
              f"復元抽出して各分割のテストで重みを共有(B={a0039.N_BOOT}、seed {POOL_BOOT_SEED})")
        print(f"encoderの固定構成(split{REF_SPLIT}で選択): {ref['best']}")
        for split in splits:
            print(f"  split{split}で選んだベスト: {results[split]['best']}")
        print()
        print("=" * 100)
        print("  Accuracy: 各分割の点推定と、3分割の平均 [95%CI]")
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
        print("  比較の再現(Accuracy): 各分割の差(Holm後p)と、3分割をまとめた差")
        print("=" * 100)
        for fam, sub in cons[cons.metric == "accuracy"].groupby("family", sort=False):
            print(f"  [{fam}]")
            for r in sub.itertuples():
                per = "  ".join(f"{getattr(r, f'diff_split{s}'):+.3f}({getattr(r, f'p_holm_split{s}'):.3f})"
                                for s in splits)
                print(f"    {r.a:38s} - {r.b:38s} {per}  | pooled {r.diff_pooled:+.3f} "
                      f"[{r.ci_lo_pooled:+.3f}, {r.ci_hi_pooled:+.3f}] holm={r.p_holm_pooled:.4f} "
                      f"{a0029.stars(r.p_holm_pooled)}{'' if r.same_sign else '  (向きが分割で違う)'}")
            print()
        print("(全指標のまとめた比較)")
        print_comparisons(comp)
    print(f"[Info] Saved {report_path}")

    for metric in BAR_METRICS:
        plot_splits(by_split, pooled_i, ref, metric, splits)


# ============================================================================
#  5. encoderだけの解析(0038の構成の分析を分割ごとに)
# ============================================================================
def encoder_runs(split, systems, y):
    """encoderのrunごとの指標(0038と同じ列)と、training_log.csvのepoch。予測は読み込み時に保存値と照合済み。"""
    rows, epoch_rows = [], []
    for td in TRAIN_DATA:
        for model in MODELS:
            strategy, method, pretrain = model.split("-")
            for seed, p in zip(SEEDS, systems[f"enc:{td}:{model}"], strict=True):
                run_dir = os.path.join(RUN_DIRS[split], td, model, str(seed))
                ep = a0038.read_epochs(run_dir, a0038.N_TRAIN[td])
                epoch_rows.append(dict(train_data=td, model=model, seed=seed, **ep))
                rows.append(dict(train_data=td, model=model, strategy=strategy, method=method, pretrain=pretrain,
                                 seed=seed, test="pubmed", n=len(y), **a0038.metrics(y, p)))
    return pd.DataFrame(rows), pd.DataFrame(epoch_rows)


def plot_encoder_all_models(df, summary, metric, split, out_dir):
    """12構成ごとに学習データ2通りの棒(平均、誤差棒=SD)と各seedの点(0038のall_modelsのPubMed testの段)。"""
    rng = np.random.default_rng(0)   # 点の横ずらし用(見た目だけ)
    width = 0.38
    x = np.arange(len(MODELS))
    fig, ax = plt.subplots(figsize=(12, 4.5))
    n_below = 0
    for k, td in enumerate(TRAIN_DATA):
        s = summary[(summary.metric == metric) & (summary.train_data == td)].set_index("model").loc[MODELS]
        xs = x + (k - 0.5) * width
        ax.bar(xs, s["mean"], width=width, color=a0038.COLOR_TRAIN[td], edgecolor="white", linewidth=1.5,
               zorder=2, label=f"{TRAIN_LABEL[td]} (mean ± SD)")
        ax.errorbar(xs, s["mean"], yerr=s["sd"], fmt="none", ecolor=a0039.COLOR_INK, capsize=2, lw=1, zorder=3)
        for i, model in enumerate(MODELS):
            pts = df[(df.train_data == td) & (df.model == model)][metric].to_numpy()
            n_below += int((pts < 0).sum())
            ax.scatter(xs[i] + rng.uniform(-0.1, 0.1, len(pts)), pts, s=8, color=a0039.COLOR_INK, alpha=0.6,
                       linewidths=0, zorder=4)
    if n_below:
        ax.text(0.99, 0.02, f"{n_below} seed values < 0 not shown", transform=ax.transAxes, ha="right",
                fontsize=8, color=a0039.COLOR_INK)
    ax.axvline(len(MODELS) / 2 - 0.5, color=a0039.COLOR_INK, lw=0.8)
    ax.set_ylim(0, 1)
    ax.set_ylabel(METRIC_LABEL[metric])
    ax.set_xticks(x, MODELS, rotation=60, ha="right", fontsize=8)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    handles, lbls = ax.get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=a0039.COLOR_INK, alpha=0.6, marker="o", lw=0))
    lbls.append("each seed")
    ax.legend(handles, lbls, fontsize=8, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    # 論文の図なのでタイトルは付けない(説明はキャプションに書く、2026-11-19)
    fig.tight_layout()
    path = os.path.join(out_dir, f"encoder_all_models_{metric}.png")
    fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[Info] Saved {path}")


def analyze_encoder(split, out_dir, systems, y):
    """0038と同じ分散分析・対比・学習データの比較を、この分割のPubMed testで行う。"""
    df, epochs = encoder_runs(split, systems, y)
    summary = a0038.summarize(df)
    df.to_csv(os.path.join(out_dir, "encoder_metrics_raw.csv"), index=False)
    epochs.to_csv(os.path.join(out_dir, "encoder_epochs_raw.csv"), index=False)
    summary.to_csv(os.path.join(out_dir, "encoder_summary_by_config.csv"), index=False)
    aov_all, con_all, comp_all, aov2_all = [], [], [], []
    report_path = os.path.join(out_dir, "encoder_statistical_report.txt")
    with open(report_path, "w") as fh, contextlib.redirect_stdout(a0029._Tee(sys.__stdout__, fh)):
        print(f"split{split} PubMed test n={len(y)}、encoder 12構成 x 学習データ2 x 学習seed {len(SEEDS)}"
              f"(0038と同じ解析。誤差は学習seedのばらつきだけで、テスト項目のばらつきは含まない)\n")
        a0038.report_overview(summary, epochs)
        for metric in ENC_METRICS:
            comp = a0034.compare_train_data(df, metric)
            aov2, df_res2 = a0034.anova_train_data(df, metric)
            a0038.report_train_data("pubmed", metric, summary, comp, aov2, df_res2)
            comp_all.append(comp.assign(metric=metric))
            aov2_all.append(aov2.assign(metric=metric))
            for td in TRAIN_DATA:
                sub = df[df.train_data == td]
                aov, mse, df_res = a0029.anova(sub, metric)
                con = a0029.contrasts(sub, metric, mse, df_res)
                a0038.report_anova(f"{TRAIN_LABEL[td]} / split{split} PubMed test (n={len(y)})", metric,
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
    """段=学習データ。12構成ごとに各分割の棒(10 seedの平均、誤差棒=SD)。"""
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
            ax.errorbar(xs, s["mean"], yerr=s["sd"], fmt="none", ecolor=a0039.COLOR_INK, capsize=1.5, lw=0.8,
                        zorder=3)
        ax.axvline(len(MODELS) / 2 - 0.5, color=a0039.COLOR_INK, lw=0.8)
        ax.set_ylim(0, 1)
        ax.set_ylabel(METRIC_LABEL[metric])
        ax.set_title(TRAIN_LABEL[td], fontsize=10, color=a0039.COLOR_INK)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xticks(x, MODELS, rotation=60, ha="right", fontsize=8)
    axes[0].legend(fontsize=8, frameon=False, ncol=len(splits), loc="lower center", bbox_to_anchor=(0.5, 1.08))
    # 論文の図なのでタイトルは付けない(説明はキャプションに書く、2026-11-19)
    fig.tight_layout()
    path = os.path.join(EXP_OUTPUT_DIR, f"encoder_splits_{metric}.png")
    fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[Info] Saved {path}")


def summarize_encoder_splits(results, splits):
    """分割ごとの対比(分散分析ベース)と学習データの比較(Welch)を横に並べる。解析した分割だけで出す。"""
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
                              f"{a0029.stars(getattr(r, f'p_holm_split{s}')):<3s})" for s in splits)
    with open(report_path, "w") as fh, contextlib.redirect_stdout(a0029._Tee(sys.__stdout__, fh)):
        print(f"encoderだけの比較を分割(split {splits})ごとに並べる。PubMed test 300件、12構成 x 学習seed {len(SEEDS)}。")
        print("各セルは 差(Holm後p)。誤差は学習seedのばらつきだけ(0038と同じ)。テスト項目のばらつきを含む比較は")
        print("各分割のreport.txtと、3分割のまとめ(consistency.csv)の族 encoder_factor:* / train_data*。\n")
        for metric in ENC_METRICS:
            print("=" * 100)
            print(f"  {metric}: 構成ごとの平均(12構成の平均)")
            print("=" * 100)
            for td in TRAIN_DATA:
                vals = []
                for split in splits:
                    s = results[split]["enc"]["summary"]
                    vals.append(s[(s.metric == metric) & (s.train_data == td)]["mean"].mean())
                print(f"  {TRAIN_LABEL[td]:22s}" + "  ".join(f"split{s} {v:.4f}" for s, v in zip(splits, vals)))
            print()
            for td in TRAIN_DATA:
                print(f"  [要因の効果 / {TRAIN_LABEL[td]}](分散分析の対比 main、Holm 5)")
                sub = tables["contrasts"][(tables["contrasts"].metric == metric)
                                          & (tables["contrasts"].train_data == td)
                                          & (tables["contrasts"].family == "main")]
                for r in sub.itertuples():
                    print(f"    {r.contrast:20s} {per(r)}{'' if r.same_sign else '  (向きが分割で違う)'}")
                print()
            print("  [pubmed_semmed - pubmed](構成ごと、Welch、Holm 12)")
            sub = tables["train_data"][tables["train_data"].metric == metric]
            for r in sub.itertuples():
                print(f"    {r.model:20s} {per(r)}{'' if r.same_sign else '  (向きが分割で違う)'}")
            print()
        print("(交互作用・単純効果を含む全対比は encoder_contrasts_by_split.csv)")
    print(f"[Info] Saved {report_path}")
    for metric in ENC_METRICS:
        plot_encoder_splits(results, metric, splits)


# ============================================================================
#  メイン
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="0039の比較(LoRAなし)を、PubMed 800件の別の分割で再現する。")
    parser.add_argument("--splits", type=int, nargs="+", default=SPLITS, choices=SPLITS,
                        help=f"解析する分割(split{REF_SPLIT}は基準なので必ず含める)。")
    args = parser.parse_args()
    splits = [s for s in SPLITS if s in args.splits]
    if REF_SPLIT not in splits or len(set(args.splits)) != len(args.splits):
        raise ValueError(f"--splits must contain {REF_SPLIT} and no duplicates: {args.splits}")
    # 0034の比較関数はモジュールの定数(MODELS・TRAIN_PAIRS)を、0029の対比はLEVELSを参照する(0038のmainと同じ確認)
    if a0034.MODELS != MODELS:
        raise ValueError(f"0034 MODELS differ from 0037: {a0034.MODELS}")
    a0034.TRAIN_PAIRS = a0038.TRAIN_PAIRS
    if a0029.LEVELS["pretrain"] != a0038.PRETRAINS:
        raise ValueError(f"0029 LEVELS['pretrain'] is not {a0038.PRETRAINS}: {a0029.LEVELS['pretrain']}")
    ref, results = None, {}
    for split in splits:   # split22が先(比較の相手を決める)
        ref, results[split] = analyze_split(split, ref)
    summarize_encoder_splits(results, splits)
    if splits == SPLITS:
        summarize_pooled(results, ref, splits)
    else:
        print(f"[Info] 全分割({SPLITS})が揃っていないので、まとめた推定は出さない")


if __name__ == "__main__":
    main()
