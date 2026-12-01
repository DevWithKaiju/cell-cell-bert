#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
0027(train/test固定、学習seed 10)のencoderの結果の解析。学習・推論はしない。

  1. 指標の集計: best_modelの予測からAccuracyとMCCを計算する。テストは3つ
     (SemMed test 300件 / PubMed全件800件 / PubMedのサイズをそろえた300件(全件の予測からidで切り出す))。
  2. 構成ごとの平均±SD(18構成 x 3テスト x 2指標)。全構成を横に並べ、各seedの点を重ねた図も描く。
  3. 主解析(notagを除く12構成): strategy(R/B) x method(CLS/ENT/HYB) x pretrain(base/CPT)の
     3要因分散分析(交互作用を含むフルモデル、ブロックなし)。テストは全モデル共通で、seedは学習の
     乱数だけを決めるため、seedで対応を取らない。0013と同じseedブロックありのp値も感度分析として並べる。
     - 主効果の対比(水準間の差)
     - 交互作用(相乗効果)の対比: 例「CPTの効果がBではRより何pt大きいか」(差の差)
     - 単純効果: 他の2要因を固定したときの各要因の効果(例: R-CLSでのCPT-base)
     対比はすべてフルモデルの残差分散を使ったt検定で、族ごとにHolm補正する。
  4. 補助解析: タグなしCPT(notag)とタグありCPTの比較(strategy x methodの6ペア、Welch、Holm)。
  5. decoder(0028)との比較の図: encoderのベスト構成(PubMed全件のAccuracyの10 seed平均が最大)と、
     LLM 11モデル(温度0は1回、思考ありは生成seed 5回)を並べる。答えの読み取りは0016と同じ。
  6. ID→OODの落ち込み(gap = OOD - ID、同じrunのIDとOODの差)。OODはIDとサイズをそろえたmatched 300件だけ。
     構成ごとの平均(gap != 0 のt検定)と、3.と同じ3要因分散分析・対比・notag vs CPTをgapに対して行う。
     0025(既存5 seed)ではデータが足りず構成の差を見分けられなかったものを、テスト固定・10 seedで見直す。
"""
import sys
print("Python version:", sys.version)

import os
import importlib.util
import itertools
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
EXP_OUTPUT_DIR = os.path.join(OUTPUTS_DIR, "0029_ft_fixed_split_analysis")
os.makedirs(EXP_OUTPUT_DIR, exist_ok=True)

RUN_DIR = os.path.join(OUTPUTS_DIR, "0027_ft_fixed_split")
SPLIT_DIR = os.path.join(PROJECT_ROOT, "data", "fixed_split", "split22_train1200_test300")

# decoder(0028)。creatorで回したモデルはこのrepo、graceで回したモデルはdecoder_eval_graceの出力を読む
DECODER_DIRS = {
    "creator": os.path.join(OUTPUTS_DIR, "0028_decoder_qa4re_fixed_split"),
    # 公開版: 2つのクラスタで回した結果は、同じoutputs/0028_decoder_qa4re_fixed_split/に置く
    "grace": os.path.join(OUTPUTS_DIR, "0028_decoder_qa4re_fixed_split"),
}
# (出力ディレクトリ名, どちらで回したか, 思考ありか)。図での並び順はDECODER_SORT_BYで決める
DECODER_MODELS = [
    ("meta-llama_Llama-3.1-8B-Instruct", "creator", False),
    ("BioMistral_BioMistral-7B-DARE", "creator", False),
    ("Qwen_Qwen3-4B-Instruct-2507", "creator", False),
    ("google_medgemma-4b-it", "creator", False),
    ("google_gemma-4-E4B-it", "creator", False),
    ("google_gemma-4-12B-it", "creator", False),
    ("google_gemma-4-26B-A4B-it", "grace", False),
    ("google_gemma-4-31B-it", "grace", False),
    ("google_medgemma-27b-text-it", "grace", False),
    ("Qwen_Qwen3.8-27B-thinking", "grace", True),
    ("openai_gpt-oss-20b-thinking", "grace", True),
]
GEN_SEEDS = [22, 24, 42, 57, 75]   # 思考ありの生成seed
# 答えの読み取りは0016と同じ(読めない答えは不正解)
_spec = importlib.util.spec_from_file_location(
    "decoder_result_analysis_0016",
    os.path.join(PROJECT_ROOT, "experiments", "0016_decoder_result_analysis", "experiment.py"))
decoder_result_analysis_0016 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(decoder_result_analysis_0016)

SEEDS = [22, 24, 42, 57, 75, 11, 33, 66, 88, 99]
STRATEGIES = ["R", "B"]
METHODS = ["CLS", "ENT", "HYB"]
PRETRAINS = ["base", "CPT", "notag"]
MODELS = [f"{s}-{m}-{p}" for s in STRATEGIES for p in PRETRAINS for m in METHODS]
SUFFIX = {"R": "replacement", "B": "boundary"}

# 解析するテスト(名前, 予測ファイルのデータセット名)。pubmed_matchedはpubmedの予測から切り出す
TESTS = ["semmed", "pubmed_full", "pubmed_matched"]
TEST_LABEL = {"semmed": "SemMed test (ID, n=300)",
              "pubmed_full": "PubMed full (OOD, n=800)",
              "pubmed_matched": "PubMed matched (OOD, n=300)"}
METRICS = ["accuracy", "mcc"]
ID_TEST = "semmed"
# gapはIDとサイズをそろえた300件だけで見る(ユーザー指定)
OOD_TESTS = ["pubmed_matched"]

FACTORS = ("strategy", "method", "pretrain")
MAIN_PRETRAINS = ["base", "CPT"]   # 主解析の水準(notagは補助解析)
LEVELS = {"strategy": STRATEGIES, "method": METHODS, "pretrain": MAIN_PRETRAINS}
RHS = "*".join(f"C({f},Sum)" for f in FACTORS)
TERM_ORDER = ["strategy", "method", "pretrain", "strategy:method", "strategy:pretrain",
              "method:pretrain", "strategy:method:pretrain"]

# 0025と同じ色(dataviz skill categorical slot1/2)。notagは補助なので灰色の破線
COLOR_PRETRAIN = {"base": "#2a78d6", "CPT": "#eb6834", "notag": "#9a9a9a"}
LINESTYLE_PRETRAIN = {"base": "-", "CPT": "-", "notag": "--"}
COLOR_INK = "#333333"
# encoderベスト vs decoderの図
COLOR_ENCODER = "#2a78d6"
COLOR_GREEDY = "#9a9a9a"
COLOR_THINKING = "#eb6834"
# encoderのベストはPubMed全件(OOD)のAccuracyの10 seed平均が最大の構成とする(ユーザー指定)
BEST_SELECT = ("pubmed_full", "accuracy")
# decoderの並び順もPubMed全件のAccuracy(思考ありは5 seed平均)で固定する
DECODER_SORT_BY = ("pubmed_full", "accuracy")


# ============================================================================
#  1. 指標の集計
# ============================================================================
def load_labels():
    """テストの正解ラベルと、全件800件の中でのmatched 300件の位置を返す。"""
    labels = {}
    for strategy in STRATEGIES:
        sfx = SUFFIX[strategy]
        semmed = pd.read_csv(os.path.join(SPLIT_DIR, "semmed", f"test_{sfx}.csv"))
        full = pd.read_csv(os.path.join(SPLIT_DIR, "pubmed", f"test_full_{sfx}.csv"))
        matched = pd.read_csv(os.path.join(SPLIT_DIR, "pubmed", f"test_matched_{sfx}.csv"))
        if (len(semmed), len(full), len(matched)) != (300, 800, 300):
            raise ValueError(f"Unexpected test sizes for {sfx}: {len(semmed)}, {len(full)}, {len(matched)}")
        if not full["id"].is_unique or not matched["id"].is_unique:
            raise ValueError(f"Duplicated ids in PubMed test ({sfx})")
        pos = pd.Series(np.arange(len(full)), index=full["id"])
        missing = set(matched["id"]) - set(full["id"])
        if missing:
            raise ValueError(f"{len(missing)} matched ids are not in test_full ({sfx})")
        idx = pos.loc[matched["id"]].to_numpy()
        if not np.array_equal(full["label"].to_numpy()[idx], matched["label"].to_numpy()):
            raise ValueError(f"Labels of matched rows differ from test_full ({sfx})")
        labels[strategy] = dict(semmed=semmed, pubmed=full, matched_idx=idx)

    # R形式とB形式で行の並び(id)とラベルが同じであること
    for key in ("semmed", "pubmed"):
        r, b = labels["R"][key], labels["B"][key]
        if not (r["id"].equals(b["id"]) and r["label"].equals(b["label"])):
            raise ValueError(f"R/B test files differ in id or label order ({key})")
    return labels


def read_pred(run_dir, dataset, n_expected):
    df = pd.read_csv(os.path.join(run_dir, f"{dataset}_predictions_best.csv"))
    if list(df.columns) != ["class_0", "class_1"] or len(df) != n_expected:
        raise ValueError(f"Unexpected predictions in {run_dir}/{dataset}: {list(df.columns)}, n={len(df)}")
    return df[["class_0", "class_1"]].to_numpy().argmax(axis=1)


def collect_metrics(labels):
    rows = []
    for model in MODELS:
        strategy, method, pretrain = model.split("-")
        lab = labels[strategy]
        y_semmed = lab["semmed"]["label"].to_numpy().astype(int)
        y_pubmed = lab["pubmed"]["label"].to_numpy().astype(int)
        for seed in SEEDS:
            run_dir = os.path.join(RUN_DIR, model, str(seed))
            pred_semmed = read_pred(run_dir, "semmed", len(y_semmed))
            pred_pubmed = read_pred(run_dir, "pubmed", len(y_pubmed))
            pairs = {"semmed": (y_semmed, pred_semmed),
                     "pubmed_full": (y_pubmed, pred_pubmed),
                     "pubmed_matched": (y_pubmed[lab["matched_idx"]], pred_pubmed[lab["matched_idx"]])}

            # 0027が保存したAccuracyと一致するか(予測とラベルの対応が正しいことの確認)
            for dataset, test in (("semmed", "semmed"), ("pubmed", "pubmed_full")):
                saved = pd.read_csv(os.path.join(run_dir, f"{dataset}_metrics_best.csv"))["test_accuracy"].item()
                acc = accuracy_score(*pairs[test])
                if abs(saved - acc) > 1e-6:
                    raise ValueError(f"Accuracy mismatch {model}/{seed}/{dataset}: saved {saved}, computed {acc}")

            for test, (y, p) in pairs.items():
                rows.append(dict(model=model, strategy=strategy, method=method, pretrain=pretrain,
                                 seed=seed, test=test, n=len(y),
                                 accuracy=accuracy_score(y, p), mcc=matthews_corrcoef(y, p)))
    df = pd.DataFrame(rows)
    counts = df.groupby(["model", "test"]).size()
    if len(counts) != len(MODELS) * len(TESTS) or (counts != len(SEEDS)).any():
        raise ValueError(f"Unbalanced runs:\n{counts[counts != len(SEEDS)]}")
    return df


def collect_decoder_metrics(labels):
    """0028のdecoderの結果からAccuracy/MCCを計算する。入力はR形式(test_replacement)。
    返り値: (指標の表, 読み取りの集計表)"""
    lab = labels["R"]
    y_true = {"semmed": lab["semmed"]["label"].to_numpy().astype(int),
              "pubmed": lab["pubmed"]["label"].to_numpy().astype(int)}
    rows, parse_rows = [], []
    for model, where, thinking in DECODER_MODELS:
        for dataset in ("semmed", "pubmed"):
            files = ([(g, f"results_genseed{g}.csv") for g in GEN_SEEDS] if thinking
                     else [(0, "results.csv")])
            for gen_seed, fname in files:
                path = os.path.join(DECODER_DIRS[where], model, dataset, fname)
                # outputは文字列で読む(空の行があると列全体が浮動小数になるため。0016と同じ)
                res = pd.read_csv(path, dtype={"output": str})
                y = y_true[dataset]
                if len(res) != len(y) or not np.array_equal(res["label"].to_numpy().astype(int), y):
                    raise ValueError(f"Rows/labels do not match the test file: {path}")
                pred = res["output"].fillna("").apply(decoder_result_analysis_0016.parse_prediction).to_numpy(copy=True)
                bad = pred == -1
                pred[bad] = 1 - y[bad]   # 読めない答えは不正解にする
                parse_rows.append(dict(
                    model=model, dataset=dataset, gen_seed=gen_seed, n=len(y), n_unparsed=int(bad.sum()),
                    n_truncated=int((res["thinking_status"] == "truncated").sum()) if thinking else 0))
                pairs = {dataset if dataset == "semmed" else "pubmed_full": (y, pred)}
                if dataset == "pubmed":
                    pairs["pubmed_matched"] = (y[lab["matched_idx"]], pred[lab["matched_idx"]])
                for test, (yt, yp) in pairs.items():
                    rows.append(dict(model=model, thinking=thinking, gen_seed=gen_seed, test=test, n=len(yt),
                                     accuracy=accuracy_score(yt, yp), mcc=matthews_corrcoef(yt, yp)))
    return pd.DataFrame(rows), pd.DataFrame(parse_rows)


# ============================================================================
#  2. 構成ごとの平均±SD
# ============================================================================
def summarize(df):
    long = df.melt(id_vars=["model", "strategy", "method", "pretrain", "seed", "test"],
                   value_vars=METRICS, var_name="metric")
    g = long.groupby(["metric", "test", "model", "strategy", "method", "pretrain"])["value"]
    out = g.agg(mean="mean", sd="std", n="count").reset_index()
    tcrit = stats.t.ppf(0.975, out["n"] - 1)
    out["ci_half"] = tcrit * out["sd"] / np.sqrt(out["n"])
    return out


# ============================================================================
#  3. 主解析
# ============================================================================
def norm_term(t):
    t = t.replace(" ", "")
    for f in list(FACTORS) + ["seed"]:
        t = t.replace(f"C({f},Sum)", f)
    return t


def anova(df, value):
    """3要因フルモデル(ブロックなし)のType III分散分析と、seedブロックありのp値。"""
    d = df.rename(columns={value: "y"})
    fit = smf.ols(f"y ~ {RHS}", data=d).fit()
    aov = sm.stats.anova_lm(fit, typ=3)
    aov.index = [norm_term(i) for i in aov.index]
    ss_res = float(aov.loc["Residual", "sum_sq"])

    fit_blk = smf.ols(f"y ~ {RHS} + C(seed,Sum)", data=d).fit()
    aov_blk = sm.stats.anova_lm(fit_blk, typ=3)
    aov_blk.index = [norm_term(i) for i in aov_blk.index]

    rows = []
    for term in TERM_ORDER:
        ss = float(aov.loc[term, "sum_sq"])
        rows.append(dict(term=term, df=int(aov.loc[term, "df"]), F=float(aov.loc[term, "F"]),
                         p=float(aov.loc[term, "PR(>F)"]),
                         # 全要因が操作された要因でブロックもないので、generalized eta^2 = SS/(SS+SS_res)
                         eta2_G=ss / (ss + ss_res),
                         p_seed_block=float(aov_blk.loc[term, "PR(>F)"])))
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p"])
    return out, float(fit.mse_resid), float(fit.df_resid)


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for i, idx in enumerate(order):
        run = max(run, (len(p) - i) * p[idx])
        adj[idx] = min(run, 1.0)
    return adj


def sign(level, a, b):
    return 1.0 if level == a else -1.0 if level == b else 0.0


def cell_contrast(cells, weights, mse, df_res, family, name):
    """セル平均の線形結合 sum(w * mean) の推定値・95%CI・t検定(フルモデルの残差分散を使う)。"""
    w = np.array([weights(c) for c in cells.index])
    if not np.isclose(w.sum(), 0.0):
        raise ValueError(f"Contrast weights must sum to 0: {name}")
    est = float((w * cells["mean"]).sum())
    se = float(np.sqrt(mse * (w ** 2 / cells["n"]).sum()))
    t = est / se
    tcrit = stats.t.ppf(0.975, df_res)
    return dict(family=family, contrast=name, diff=est, ci_lo=est - tcrit * se, ci_hi=est + tcrit * se,
                t=t, p=2 * stats.t.sf(abs(t), df_res))


def level_pairs(factor):
    """(a, b)の組。差はa - bで、CPT - base、B - R、ENT - CLSのように後の水準から前の水準を引く。"""
    lv = LEVELS[factor]
    return [(b, a) for a, b in itertools.combinations(lv, 2)]


def contrasts(df, value, mse, df_res):
    cells = df.groupby(list(FACTORS))[value].agg(mean="mean", n="count")
    key = dict(zip(FACTORS, range(3)))
    rows = []

    # 主効果: 他の要因について平均した水準間の差
    for f in FACTORS:
        for a, b in level_pairs(f):
            k_a = sum(1 for c in cells.index if c[key[f]] == a)
            k_b = sum(1 for c in cells.index if c[key[f]] == b)
            rows.append(cell_contrast(
                cells, lambda c: (c[key[f]] == a) / k_a - (c[key[f]] == b) / k_b,
                mse, df_res, "main", f"{f}: {a}-{b}"))

    # 2要因の交互作用(差の差): 「f2の効果(a2-b2)が、f1=a1ではf1=b1より何pt大きいか」。残りの要因で平均する
    for f1, f2 in [("strategy", "pretrain"), ("strategy", "method"), ("method", "pretrain")]:
        other = [f for f in FACTORS if f not in (f1, f2)][0]
        n_other = len(LEVELS[other])
        for a1, b1 in level_pairs(f1):
            for a2, b2 in level_pairs(f2):
                rows.append(cell_contrast(
                    cells, lambda c: sign(c[key[f1]], a1, b1) * sign(c[key[f2]], a2, b2) / n_other,
                    mse, df_res, "interaction",
                    f"{f2} ({a2}-{b2}) | {f1}={a1} minus {f1}={b1}"))

    # 3要因の交互作用の中身: methodごとのstrategy x pretrainの差の差
    for m in METHODS:
        rows.append(cell_contrast(
            cells, lambda c: (c[key["method"]] == m) * sign(c[key["strategy"]], "B", "R")
            * sign(c[key["pretrain"]], "CPT", "base"),
            mse, df_res, "interaction_by_method",
            f"pretrain (CPT-base) | strategy=B minus strategy=R, method={m}"))

    # 単純効果: 他の2要因を固定したときの各要因の効果
    for f in FACTORS:
        others = [g for g in FACTORS if g != f]
        for fixed in itertools.product(*[LEVELS[g] for g in others]):
            cond = dict(zip(others, fixed))
            label = "-".join(cond[g] for g in FACTORS if g in cond)
            for a, b in level_pairs(f):
                rows.append(cell_contrast(
                    cells, lambda c: all(c[key[g]] == v for g, v in cond.items()) * sign(c[key[f]], a, b),
                    mse, df_res, f"simple_{f}", f"{f}: {a}-{b} | {label}"))

    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for fam, idx in out.groupby("family").groups.items():
        out.loc[idx, "p_holm"] = holm(out.loc[idx, "p"])
    return out


# ============================================================================
#  4. 補助解析: notag vs CPT
# ============================================================================
def notag_vs_cpt(df, value):
    rows = []
    for s in STRATEGIES:
        for m in METHODS:
            x = df[(df.strategy == s) & (df.method == m) & (df.pretrain == "notag")][value].to_numpy()
            y = df[(df.strategy == s) & (df.method == m) & (df.pretrain == "CPT")][value].to_numpy()
            if len(x) != len(SEEDS) or len(y) != len(SEEDS):
                raise ValueError(f"Unexpected number of runs for {s}-{m}: notag={len(x)}, CPT={len(y)}")
            # Welchのt検定(自由度はWelch-Satterthwaite)
            vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
            se = np.sqrt(vx + vy)
            dof = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
            diff = x.mean() - y.mean()
            t = diff / se
            tcrit = stats.t.ppf(0.975, dof)
            rows.append(dict(cell=f"{s}-{m}", diff=diff, ci_lo=diff - tcrit * se, ci_hi=diff + tcrit * se,
                             t=t, p=2 * stats.t.sf(abs(t), dof)))
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p"])
    return out


# ============================================================================
#  6. ID→OODの落ち込み(gap = OOD - ID)
# ============================================================================
def build_gap(df):
    """同じrun(構成 x seed)のIDとOODの差。OODは全件800件とmatched 300件の2通り。"""
    keys = ["model", "strategy", "method", "pretrain", "seed"]
    wide = df.pivot_table(index=keys, columns="test", values=METRICS)
    rows = []
    for ood in OOD_TESTS:
        g = wide.xs(ood, axis=1, level="test") - wide.xs(ID_TEST, axis=1, level="test")
        rows.append(g.reset_index().assign(ood_test=ood))
    gap = pd.concat(rows, ignore_index=True)
    if gap[METRICS].isna().any().any() or len(gap) != len(MODELS) * len(SEEDS) * len(OOD_TESTS):
        raise ValueError("Gap table is incomplete")
    return gap


def gap_by_config(gap):
    """構成ごとの落ち込みの平均・SD・95%CI(10 seed)。gap != 0 のt検定(Holmはmetric x OODテストごとに18構成)。"""
    rows = []
    for metric in METRICS:
        for ood in OOD_TESTS:
            sub = []
            for model in MODELS:
                v = gap[(gap.ood_test == ood) & (gap.model == model)][metric].to_numpy()
                m, sd = v.mean(), v.std(ddof=1)
                h = stats.t.ppf(0.975, len(v) - 1) * sd / np.sqrt(len(v))
                sub.append(dict(metric=metric, ood_test=ood, model=model, mean=m, sd=sd,
                                ci_lo=m - h, ci_hi=m + h, p=stats.ttest_1samp(v, 0.0).pvalue))
            sub = pd.DataFrame(sub)
            sub["p_holm"] = holm(sub["p"])
            rows.append(sub)
    return pd.concat(rows, ignore_index=True)


def plot_gap(gap, tab, metric):
    """行=OODテスト。全18構成の落ち込み(平均、色=pretrain、誤差棒=SD)と各seedの点。"""
    rng = np.random.default_rng(0)   # 点の横ずらし用(見た目だけ)
    x = np.arange(len(MODELS))
    fig, axes = plt.subplots(len(OOD_TESTS), 1, figsize=(12, 3.5 * len(OOD_TESTS) + 1), sharex=True,
                             sharey=True, squeeze=False)
    axes = axes[:, 0]
    for ax, ood in zip(axes, OOD_TESTS):
        t = tab[(tab.metric == metric) & (tab.ood_test == ood)].set_index("model").loc[MODELS]
        ax.bar(x, t["mean"], width=0.75, color=[COLOR_PRETRAIN[m.split("-")[2]] for m in MODELS],
               edgecolor="white", linewidth=2, zorder=2)
        ax.errorbar(x, t["mean"], yerr=t["sd"], fmt="none", ecolor=COLOR_INK, capsize=3, lw=1, zorder=3)
        for i, model in enumerate(MODELS):
            pts = gap[(gap.ood_test == ood) & (gap.model == model)][metric].to_numpy()
            ax.scatter(i + rng.uniform(-0.2, 0.2, len(pts)), pts, s=10, color=COLOR_INK, alpha=0.6,
                       linewidths=0, zorder=4)
        ax.axhline(0, color=COLOR_INK, lw=0.8)
        ax.axvline(len(MODELS) / 2 - 0.5, color=COLOR_INK, lw=0.8)
        ax.set_title(f"{TEST_LABEL[ood]} - {TEST_LABEL[ID_TEST]}", fontsize=10, color=COLOR_INK)
        ax.set_ylabel(f"Gap in {metric} (OOD - ID)")
        ax.grid(axis="y", color="#e5e5e5", lw=0.6, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[-1].set_xticks(x, MODELS, rotation=60, ha="right", fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR_PRETRAIN[p], label=f"{p} (mean ± SD)") for p in PRETRAINS]
    handles.append(plt.Line2D([], [], color=COLOR_INK, alpha=0.6, marker="o", lw=0, label="each seed"))
    axes[-1].legend(handles=handles, fontsize=8, frameon=False, ncol=4, loc="lower left")
    fig.suptitle(f"ID to OOD gap in {metric} ({len(SEEDS)} training seeds; closer to 0 = smaller drop)",
                 fontsize=11)
    fig.tight_layout()
    path = os.path.join(EXP_OUTPUT_DIR, f"gap_{metric}.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Info] Saved {path}")


# ============================================================================
#  図
# ============================================================================
def plot_interaction(summary, metric):
    """行=テスト、列=strategy。x=method、線=pretrain(平均と95%CI)。線の傾きや間隔の違いが交互作用。"""
    scale = 100 if metric == "accuracy" else 1
    fig, axes = plt.subplots(len(TESTS), len(STRATEGIES), figsize=(8, 9), sharey="row")
    x = np.arange(len(METHODS))
    for i, test in enumerate(TESTS):
        for j, s in enumerate(STRATEGIES):
            ax = axes[i, j]
            for k, p in enumerate(PRETRAINS):
                sub = (summary[(summary.metric == metric) & (summary.test == test)
                               & (summary.strategy == s) & (summary.pretrain == p)]
                       .set_index("method").loc[METHODS])
                off = (k - 1) * 0.06
                ax.errorbar(x + off, sub["mean"] * scale, yerr=sub["ci_half"] * scale,
                            color=COLOR_PRETRAIN[p], ls=LINESTYLE_PRETRAIN[p], lw=2, marker="o",
                            ms=6, capsize=3, label=p)
            ax.set_xticks(x, METHODS)
            ax.set_title(f"{s} / {TEST_LABEL[test]}", fontsize=9, color=COLOR_INK)
            ax.grid(axis="y", color="#e5e5e5", lw=0.6)
            ax.spines[["top", "right"]].set_visible(False)
            if j == 0:
                ax.set_ylabel("Accuracy (%)" if metric == "accuracy" else "MCC")
    axes[0, 0].legend(title="pretrain", fontsize=8, title_fontsize=8, frameon=False)
    fig.suptitle(f"{metric}: mean and 95% CI over {len(SEEDS)} training seeds (fixed train/test)",
                 fontsize=11)
    fig.tight_layout()
    path = os.path.join(EXP_OUTPUT_DIR, f"interaction_{metric}.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Info] Saved {path}")


def plot_all_models(df, summary, metric):
    """行=テスト。全18構成を横に並べた棒グラフ(平均、色=pretrain、誤差棒=SD)に各seedの点を重ねる。
    y軸は0〜1に固定する(ユーザー指定)。MCCが負の点は0未満で軸の外に出るため、件数を表示する。"""
    rng = np.random.default_rng(0)   # 点の横ずらし用(見た目だけ)
    x = np.arange(len(MODELS))
    fig, axes = plt.subplots(len(TESTS), 1, figsize=(12, 10), sharex=True)
    for ax, test in zip(axes, TESTS):
        sm_ = (summary[(summary.metric == metric) & (summary.test == test)]
               .set_index("model").loc[MODELS])
        ax.bar(x, sm_["mean"], width=0.75, color=[COLOR_PRETRAIN[p] for p in sm_["pretrain"]],
               edgecolor="white", linewidth=2, zorder=2)
        ax.errorbar(x, sm_["mean"], yerr=sm_["sd"], fmt="none", ecolor=COLOR_INK, capsize=3, lw=1, zorder=3)
        n_below = 0
        for i, model in enumerate(MODELS):
            pts = df[(df.test == test) & (df.model == model)][metric].to_numpy()
            n_below += int((pts < 0).sum())
            ax.scatter(i + rng.uniform(-0.2, 0.2, len(pts)), pts, s=10, color=COLOR_INK, alpha=0.6,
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
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR_PRETRAIN[p], label=f"{p} (mean ± SD)") for p in PRETRAINS]
    handles.append(plt.Line2D([], [], color=COLOR_INK, alpha=0.6, marker="o", lw=0, label="each seed"))
    axes[0].legend(handles=handles, fontsize=8, frameon=False, ncol=4, loc="upper left")
    fig.suptitle(f"{metric}: all configurations ({len(SEEDS)} training seeds, fixed train/test)", fontsize=11)
    fig.tight_layout()
    path = os.path.join(EXP_OUTPUT_DIR, f"all_models_{metric}.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Info] Saved {path}")


def plot_best_encoder_vs_decoder(df, dec, best_model, metric):
    """行=テスト。encoderのベスト構成(10 seed)とdecoder 11モデルの棒グラフ。
    棒=平均、誤差棒=SD(seedがあるものだけ)、点=各seed。y軸は0〜1。"""
    rng = np.random.default_rng(0)   # 点の横ずらし用(見た目だけ)
    # 温度0・思考ありのグループごとに、DECODER_SORT_BYの平均が高い順に並べる(全段・両指標で同じ順)
    key = dec[(dec.test == DECODER_SORT_BY[0])].groupby("model")[DECODER_SORT_BY[1]].mean()
    order = []
    for thinking in (False, True):
        group = [m for m, _, t in DECODER_MODELS if t == thinking]
        order += sorted(group, key=lambda m: -key[m])
    is_thinking = {m: t for m, _, t in DECODER_MODELS}
    names = [best_model] + order
    colors = [COLOR_ENCODER] + [COLOR_THINKING if is_thinking[m] else COLOR_GREEDY for m in order]
    x = np.arange(len(names))
    fig, axes = plt.subplots(len(TESTS), 1, figsize=(10, 10), sharex=True)
    for ax, test in zip(axes, TESTS):
        vals = [df[(df.test == test) & (df.model == best_model)][metric].to_numpy()]
        vals += [dec[(dec.test == test) & (dec.model == m)][metric].to_numpy() for m in order]
        means = [v.mean() for v in vals]
        sds = [v.std(ddof=1) if len(v) > 1 else 0.0 for v in vals]
        ax.bar(x, means, width=0.75, color=colors, edgecolor="white", linewidth=2, zorder=2)
        ax.errorbar(x, means, yerr=sds, fmt="none", ecolor=COLOR_INK, capsize=3, lw=1, zorder=3)
        n_below = 0
        for i, v in enumerate(vals):
            n_below += int((v < 0).sum())
            if len(v) > 1:
                ax.scatter(i + rng.uniform(-0.2, 0.2, len(v)), v, s=10, color=COLOR_INK, alpha=0.6,
                           linewidths=0, zorder=4)
        for i, m in enumerate(means):
            ax.text(i, max(m, 0) + 0.02, f"{m:.3f}", ha="center", fontsize=7, color=COLOR_INK, zorder=5)
        if n_below:
            ax.text(0.99, 0.02, f"{n_below} values < 0 not shown", transform=ax.transAxes,
                    ha="right", fontsize=8, color=COLOR_INK)
        ax.axvline(0.5, color=COLOR_INK, lw=0.8)
        ax.set_ylim(0, 1)
        ax.set_title(TEST_LABEL[test], fontsize=10, color=COLOR_INK)
        ax.set_ylabel("Accuracy" if metric == "accuracy" else "MCC")
        ax.grid(axis="y", color="#e5e5e5", lw=0.6, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    labels = [f"{best_model}\n(encoder best)"] + [m.split("_", 1)[1] for m in order]
    axes[-1].set_xticks(x, labels, rotation=60, ha="right", fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR_ENCODER, label=f"encoder ({len(SEEDS)} training seeds)"),
               plt.Rectangle((0, 0), 1, 1, color=COLOR_GREEDY, label="LLM, greedy (1 run)"),
               plt.Rectangle((0, 0), 1, 1, color=COLOR_THINKING, label=f"LLM, thinking ({len(GEN_SEEDS)} gen seeds)")]
    axes[0].legend(handles=handles, fontsize=8, frameon=False, ncol=3, loc="upper left")
    fig.suptitle(f"{metric}: best encoder vs LLMs (QA4RE prompt, fixed test sets)", fontsize=11)
    fig.tight_layout()
    path = os.path.join(EXP_OUTPUT_DIR, f"best_encoder_vs_decoder_{metric}.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Info] Saved {path}")


def plot_simple_effects(con_all, metric):
    """各要因の単純効果(他の2要因を固定したときの差)を95%CIで並べる。ばらつき方が交互作用の大きさ。"""
    scale = 100 if metric == "accuracy" else 1
    fams = [f"simple_{f}" for f in FACTORS]
    fig, axes = plt.subplots(len(fams), len(TESTS), figsize=(12, 10), sharex="row")
    for i, fam in enumerate(fams):
        for j, test in enumerate(TESTS):
            ax = axes[i, j]
            sub = con_all[(con_all.metric == metric) & (con_all.test == test)
                          & (con_all.family == fam)].reset_index(drop=True)
            y = np.arange(len(sub))[::-1]
            sig = sub["p_holm"] < .05
            ax.hlines(y, sub["ci_lo"] * scale, sub["ci_hi"] * scale, color=COLOR_PRETRAIN["CPT"], lw=2)
            ax.scatter(sub["diff"] * scale, y, s=36, zorder=3,
                       facecolor=np.where(sig, COLOR_PRETRAIN["CPT"], "white"),
                       edgecolor=COLOR_PRETRAIN["CPT"], linewidths=1.5)
            ax.axvline(0, color=COLOR_INK, lw=0.8, ls="--")
            ax.set_yticks(y, sub["contrast"].str.replace(r"^\w+: ", "", regex=True), fontsize=7)
            ax.grid(axis="x", color="#e5e5e5", lw=0.6)
            ax.spines[["top", "right"]].set_visible(False)
            if i == 0:
                ax.set_title(TEST_LABEL[test], fontsize=9, color=COLOR_INK)
            if j == 0:
                ax.set_ylabel(fam.replace("simple_", ""), fontsize=10)
            if i == len(fams) - 1:
                ax.set_xlabel("Difference (pt)" if metric == "accuracy" else "Difference (MCC)")
    fig.suptitle(f"{metric}: simple effects with 95% CI (filled = Holm p<.05 within factor)", fontsize=11)
    fig.tight_layout()
    path = os.path.join(EXP_OUTPUT_DIR, f"simple_effects_{metric}.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Info] Saved {path}")


# ============================================================================
#  レポート
# ============================================================================
def stars(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


def report(title, metric, aov, con, notag, mse, df_res):
    scale, unit = (100, "pt") if metric == "accuracy" else (1, "")
    print("=" * 90)
    print(f"  {title} / {metric}")
    print("=" * 90)
    print(f"[分散分析] 12構成 x {len(SEEDS)} seed, ブロックなし, 残差SD = {np.sqrt(mse) * scale:.2f}{unit}"
          f" (df={df_res:.0f})")
    print(f"  {'term':28s}{'df':>3s}{'F':>9s}{'p':>11s}{'p_holm':>11s}{'eta2_G':>9s}{'p(seed block)':>15s}")
    for r in aov.itertuples():
        print(f"  {r.term:28s}{r.df:>3d}{r.F:>9.3f}{r.p:>11.4g}{r.p_holm:>11.4g} {stars(r.p_holm):<3s}"
              f"{r.eta2_G:>6.3f}{r.p_seed_block:>15.4g}")
    for fam in ["main", "interaction", "interaction_by_method",
                "simple_strategy", "simple_method", "simple_pretrain"]:
        sub = con[con.family == fam]
        print(f"\n[{fam}] (Holm within family, n={len(sub)})")
        for r in sub.itertuples():
            print(f"  {r.contrast:62s}{r.diff * scale:>+8.2f} [{r.ci_lo * scale:+.2f}, {r.ci_hi * scale:+.2f}]"
                  f"  p={r.p:.3g} holm={r.p_holm:.3g} {stars(r.p_holm)}")
    print("\n[notag - CPT] (Welch, Holm over 6)")
    for r in notag.itertuples():
        print(f"  {r.cell:10s}{r.diff * scale:>+8.2f} [{r.ci_lo * scale:+.2f}, {r.ci_hi * scale:+.2f}]"
              f"  p={r.p:.3g} holm={r.p_holm:.3g} {stars(r.p_holm)}")
    print()


class _Tee:
    """print()の出力を標準出力と同時にファイルへも書き出すための補助クラス(0013と同じ)。"""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)

    def flush(self):
        for s in self.streams:
            s.flush()


if __name__ == "__main__":
    labels = load_labels()
    df = collect_metrics(labels)
    df.to_csv(os.path.join(EXP_OUTPUT_DIR, "all_metrics_raw.csv"), index=False)
    summary = summarize(df)
    summary.to_csv(os.path.join(EXP_OUTPUT_DIR, "summary_by_config.csv"), index=False)
    print(f"[Info] Collected {len(df)} rows ({len(MODELS)} models x {len(SEEDS)} seeds x {len(TESTS)} tests)")

    aov_all, con_all, notag_all = [], [], []
    report_path = os.path.join(EXP_OUTPUT_DIR, "statistical_report.txt")
    with open(report_path, "w") as fh, contextlib.redirect_stdout(_Tee(sys.__stdout__, fh)):
        for metric in METRICS:
            for test in TESTS:
                d = df[df.test == test]
                main = d[d.pretrain.isin(MAIN_PRETRAINS)]
                aov, mse, df_res = anova(main, metric)
                con = contrasts(main, metric, mse, df_res)
                notag = notag_vs_cpt(d, metric)
                report(TEST_LABEL[test], metric, aov, con, notag, mse, df_res)
                aov_all.append(aov.assign(metric=metric, test=test))
                con_all.append(con.assign(metric=metric, test=test))
                notag_all.append(notag.assign(metric=metric, test=test))
    print(f"[Info] Saved {report_path}")

    con_all = pd.concat(con_all, ignore_index=True)
    pd.concat(aov_all, ignore_index=True).to_csv(os.path.join(EXP_OUTPUT_DIR, "anova.csv"), index=False)
    con_all.to_csv(os.path.join(EXP_OUTPUT_DIR, "contrasts.csv"), index=False)
    pd.concat(notag_all, ignore_index=True).to_csv(os.path.join(EXP_OUTPUT_DIR, "notag_vs_cpt.csv"), index=False)

    # ID→OODの落ち込み: 構成ごとの平均と、主解析と同じ3要因分散分析・対比をgapに対して行う
    gap = build_gap(df)
    gap.to_csv(os.path.join(EXP_OUTPUT_DIR, "gap_raw.csv"), index=False)
    gap_tab = gap_by_config(gap)
    gap_tab.to_csv(os.path.join(EXP_OUTPUT_DIR, "gap_by_config.csv"), index=False)
    gap_aov_all, gap_con_all, gap_notag_all = [], [], []
    gap_report_path = os.path.join(EXP_OUTPUT_DIR, "gap_report.txt")
    with open(gap_report_path, "w") as fh, contextlib.redirect_stdout(_Tee(sys.__stdout__, fh)):
        for metric in METRICS:
            for ood in OOD_TESTS:
                scale = 100 if metric == "accuracy" else 1
                title = f"Gap: {TEST_LABEL[ood]} - {TEST_LABEL[ID_TEST]}"
                t = gap_tab[(gap_tab.metric == metric) & (gap_tab.ood_test == ood)].sort_values("mean", ascending=False)
                print("=" * 90)
                print(f"  {title} / {metric}: 構成ごとの落ち込み(小さい順、gap != 0 のt検定、Holm 18構成)")
                for r in t.itertuples():
                    print(f"  {r.model:14s}{r.mean * scale:>+8.2f} [{r.ci_lo * scale:+.2f}, {r.ci_hi * scale:+.2f}]"
                          f"  SD={r.sd * scale:.2f}  holm={r.p_holm:.3g} {stars(r.p_holm)}")
                print()
                d = gap[gap.ood_test == ood]
                main = d[d.pretrain.isin(MAIN_PRETRAINS)]
                aov, mse, df_res = anova(main, metric)
                con = contrasts(main, metric, mse, df_res)
                notag = notag_vs_cpt(d, metric)
                report(title, metric, aov, con, notag, mse, df_res)
                gap_aov_all.append(aov.assign(metric=metric, ood_test=ood))
                gap_con_all.append(con.assign(metric=metric, ood_test=ood))
                gap_notag_all.append(notag.assign(metric=metric, ood_test=ood))
    print(f"[Info] Saved {gap_report_path}")
    pd.concat(gap_aov_all, ignore_index=True).to_csv(os.path.join(EXP_OUTPUT_DIR, "gap_anova.csv"), index=False)
    pd.concat(gap_con_all, ignore_index=True).to_csv(os.path.join(EXP_OUTPUT_DIR, "gap_contrasts.csv"), index=False)
    pd.concat(gap_notag_all, ignore_index=True).to_csv(
        os.path.join(EXP_OUTPUT_DIR, "gap_notag_vs_cpt.csv"), index=False)

    # decoder: encoderのベスト構成と並べる
    dec, parse_summary = collect_decoder_metrics(labels)
    dec.to_csv(os.path.join(EXP_OUTPUT_DIR, "decoder_metrics_raw.csv"), index=False)
    parse_summary.to_csv(os.path.join(EXP_OUTPUT_DIR, "decoder_parse_summary.csv"), index=False)
    sel = summary[(summary.test == BEST_SELECT[0]) & (summary.metric == BEST_SELECT[1])]
    best_model = sel.loc[sel["mean"].idxmax(), "model"]
    print(f"[Info] Best encoder ({BEST_SELECT[0]} {BEST_SELECT[1]}): {best_model}")
    print(f"[Info] Decoder unparsed answers: {parse_summary['n_unparsed'].sum()}, "
          f"truncated thinking: {parse_summary['n_truncated'].sum()}")

    for metric in METRICS:
        plot_gap(gap, gap_tab, metric)
        plot_best_encoder_vs_decoder(df, dec, best_model, metric)
        plot_all_models(df, summary, metric)
        plot_interaction(summary, metric)
        plot_simple_effects(con_all, metric)
