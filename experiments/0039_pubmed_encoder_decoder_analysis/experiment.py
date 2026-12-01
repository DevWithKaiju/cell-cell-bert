#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
experiments/0039_pubmed_encoder_decoder_analysis/experiment.py

PubMed test 300件(0035の分割)で、encoder(0037)とdecoder(0028、QA4RE)を比べる解析。学習・推論はしない。

decoderは0028でPubMed全800件(test_full)を生成済み。QA4REは学習を使わないので、0035のテスト300件を
idで切り出して使う(テスト300件はすべてtest_fullに入っていて、文面・ラベルも一致することを確かめる)。

  1. 指標: encoder 24条件(学習データ2 x 12構成、各10 seed)とdecoder 12モデル(greedyは1回、思考ありは生成seed 5)、
     OpenAI APIの8条件(0040、テスト300件を直接生成、各1回)のAccuracy・MCC・F1(陽性クラス)。
     decoderの読めない答えは不正解にする(0016/0029と同じ)。
  2. bootstrapの95%信頼区間: テスト300件を復元抽出し(全システムで同じ抽出 = paired)、
     複数runのシステムはrun(seed)も復元抽出して平均する。テストのばらつきと学習・生成のばらつきの両方を含む。
  3. paired bootstrapの比較(差の95%CIと両側p値、族ごとにHolm):
       - encoder_vs_decoder: 学習データごとのencoderのベスト構成(PubMed testのAccuracyの平均が最大) - 各decoder
       - train_data: 構成ごとの pubmed_semmed - pubmed(0038のWelchをテストのばらつき込みで見直す)
       - decoder_top: Accuracyの上位3 decoderどうし
       - encoder_vs_api: 学習データごとのencoderのベスト構成 - 各API条件
       - open_best_vs_api: 公開LLMのベスト(Accuracy最大) - 各API条件
  4. 図: encoderのベスト構成、decoder 12モデル、API 8条件(点推定 = runの平均、エラーバー = runのSD)。
     SDは学習seed(encoder 10)・生成seed(思考あり 5)のばらつきだけで、1回だけのシステムにはエラーバーがない。
     テストのばらつきを含む95%CIはsummary_bootstrap.csvとreport.txtにある。
     正例・負例それぞれの正解率(TPR・TNR、指標にも入れる)を並べた図はclass_recall.png。
  5. LoRA(0042 gemma-4-12B・0041 gemma-4-31B(grace)、lr 5e-5、学習データ2通り。学習seedは12Bが3、31Bが10)。
     31Bはmax_length 2048・SemMed 1200件で回し直した版(lr5e-05_len2048、2026-11-09に切り替え)。
     12Bの+SemMedはSemMed 1080件のまま(12Bは打ち切り)。
     PubMed test・SemMed testの両方に入れる。システム名はlora12b:<学習データ>、lora31b:<学習データ>。
     比較: lora_vs_zeroshot(各LoRA - 同じベースのゼロショット)、lora_train_data(サイズごとに+SemMed - PubMedのみ)、
     lora_size(学習データごとに31B - 12B)、encoder_vs_lora(学習データが同じencoderのベスト構成 - 各LoRA)、
     lora31b_vs_top_llm(31BのLoRA - 公開LLMのベスト、- APIのベスト)。
     31Bの追加(2026-11-08)でbootstrapの乱数の消費順が変わったので、他のシステムのCIも少し動いている。
  --no_lora_figures: 図だけLoRAを除いて<出力先>/no_lora/に描く(学会要旨用、2026-11-06)。LoRAも読み込んで
     同じ計算をするので、CSV・report.txtと図の値は通常の実行と同じ(bootstrapの乱数の消費も変わらない)。

SemMed test 300件(0037・0028と同じfixed_splitのSemMed test)でも同じ解析をして、outputs/.../semmed/に出す。
  - decoderは0028でSemMed testをそのまま生成しているので、行の並びは同じ(文面・ラベルの一致を確かめる)。
  - APIは0040の--test semmedで生成したSemMed testの結果を使う(2026-11-05に追加)。
  - encoderのベスト構成は、そのテスト(SemMed)のAccuracyの平均で選び直す。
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
EXP_OUTPUT_DIR = os.path.join(OUTPUTS_DIR, "0039_pubmed_encoder_decoder_analysis")
DATA_ROOT = os.environ.get("DATASET_DIR", os.path.join(PROJECT_ROOT, "data"))
FULL_TEST_PATH = os.path.join(DATA_ROOT, "fixed_split", "split22_train1200_test300", "pubmed",
                              "test_full_replacement.csv")


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(PROJECT_ROOT, "experiments", rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# 0038: 0037のラベル・予測の読み込みと定数。0029(0038経由): decoderの一覧・出力先・答えの読み取り・Holm
a0038 = _load("ft_pubmed_main_analysis_0038", "0038_ft_pubmed_main_analysis/experiment.py")
a0029 = a0038.a0029

N_BOOT = 10000
BOOT_SEED = 0
# tpr = 正例(ラベル1)の正解率(再現率)、tnr = 負例(ラベル0)の正解率(特異度)
METRICS = ["accuracy", "mcc", "f1", "tpr", "tnr"]
METRIC_LABEL = {"accuracy": "Accuracy", "mcc": "MCC", "f1": "F1 (positive)",
                "tpr": "TPR (recall on label 1)", "tnr": "TNR (recall on label 0)"}
BAR_METRICS = ["accuracy", "mcc", "f1"]   # 1指標1枚の棒グラフ。tpr/tnrは並べた図(plot_class_recall)にする
SEEDS = a0038.SEEDS_ALL
TRAIN_DATA = a0038.TRAIN_DATA
TRAIN_LABEL = a0038.TRAIN_LABEL
MODELS = a0038.MODELS
BEST_SELECT_METRIC = "accuracy"
N_TOP_DECODERS = 3
COLOR_TRAIN = a0038.COLOR_TRAIN
COLOR_INK = a0029.COLOR_INK
# 論文の図で統一する配色(0038のCOLOR_TRAINの注を参照): encoder青、LoRA緑(学習データで明度)、
# 公開LLM橙(greedyは明るく、thinkingは濃く)、APIは灰。LoRAの12Bと31Bは斜線の有無で分ける
COLOR_LORA = {"pubmed": "#94d6c2", "pubmed_semmed": "#009E73"}
LORA_HATCH = {"31b": ""}
COLOR_GREEDY = "#f5d48a"
COLOR_THINKING = "#E69F00"
COLOR_API = "#8c8c8c"
# TPR/TNRはラベルの区別なので、系統の色相(青・緑・黄〜橙・灰)と被らない赤〜紫系にする(2026-11-19、ユーザー依頼。
# 以前は無彩色の濃淡)。彩度を落とした紫とローズ(色相も明るさも離す、2026-11-19に朱色・赤紫から変更)
COLOR_TPR, COLOR_TNR = "#7B6AA8", "#E3A1A1"
# 0029の11モデルに、Qwen3.8-27Bの思考なし(grace 0028の--array=3、enable_thinking=False、greedy 1回)を足す
# 2026-11-17: gemma-4-31Bの思考あり(grace 0028の--array=10-14、enable_thinking=True、生成seed 5)も足す(ユーザー判断、
# 取ったdecoderは全部入れる)
DECODER_MODELS = a0029.DECODER_MODELS + [("Qwen_Qwen3.8-27B", "grace", False),
                                         ("google_gemma-4-31B-it-thinking", "grace", True)]
# LoRA。12Bは0042(creator)、31Bは0041(grace、隣のdecoder_eval_grace repoに出力)。どちらもlr 5e-5
# (12Bのlr 1e-4は+SemMedのseed 22が発散したので回し直した)。baseはゼロショットの比較相手(0028)
# 31Bは長さの上限2048・SemMed 1200件・10 seedで回し直した版(2026-11-09)。旧版(len1024、SemMed 1080件、3 seed)は
# lr5e-05_len1024/に残っている。0041の20 runが揃うまで、この解析は結果ファイルが無いので止まる
# 2026-11-19: 12Bは論文の比較に不要(ユーザー判断)なので外した。結果は0042に残っている
LORAS = {
    "31b": dict(dir=os.path.join(OUTPUTS_DIR,  # 公開版: 0041の出力もこのrepoのoutputs/に置く
                                 "0041_lora_gemma31b_pubmed", "lr5e-05_len2048"),
                base="google_gemma-4-31B-it", label="gemma-4-31B LoRA",
                seeds=[22, 24, 42, 57, 75, 11, 33, 66, 88, 99]),
}
TESTS = a0038.TESTS
TEST_NAME = {"pubmed": "PubMed", "semmed": "SemMed"}
# PubMedはこれまでどおり直下、SemMedはsemmed/に出す
OUT_DIRS = {"pubmed": EXP_OUTPUT_DIR, "semmed": os.path.join(EXP_OUTPUT_DIR, "semmed")}
# OpenAI API(0040)。テスト300件を直接生成しているので、行はPubMed test(R形式)と同じ並び
API_DIR = os.path.join(OUTPUTS_DIR, "0040_decoder_gpt_api_pubmed")
# 2026-11-17: 思考ありの生成seedを5 -> 10、APIを1回 -> 10回にそろえた(ユーザー判断)。0029のGEN_SEEDS(5個)は0029の解析用に残す
THINK_GEN_SEEDS = [22, 24, 42, 57, 75, 11, 33, 66, 88, 99]
# APIの条件ごとの回数。gpt-4o(temperature 0で決定的)とgpt-6-astra-medium(既定のastraとほぼ同じ)は1回のまま。
# 0回目はresults.csv、r回目(1〜9)はresults_rep{r}.csv(0040の--rep)
# 2026-11-19: gpt-6-astra-mediumは既定のastraとほぼ同じ(Accuracy 0.840 vs 0.843)なので既定のみ、gpt-4oも外した(ユーザー判断)
API_REPS_SINGLE = set()
API_N_REPS = 10
API_CONDITIONS = ["gpt-6-astra", "gpt-6.1-sol", "gpt-6.1-terra", "gpt-6-luna", "gpt-5", "gpt-5-mini"]


# ============================================================================
#  1. 予測の読み込み
# ============================================================================
def load_encoder_preds(labels, test):
    """{(train_data, model): (runs x 300)の予測}。行はそのテスト(R形式とB形式で同じ並び)。"""
    preds = {}
    for td in TRAIN_DATA:
        for model in MODELS:
            strategy = model.split("-")[0]
            y = labels[strategy][test]["label"].to_numpy().astype(int)
            runs = []
            for seed in SEEDS:
                run_dir = os.path.join(a0038.RUN_DIR_0037, td, model, str(seed))
                runs.append(a0029.read_pred(run_dir, test, len(y)))
            preds[(td, model)] = np.vstack(runs)
    return preds


def test_positions(test_df):
    """PubMed test 300件の、test_full(800件、0028の行順)での位置。文面・ラベルの一致も確かめる。"""
    full = pd.read_csv(FULL_TEST_PATH, dtype={"id": str})
    if len(full) != 800 or not full["id"].is_unique:
        raise ValueError(f"Unexpected test_full: n={len(full)}")
    pos = pd.Series(np.arange(len(full)), index=full["id"])
    missing = set(test_df["id"]) - set(full["id"])
    if missing:
        raise ValueError(f"{len(missing)} test ids are not in test_full")
    idx = pos.loc[test_df["id"]].to_numpy()
    if not (np.array_equal(full["label"].to_numpy()[idx], test_df["label"].to_numpy())
            and np.array_equal(full["sentence"].to_numpy()[idx], test_df["sentence"].to_numpy())):
        raise ValueError("Sentences or labels of the test rows differ from test_full")
    return full, idx


def load_decoder_preds(test_df):
    """{model: (runs x 300)の予測}と、読み取りの集計。入力はR形式(0028と同じ)。"""
    full, idx = test_positions(test_df)
    y_full = full["label"].to_numpy().astype(int)
    preds, parse_rows = {}, []
    for model, where, thinking in DECODER_MODELS:
        files = ([(g, f"results_genseed{g}.csv") for g in THINK_GEN_SEEDS] if thinking else [(0, "results.csv")])
        runs = []
        for gen_seed, fname in files:
            path = os.path.join(a0029.DECODER_DIRS[where], model, "pubmed", fname)
            # outputは文字列で読む(空の行があると列全体が浮動小数になるため。0016と同じ)
            res = pd.read_csv(path, dtype={"output": str}, encoding="utf-8-sig")
            if (len(res) != len(full) or not np.array_equal(res["label"].to_numpy().astype(int), y_full)
                    or not np.array_equal(res["sentence"].to_numpy(), full["sentence"].to_numpy())):
                raise ValueError(f"Rows do not match test_full: {path}")
            pred = res["output"].fillna("").apply(
                a0029.decoder_result_analysis_0016.parse_prediction).to_numpy(copy=True)[idx]
            y = y_full[idx]
            bad = pred == -1
            pred[bad] = 1 - y[bad]   # 読めない答えは不正解にする
            parse_rows.append(dict(model=model, thinking=thinking, gen_seed=gen_seed, n=len(y),
                                   n_unparsed=int(bad.sum())))
            runs.append(pred)
        preds[model] = np.vstack(runs)
    return preds, pd.DataFrame(parse_rows)


def load_decoder_preds_semmed(test_df):
    """SemMed test用。0028はSemMed testをそのまま生成しているので、行の並びがtest_dfと同じことを確かめて使う。"""
    y = test_df["label"].to_numpy().astype(int)
    preds, parse_rows = {}, []
    for model, where, thinking in DECODER_MODELS:
        files = ([(g, f"results_genseed{g}.csv") for g in THINK_GEN_SEEDS] if thinking else [(0, "results.csv")])
        runs = []
        for gen_seed, fname in files:
            path = os.path.join(a0029.DECODER_DIRS[where], model, "semmed", fname)
            res = pd.read_csv(path, dtype={"output": str}, encoding="utf-8-sig")
            if (len(res) != len(test_df) or not np.array_equal(res["label"].to_numpy().astype(int), y)
                    or not np.array_equal(res["sentence"].to_numpy(), test_df["sentence"].to_numpy())):
                raise ValueError(f"Rows do not match SemMed test: {path}")
            pred = res["output"].fillna("").apply(
                a0029.decoder_result_analysis_0016.parse_prediction).to_numpy(copy=True)
            bad = pred == -1
            pred[bad] = 1 - y[bad]   # 読めない答えは不正解にする
            parse_rows.append(dict(model=model, thinking=thinking, gen_seed=gen_seed, n=len(y),
                                   n_unparsed=int(bad.sum())))
            runs.append(pred)
        preds[model] = np.vstack(runs)
    return preds, pd.DataFrame(parse_rows)


def load_lora_preds(test_df, test):
    """{"lora<size>:<train_data>": (seed数 x 300)の予測}と、読み取りの集計。id・文面・ラベルの並びがtest_dfと同じことを確かめる。"""
    y = test_df["label"].to_numpy().astype(int)
    preds, parse_rows = {}, []
    for size, td in itertools.product(LORAS, TRAIN_DATA):
        runs = []
        for seed in LORAS[size]["seeds"]:
            path = os.path.join(LORAS[size]["dir"], td, f"seed{seed}", test, "results.csv")
            res = pd.read_csv(path, dtype={"id": str, "output": str}, encoding="utf-8-sig")
            if (not np.array_equal(res["id"].to_numpy(), test_df["id"].to_numpy())
                    or not np.array_equal(res["label"].to_numpy().astype(int), y)
                    or not np.array_equal(res["sentence"].to_numpy(), test_df["sentence"].to_numpy())):
                raise ValueError(f"Rows do not match {test} test: {path}")
            pred = res["output"].fillna("").apply(
                a0029.decoder_result_analysis_0016.parse_prediction).to_numpy(copy=True)
            bad = pred == -1
            pred[bad] = 1 - y[bad]   # 読めない答えは不正解にする
            parse_rows.append(dict(model=f"lora{size}:{td}", thinking=False, gen_seed=seed, n=len(y),
                                   n_unparsed=int(bad.sum())))
            runs.append(pred)
        preds[f"lora{size}:{td}"] = np.vstack(runs)
    return preds, pd.DataFrame(parse_rows)


def load_api_preds(test_df, test):
    """{条件: (回数 x 300)の予測}と、読み取りの集計。idの並びとラベルがそのテストと同じことを確かめる。
    回数はAPI_REPS_SINGLEの条件が1回、それ以外がAPI_N_REPS回(ファイルが無ければ止まる)。"""
    y = test_df["label"].to_numpy().astype(int)
    preds, parse_rows = {}, []
    for cond in API_CONDITIONS:
        runs = []
        for r in range(1 if cond in API_REPS_SINGLE else API_N_REPS):
            path = os.path.join(API_DIR, cond, test, "results.csv" if r == 0 else f"results_rep{r}.csv")
            res = pd.read_csv(path, dtype={"id": str, "output": str}, encoding="utf-8-sig")
            if (not np.array_equal(res["id"].to_numpy(), test_df["id"].to_numpy())
                    or not np.array_equal(res["label"].to_numpy().astype(int), y)):
                raise ValueError(f"Rows do not match {test} test: {path}")
            pred = res["output"].fillna("").apply(
                a0029.decoder_result_analysis_0016.parse_prediction).to_numpy(copy=True)
            bad = pred == -1
            pred[bad] = 1 - y[bad]   # 読めない答えは不正解にする
            parse_rows.append(dict(model=f"api:{cond}", thinking=None, gen_seed=r, n=len(y),
                                   n_unparsed=int(bad.sum())))
            runs.append(pred)
        preds[cond] = np.vstack(runs)
    return preds, pd.DataFrame(parse_rows)


# ============================================================================
#  2. 指標とbootstrap
# ============================================================================
def metrics_from_counts(tp, fp, fn, tn):
    """混同行列の数(配列可)からAccuracy・MCC・F1。分母が0のときは0(sklearnのzero_divisionと同じ扱い)。"""
    n = tp + fp + fn + tn
    acc = (tp + tn) / n
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = np.divide(tp * tn - fp * fn, den, out=np.zeros_like(den, dtype=float), where=den > 0)
    f1_den = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, f1_den, out=np.zeros_like(f1_den, dtype=float), where=f1_den > 0)
    tpr = np.divide(tp, tp + fn, out=np.zeros_like(n, dtype=float), where=(tp + fn) > 0)
    tnr = np.divide(tn, tn + fp, out=np.zeros_like(n, dtype=float), where=(tn + fp) > 0)
    return {"accuracy": acc, "mcc": mcc, "f1": f1, "tpr": tpr, "tnr": tnr}


def run_metrics(pred, y, weights):
    """weights: (B x 300)の各項目の重み(復元抽出の回数)。返り値: 指標ごとの(B x runs)。"""
    pos, neg = (y == 1).astype(float), (y == 0).astype(float)
    p1 = (pred == 1).astype(float).T   # (300 x runs)
    p0 = 1.0 - p1
    tp = weights @ (p1 * pos[:, None])
    fp = weights @ (p1 * neg[:, None])
    fn = weights @ (p0 * pos[:, None])
    tn = weights @ (p0 * neg[:, None])
    return metrics_from_counts(tp, fp, fn, tn)


def point_estimate(pred, y):
    """runごとの指標の平均(encoderの10 seed平均、思考ありの生成seed 5平均と同じ定義)。"""
    m = run_metrics(pred, y, np.ones((1, len(y))))
    return {k: float(v.mean()) for k, v in m.items()}


def bootstrap(pred, y, item_weights, rng):
    """指標ごとの(B,)のbootstrap分布。項目の抽出は全システム共通、runの抽出はシステムごと。"""
    m = run_metrics(pred, y, item_weights)
    n_runs = pred.shape[0]
    if n_runs == 1:
        return {k: v[:, 0] for k, v in m.items()}
    run_w = rng.multinomial(n_runs, np.full(n_runs, 1 / n_runs), size=item_weights.shape[0]) / n_runs
    return {k: (v * run_w).sum(axis=1) for k, v in m.items()}


def boot_p(diff):
    """paired bootstrapの両側p値(差が0の側にあるbootstrap標本の割合 x 2、+1補正)。"""
    b = len(diff)
    lo = (np.sum(diff <= 0) + 1) / (b + 1)
    hi = (np.sum(diff >= 0) + 1) / (b + 1)
    return min(1.0, 2 * min(lo, hi))


def compare(family, a_name, b_name, point, boot):
    rows = []
    for metric in METRICS:
        diff = boot[a_name][metric] - boot[b_name][metric]
        rows.append(dict(family=family, a=a_name, b=b_name, metric=metric,
                         diff=point[a_name][metric] - point[b_name][metric],
                         ci_lo=float(np.percentile(diff, 2.5)), ci_hi=float(np.percentile(diff, 97.5)),
                         p=boot_p(diff)))
    return rows


# ============================================================================
#  図
# ============================================================================
# ============================================================================
#  表(図と同じ数値を「平均 ± SD」で。CSV・LaTeX(booktabs)・Markdownを出す)
# ============================================================================
TABLE_METRICS = ["accuracy", "mcc", "f1", "tpr", "tnr"]
TABLE_METRICS_MAIN = ["accuracy", "mcc"]
TABLE_METRIC_HEAD = {"accuracy": "Accuracy", "mcc": "MCC", "f1": "F1", "tpr": "TPR", "tnr": "TNR"}


def fmt_mean_sd(mean, sd, n_runs):
    """1 runのシステムはSDがないので平均だけ書く。"""
    if n_runs > 1:
        if not np.isfinite(sd):
            raise ValueError(f"SD is missing for a system with {n_runs} runs")
        return f"{mean:.3f} ± {sd:.3f}"
    return f"{mean:.3f}"


def system_label(name):
    """system名(enc:pubmed:R-ENT-CPT など)を表の(グループ, 名前)にする。"""
    kind, rest = name.split(":", 1)
    if kind == "enc":
        td, model = rest.split(":")
        return f"Encoder ({TRAIN_LABEL[td]})", model
    if kind.startswith("lora"):
        return "LoRA", f"{LORAS[kind[4:]]['label']} ({TRAIN_LABEL[rest]})"
    if kind == "dec":
        return "Open LLM (QA4RE)", rest.split("_", 1)[1]   # 図と同じく組織名を外す
    if kind == "api":
        return "OpenAI API (QA4RE)", rest
    raise ValueError(f"Unknown system kind: {name}")


def write_table(rows, cols, path_base, caption):
    """rowsは dict(group, name, n_runs, <col>=文字列) のlist。colsは(列キー, 見出し)。CSV・.tex・.mdを書く。"""
    df = pd.DataFrame(rows).drop(columns="_td", errors="ignore")   # _tdは本文用の表を作るための内部の列
    df.to_csv(path_base + ".csv", index=False)
    heads = ["System", "Runs"] + [h for _, h in cols]
    md = [f"<!-- {caption} -->", "| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    tex = ["\\begin{table}[t]", "\\centering", "\\small", f"\\caption{{{caption}}}",
           "\\begin{tabular}{l r " + "c " * len(cols) + "}", "\\toprule",
           " & ".join(heads) + " \\\\", "\\midrule"]
    prev = None
    for r in rows:
        if r["group"] != prev:
            md.append(f"| **{r['group']}** |" + " |" * (len(heads) - 1))
            if prev is not None:
                tex.append("\\midrule")
            tex.append(f"\\multicolumn{{{len(heads)}}}{{l}}{{\\textit{{{r['group']}}}}} \\\\")
            prev = r["group"]
        cells = [str(r["name"]), str(r["n_runs"])] + [r[k] for k, _ in cols]
        md.append("| " + " | ".join(cells) + " |")
        tex.append(" & ".join(c.replace("±", "$\\pm$").replace("_", "\\_") for c in cells) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    with open(path_base + ".md", "w") as fh:
        fh.write("\n".join(md) + "\n")
    with open(path_base + ".tex", "w") as fh:
        fh.write("\n".join(tex) + "\n")
    print(f"[Info] Saved {path_base}.csv/.md/.tex")


def write_system_table(summary, order, test, out_dir, best):
    """全システム × 5指標(平均 ± SD over runs)。orderは表に並べるsystem名の順。"""
    s = summary.set_index(["system", "metric"])
    rows = []
    for name in order:
        group, label = system_label(name)
        n = int(s.loc[(name, "accuracy"), "n_runs"])
        rows.append(dict(group=group, name=label, n_runs=n, _td=group[len("Encoder ("):-1] if name.startswith("enc:") else None,
                         **{k: fmt_mean_sd(s.loc[(name, k), "point"], s.loc[(name, k), "sd_runs"], n)
                            for k in TABLE_METRICS}))
    write_table(rows, [(k, TABLE_METRIC_HEAD[k]) for k in TABLE_METRICS],
                os.path.join(out_dir, "table_all_systems"),
                f"Performance on {TEST_NAME[test]} test (n=300). Mean $\\pm$ SD over runs; "
                f"single-run systems show the value only.")
    # 本文用はAccuracyとMCCだけ(2026-11-19、ユーザー判断)。5指標の版はSI用。
    # encoderの全12構成は0038の表にあるので、本文用は学習データごとのベスト構成だけにする
    keep = {f"enc:{td}:{m}" for td, m in best.items()}
    rows = [r for name, r in zip(order, rows) if not name.startswith("enc:") or name in keep]
    for r in rows:
        if r["group"].startswith("Encoder"):
            r["group"] = "Encoder (best configuration)"
            r["name"] = f"{r['name']} ({r.pop('_td')})"
    write_table(rows, [(k, TABLE_METRIC_HEAD[k]) for k in TABLE_METRICS_MAIN],
                os.path.join(out_dir, "table_all_systems_main"),
                f"Performance on {TEST_NAME[test]} test (n=300). Mean $\\pm$ SD over runs; "
                f"single-run systems show the value only.")


def draw_run_points(ax, xs, names, metric, by_run, width):
    """runが2つ以上のシステムに、runごとの値を点で重ねる(2026-11-17、ユーザー依頼)。by_runがNoneなら何もしない。
    横位置は棒の幅の中で決まった乱数でずらす(毎回同じ図になるよう固定seed)。"""
    if by_run is None:
        return
    rng = np.random.default_rng(0)
    for x0, name in zip(xs, names):
        vals = np.asarray(by_run[name][metric])
        if len(vals) < 2:
            continue
        jitter = rng.uniform(-width * 0.3, width * 0.3, size=len(vals))
        ax.scatter(x0 + jitter, vals, s=5, color="#333333", alpha=0.55, linewidths=0, zorder=4)


def label_tops(s, names, metric, by_run):
    """数値ラベルを置く高さ。平均+SDと、点を描くときはrunの最大値の高い方(ラベルが点に重ならないように)。"""
    tops = (s["point"] + s["sd_runs"].fillna(0)).to_numpy(copy=True)
    if by_run is not None:
        tops = np.maximum(tops, [np.max(by_run[n][metric]) for n in names])
    return tops


def layout(best, dec_order, api_order, show_lora):
    """図の並び(encoderのベスト、LoRA、公開LLM、API)。返り値: 名前、x軸の表示、色、区切り線の位置。"""
    thinking = {m: t for m, _, t in DECODER_MODELS}
    lora_tds = list(itertools.product(LORAS, TRAIN_DATA)) if show_lora else []
    names = ([f"enc:{td}:{best[td]}" for td in TRAIN_DATA] + [f"lora{size}:{td}" for size, td in lora_tds]
             + [f"dec:{m}" for m in dec_order] + [f"api:{c}" for c in api_order])
    labels = ([f"{best[td]}\n({TRAIN_LABEL[td]})" for td in TRAIN_DATA]
              + [f"{LORAS[size]['label']}\n({TRAIN_LABEL[td]})" for size, td in lora_tds]
              + [m.split("_", 1)[1] for m in dec_order] + api_order)
    colors = ([COLOR_TRAIN[td] for td in TRAIN_DATA] + [COLOR_LORA[td] for _, td in lora_tds]
              + [COLOR_THINKING if thinking[m] else COLOR_GREEDY for m in dec_order] + [COLOR_API] * len(api_order))
    hatches = [""] * len(TRAIN_DATA) + [LORA_HATCH[size] for size, _ in lora_tds] + [""] * (len(dec_order)
                                                                                          + len(api_order))
    bounds = [len(TRAIN_DATA)] + ([len(TRAIN_DATA) + len(lora_tds)] if lora_tds else [])
    if api_order:
        bounds.append(len(TRAIN_DATA) + len(lora_tds) + len(dec_order))
    return names, labels, colors, hatches, bounds


def plot_best_vs_decoder(summary, best, dec_order, api_order, metric, test, out_dir, show_lora, by_run=None):
    names, labels, colors, hatches, bounds = layout(best, dec_order, api_order, show_lora)
    s = summary[summary.metric == metric].set_index("system").loc[names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(15, 4.8))
    plt.rcParams["hatch.color"] = "white"
    bars = ax.bar(x, s["point"], width=0.75, color=colors, edgecolor="white", linewidth=2, zorder=2)
    for bar, h in zip(bars, hatches):
        bar.set_hatch(h)
    # エラーバーはrunのSD(1回だけのシステムはNaNなので描かれない)
    multi = s["sd_runs"].notna().to_numpy()
    ax.errorbar(x[multi], s["point"][multi], yerr=s["sd_runs"][multi].to_numpy(), fmt="none",
                ecolor=COLOR_INK, capsize=3, lw=1, zorder=3)
    draw_run_points(ax, x, names, metric, by_run, 0.75)
    tops = label_tops(s, names, metric, by_run)
    for i, v in enumerate(s["point"]):
        ax.text(i, tops[i] + 0.015, f"{v:.3f}", ha="center", fontsize=7, color=COLOR_INK)
    for b in bounds:
        ax.axvline(b - 0.5, color=COLOR_INK, lw=0.8)
    # 左右の余白を棒の幅に合わせて固定する(自動だと左端に空きが出る)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylim(0, 1)
    ax.set_ylabel(METRIC_LABEL[metric])
    ax.set_xticks(x, labels, rotation=60, ha="right", fontsize=8)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR_TRAIN[td], label=f"encoder: {TRAIN_LABEL[td]} (10 seeds)")
               for td in TRAIN_DATA]
    if show_lora:
        handles += [plt.Rectangle((0, 0), 1, 1, fc=COLOR_LORA[td], ec="white", hatch=LORA_HATCH[size],
                                  label=f"LLM LoRA: {TRAIN_LABEL[td]} ({len(v['seeds'])} seeds)")
                    for size, v in LORAS.items() for td in TRAIN_DATA]
    handles += [plt.Rectangle((0, 0), 1, 1, color=COLOR_GREEDY, label="LLM, no thinking (1 run)"),
                plt.Rectangle((0, 0), 1, 1, color=COLOR_THINKING,
                              label=f"LLM, thinking ({len(THINK_GEN_SEEDS)} seeds)")]
    if api_order:
        single = f"; {', '.join(sorted(API_REPS_SINGLE))}: 1 run" if API_REPS_SINGLE else ""
        handles.append(plt.Rectangle((0, 0), 1, 1, color=COLOR_API, label=f"OpenAI API ({API_N_REPS} runs{single})"))
    # 凡例は棒に重ならないよう、図の上(タイトルの下)に置く
    ax.legend(handles=handles, fontsize=7, frameon=False, ncol=(len(handles) + 1) // 2, loc="lower center",
              bbox_to_anchor=(0.5, 1.0))
    # 論文の図なのでタイトルは付けない(説明はキャプションに書く、2026-11-19)
    fig.tight_layout()
    path = os.path.join(out_dir, f"best_encoder_vs_decoder_{metric}.png")
    fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[Info] Saved {path}")


def plot_class_recall(summary, best, dec_order, api_order, test, out_dir, show_lora, by_run=None):
    """正例・負例それぞれの正解率(TPR・TNR)を、システムごとに並べた棒で描く。エラーバーはrunのSD。"""
    names, labels, _, _, bounds = layout(best, dec_order, api_order, show_lora)
    x = np.arange(len(names))
    w = 0.38
    fig, ax = plt.subplots(figsize=(15, 4.8))
    for off, metric, color in [(-w / 2, "tpr", COLOR_TPR), (w / 2, "tnr", COLOR_TNR)]:
        s = summary[summary.metric == metric].set_index("system").loc[names]
        ax.bar(x + off, s["point"], width=w, color=color, edgecolor="white", linewidth=1,
               label=METRIC_LABEL[metric], zorder=2)
        multi = s["sd_runs"].notna().to_numpy()
        ax.errorbar((x + off)[multi], s["point"][multi], yerr=s["sd_runs"][multi].to_numpy(), fmt="none",
                    ecolor=COLOR_INK, capsize=2, lw=0.8, zorder=3)
        draw_run_points(ax, x + off, names, metric, by_run, w)
        tops = label_tops(s, names, metric, by_run)
        for i, v in enumerate(s["point"]):
            ax.text(x[i] + off, tops[i] + 0.015, f"{v:.2f}", ha="center", fontsize=6, color=COLOR_INK)
    for b in bounds:
        ax.axvline(b - 0.5, color=COLOR_INK, lw=0.8)
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Recall within each label")
    ax.set_xticks(x, labels, rotation=60, ha="right", fontsize=8)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    # 論文の図なのでタイトルは付けない(説明はキャプションに書く、2026-11-19)
    fig.tight_layout()
    path = os.path.join(out_dir, "class_recall.png")
    fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[Info] Saved {path}")


def plot_abstract(summary, best, dec_order, api_order, test, out_dir, lora_size, by_run=None):
    """要旨用のAccuracyの棒グラフ。encoderのベスト(学習データ別)、LoRA(lora_size、Noneなら描かない)、
    公開LLMのベスト、APIのベストを1本ずつ並べ、学習データを足したときの差を矢印で示す。エラーバーはrunのSD。
    出力はabstract_accuracy.png(LoRAは31B、またはLoRAなし)。
    capsuleに日本語フォントがないため、図中の文字は英語。"""
    show_lora = lora_size is not None
    bars = [(f"enc:{td}:{best[td]}", "Encoder" + ("\n+ SemMed" if td == "pubmed_semmed" else ""),
             COLOR_TRAIN[td]) for td in TRAIN_DATA]
    if show_lora:
        lora_name = "LoRA"
        bars += [(f"lora{lora_size}:{td}", lora_name + ("\n+ SemMed" if td == "pubmed_semmed" else ""),
                  COLOR_LORA[td]) for td in TRAIN_DATA]
    open_llm = dec_order[0]
    thinking = {m: t for m, _, t in DECODER_MODELS}
    bars.append((f"dec:{open_llm}", f"Open LLM\n({open_llm.split('_', 1)[1].removesuffix('-thinking')})",
                 COLOR_THINKING if thinking[open_llm] else COLOR_GREEDY))
    if api_order:
        bars.append((f"api:{api_order[0]}", f"API LLM\n({api_order[0]})", COLOR_API))
    names = [b[0] for b in bars]
    s = summary[summary.metric == "accuracy"].set_index("system").loc[names]
    x = np.arange(len(bars))
    fig, ax = plt.subplots(figsize=(1.15 * len(bars) + 0.8, 3.6))
    ax.bar(x, s["point"], width=0.72, color=[b[2] for b in bars], zorder=2)
    multi = s["sd_runs"].notna().to_numpy()
    ax.errorbar(x[multi], s["point"][multi], yerr=s["sd_runs"][multi].to_numpy(), fmt="none",
                ecolor=COLOR_INK, capsize=4, lw=1.2, zorder=3)
    draw_run_points(ax, x, names, "accuracy", by_run, 0.72)
    tops = label_tops(s, names, "accuracy", by_run)
    for i, v in enumerate(s["point"]):
        ax.text(i, tops[i] + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=10,
                fontweight="bold", color=COLOR_INK)
    # 学習データにSemMedを足したときの差(PubMedのみ → +SemMed)を矢印で示す
    pairs = [(0, 1, COLOR_TRAIN["pubmed_semmed"])] + ([(2, 3, COLOR_LORA["pubmed_semmed"])] if show_lora else [])
    for a, b, color in pairs:
        # 図を見た人の計算と合うよう、表示した値(小数第3位に丸めたもの)どうしの差を出す
        diff = (round(s["point"].iloc[b], 3) - round(s["point"].iloc[a], 3)) * 100
        y0 = max(tops[a], tops[b]) + 0.085
        ax.annotate("", xy=(b, y0), xytext=(a, y0 - 0.02),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8, connectionstyle="arc3,rad=-0.3"))
        ax.text((a + b) / 2, y0 + 0.05, f"{diff:+.1f} pt", ha="center", va="center", fontsize=10,
                fontweight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.8", fc=color, ec="none"))
    # 軸は0〜1。上の余白は差の矢印のためだけで、目盛りと軸線は1.0で止める
    ax.set_ylim(0, 1.08)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.spines["left"].set_bounds(0, 1)
    ax.set_ylabel("Accuracy", fontsize=11, fontweight="bold")
    ax.set_xticks(x, [b[1] for b in bars], fontsize=9, fontweight="bold")
    ax.tick_params(axis="x", length=0)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = os.path.join(out_dir, "abstract_accuracy.png")
    fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[Info] Saved {path}")


# ============================================================================
#  メイン
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="PubMed/SemMed testでのencoder・LoRA・LLM・APIの比較。")
    parser.add_argument("--no_lora_figures", action="store_true",
                        help="図だけLoRAを除いて<出力先>/no_lora/に描く(計算・CSV・reportは通常と同じ)。")
    args = parser.parse_args()
    labels = a0038.load_labels()
    for test in TESTS:
        analyze(labels, test, show_lora=not args.no_lora_figures)


def analyze(labels, test, show_lora):
    out_dir = OUT_DIRS[test]
    fig_dir = out_dir if show_lora else os.path.join(out_dir, "no_lora")
    os.makedirs(fig_dir, exist_ok=True)
    test_df = labels["R"][test]
    y = test_df["label"].to_numpy().astype(int)

    systems = {f"enc:{td}:{m}": p for (td, m), p in load_encoder_preds(labels, test).items()}
    if test == "pubmed":
        dec_preds, parse = load_decoder_preds(test_df)
    else:
        dec_preds, parse = load_decoder_preds_semmed(test_df)
    api_preds, api_parse = load_api_preds(test_df, test)
    parse = pd.concat([parse, api_parse], ignore_index=True)
    systems.update({f"dec:{m}": p for m, p in dec_preds.items()})
    lora_preds, lora_parse = load_lora_preds(test_df, test)
    parse = pd.concat([parse, lora_parse], ignore_index=True)
    systems.update(lora_preds)
    systems.update({f"api:{c}": p for c, p in api_preds.items()})
    api_conds = list(api_preds)
    parse.to_csv(os.path.join(out_dir, "decoder_parse_summary.csv"), index=False)

    # 0037の保存済みAccuracy(0038で照合済みの予測と同じ)と食い違わないかの確認を兼ね、runごとの指標も保存する
    run_rows, by_run = [], {}
    for name, p in systems.items():
        m = run_metrics(p, y, np.ones((1, len(y))))
        by_run[name] = {k: v[0] for k, v in m.items()}
        for r in range(p.shape[0]):
            run_rows.append(dict(system=name, run=r, **{k: float(v[0, r]) for k, v in m.items()}))
    pd.DataFrame(run_rows).to_csv(os.path.join(out_dir, "metrics_by_run.csv"), index=False)

    point = {name: point_estimate(p, y) for name, p in systems.items()}
    rng = np.random.default_rng(BOOT_SEED)
    item_idx = rng.integers(0, len(y), size=(N_BOOT, len(y)))
    item_w = np.zeros((N_BOOT, len(y)))
    np.add.at(item_w, (np.repeat(np.arange(N_BOOT), len(y)), item_idx.ravel()), 1.0)
    boot = {name: bootstrap(p, y, item_w, rng) for name, p in systems.items()}
    # 学習データごとの12構成の平均(学習データの効果を全体で見るため。summaryには入れない)
    for td in TRAIN_DATA:
        names = [f"enc:{td}:{m}" for m in MODELS]
        point[f"enc:{td}:mean12"] = {k: float(np.mean([point[n][k] for n in names])) for k in METRICS}
        boot[f"enc:{td}:mean12"] = {k: np.mean([boot[n][k] for n in names], axis=0) for k in METRICS}

    sum_rows = []
    for name, p in systems.items():
        for metric in METRICS:
            sum_rows.append(dict(system=name, n_runs=p.shape[0], metric=metric, point=point[name][metric],
                                 sd_runs=float(np.std(by_run[name][metric], ddof=1)) if p.shape[0] > 1 else np.nan,
                                 ci_lo=float(np.percentile(boot[name][metric], 2.5)),
                                 ci_hi=float(np.percentile(boot[name][metric], 97.5))))
    summary = pd.DataFrame(sum_rows)
    summary.to_csv(os.path.join(out_dir, "summary_bootstrap.csv"), index=False)

    # 比較の相手を決める(テストの成績で選んでいるので、ベスト側に少し有利)
    best = {td: max(MODELS, key=lambda m: point[f"enc:{td}:{m}"][BEST_SELECT_METRIC]) for td in TRAIN_DATA}
    dec_names = [m for m, _, _ in DECODER_MODELS]
    dec_order = sorted(dec_names, key=lambda m: -point[f"dec:{m}"][BEST_SELECT_METRIC])
    top = dec_order[:N_TOP_DECODERS]
    api_order = sorted(api_conds, key=lambda c: -point[f"api:{c}"][BEST_SELECT_METRIC])
    table_order = ([f"enc:{td}:{m}" for td in TRAIN_DATA for m in MODELS]
                   + [f"lora{size}:{td}" for size in LORAS for td in TRAIN_DATA]
                   + [f"dec:{m}" for m in dec_order] + [f"api:{c}" for c in api_order])
    if sorted(table_order) != sorted(systems):
        raise ValueError(f"Table rows do not match systems: {set(table_order) ^ set(systems)}")
    write_system_table(summary, table_order, test, out_dir, best)

    comp = []
    for td in TRAIN_DATA:
        for m in dec_names:
            comp += compare(f"encoder_vs_decoder:{td}", f"enc:{td}:{best[td]}", f"dec:{m}", point, boot)
    comp += compare("train_data_mean12", "enc:pubmed_semmed:mean12", "enc:pubmed:mean12", point, boot)
    for model in MODELS:
        comp += compare("train_data",f"enc:pubmed_semmed:{model}", f"enc:pubmed:{model}", point, boot)
    for a, b in itertools.combinations(top, 2):
        comp += compare("decoder_top", f"dec:{a}", f"dec:{b}", point, boot)
    for td in TRAIN_DATA:
        for c in api_conds:
            comp += compare(f"encoder_vs_api:{td}", f"enc:{td}:{best[td]}", f"api:{c}", point, boot)
    for size, td in itertools.product(LORAS, TRAIN_DATA):
        comp += compare("lora_vs_zeroshot", f"lora{size}:{td}", f"dec:{LORAS[size]['base']}", point, boot)
    for size in LORAS:
        comp += compare("lora_train_data", f"lora{size}:pubmed_semmed", f"lora{size}:pubmed", point, boot)
    for size, td in itertools.product(LORAS, TRAIN_DATA):
        comp += compare("encoder_vs_lora", f"enc:{td}:{best[td]}", f"lora{size}:{td}", point, boot)
    for td in TRAIN_DATA:
        comp += compare("lora31b_vs_top_llm", f"lora31b:{td}", f"dec:{dec_order[0]}", point, boot)
        if api_order:
            comp += compare("lora31b_vs_top_llm", f"lora31b:{td}", f"api:{api_order[0]}", point, boot)
    for c in api_conds:
        comp += compare("open_best_vs_api", f"dec:{dec_order[0]}", f"api:{c}", point, boot)
    comp = pd.DataFrame(comp)
    comp["p_holm"] = np.nan
    for _, idx in comp.groupby(["family", "metric"]).groups.items():
        comp.loc[idx, "p_holm"] = a0029.holm(comp.loc[idx, "p"])
    comp.to_csv(os.path.join(out_dir, "comparisons_bootstrap.csv"), index=False)

    report_path = os.path.join(out_dir, "report.txt")
    with open(report_path, "w") as fh, contextlib.redirect_stdout(a0029._Tee(sys.__stdout__, fh)):
        print(f"{TEST_NAME[test]} test n={len(y)} (陽性 {int(y.sum())}), bootstrap B={N_BOOT} (seed {BOOT_SEED}), "
              f"項目はpaired、複数runのシステムはrunも復元抽出")
        print(f"encoderのベスト構成({TEST_NAME[test]} testの{BEST_SELECT_METRIC}の平均が最大): {best}")
        print(f"decoderの上位{N_TOP_DECODERS}: {top}")
        print(f"公開LLMのベスト(open_best_vs_apiの基準): {dec_order[0]}\n")
        print("[decoderの読めない答え(不正解として数えた件数)]")
        for r in parse[parse.n_unparsed > 0].itertuples():
            print(f"  {r.model} gen_seed={r.gen_seed}: {r.n_unparsed}")
        print()
        print("=" * 100)
        print("  点推定 [bootstrapの95%CI]")
        print("=" * 100)
        order = ([f"enc:{td}:{m}" for td in TRAIN_DATA for m in MODELS] + list(lora_preds)
                 + [f"dec:{m}" for m in dec_order]
                 + [f"api:{c}" for c in api_order])
        print(f"  {'system':52s}{'runs':>5s}" + "".join(f"{METRIC_LABEL[m]:>26s}" for m in METRICS))
        for name in order:
            s = summary[summary.system == name].set_index("metric")
            print(f"  {name:52s}{int(s['n_runs'].iloc[0]):>5d}" + "".join(
                f"{s.loc[m, 'point']:>10.3f} [{s.loc[m, 'ci_lo']:.3f}, {s.loc[m, 'ci_hi']:.3f}]" for m in METRICS))
        print()
        for (fam, metric), sub in comp.groupby(["family", "metric"], sort=False):
            print("=" * 100)
            print(f"  {fam} / {metric}(差 = a - b、paired bootstrap、Holm over {len(sub)})")
            print("=" * 100)
            for r in sub.itertuples():
                print(f"  {r.a:45s} - {r.b:45s}{r.diff:>+8.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]"
                      f"  p={r.p:.4f} holm={r.p_holm:.4f} {a0029.stars(r.p_holm)}")
            print()
    print(f"[Info] Saved {report_path}")

    for metric in BAR_METRICS:
        plot_best_vs_decoder(summary, best, dec_order, api_order, metric, test, fig_dir, show_lora, by_run)
    plot_class_recall(summary, best, dec_order, api_order, test, fig_dir, show_lora, by_run)
    for lora_size in (list(LORAS) if show_lora else [None]):
        plot_abstract(summary, best, dec_order, api_order, test, fig_dir, lora_size, by_run)


if __name__ == "__main__":
    main()
