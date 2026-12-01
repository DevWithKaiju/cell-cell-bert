#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
experiments/0047_semmed_negative_difficulty/experiment.py

「SemMedの負例は、ルール(SemRep)で細胞どうしの関係が検出されたのに人がNoと付けた文なので、何も絞っていない
PubMedの負例より難しい」という仮説(2026-11-09 ユーザー)を確かめる解析。学習・推論はしない。

段階1 extract: SemMedDB(data/raw/semmed/01_semmed_db/、5264ファイル)から、PubMed 800件(0026のtest_full)の
  PMIDに当たる文と、その文の述語(SemRepの抽出結果)をすべて抜き出して保存する。ファイルはPMIDの範囲が重なっているので
  全ファイルを読む(約20〜30分)。SemMedDBのsent_idはファイルごとの番号で、PubMedのsent_idとは別物。
  出力: outputs/0047_semmed_negative_difficulty/semmeddb_sentences.csv、semmeddb_predications.csv

段階2 analyze: PubMed 800件を、SemRepの検出の有無で分け、負例・正例の正解率をSemMed test 300件と比べる。
  - 文の照合: 同じPMIDのSemMedDBの文と、タグを外して英数字だけを小文字にした文面で照合する(完全一致、なければ
    difflibの類似度0.9以上で最も近い文)。見つからない行はunmatchedとして別に数える。
  - 群(PubMed): interacts = 2つの細胞の言及(<E0>/<E1>の文字列)どうしをINTERACTS_WITHが結ぶ(SemMedの集め方と同じ)、
    pair_other = 2つの言及を結ぶ述語はあるがINTERACTS_WITHではない(PART_OF・LOCATION_OFなど)、
    cellcell = その文に細胞(意味型cell)どうしの述語があるが、2つの言及を結ぶものではない、none = どれもない、
    unmatched = SemMedDBに文が見つからない。言及と述語の主語・目的語の文字列は、英数字だけの小文字で、どちらかが
    もう一方を含めば一致とする(単数・複数の違いを吸収するため)。
  - 判定役: 学習していないシステム(公開LLM 12 + API 8 = 20)。PubMedにもSemMedにも合わせていないので、
    データの難しさを比べる役に向く。思考ありの生成seed 5は平均する。補足として0037のPubMedのみのencoder
    (12構成 x 10 seed、split22のtest 300件だけ)も出す。
  - 指標: 群ごとの負例の正解率(TNR)と正例の正解率(TPR)の、判定役の平均。95%CIは項目のbootstrap(B=10000、seed 0)。
    比較(差、bootstrap、Holm 4): interacts - none、pair_other - none、SemMed全体 - none、
    SemMedのINTERACTS_WITH - PubMedのinteracts。SemMed側は元データの述語で分ける(semmed_items.csv)。
  出力: item_groups.csv(PubMed 800件の群と照合結果)、group_recall.csv、comparisons.csv、report.txt、group_recall.png
"""
import sys
import argparse
print("Python version:", sys.version)

import os
import re
import difflib
import sqlite3
import importlib.util
import contextlib
from multiprocessing import Pool

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "0047_semmed_negative_difficulty")
DATA_ROOT = os.environ.get("DATASET_DIR", os.path.join(PROJECT_ROOT, "data"))
SEMMEDDB_DIR = os.path.join(DATA_ROOT, "raw", "semmed", "01_semmed_db")
PUBMED_FULL_PATH = os.path.join(DATA_ROOT, "fixed_split", "split22_train1200_test300", "pubmed",
                                "test_full_boundary.csv")
N_PUBMED = 800
N_SHARDS = 5264
SENT_PATH = os.path.join(EXP_OUTPUT_DIR, "semmeddb_sentences.csv")
PRED_PATH = os.path.join(EXP_OUTPUT_DIR, "semmeddb_predications.csv")


# ============================================================================
#  段階1: SemMedDBからの抜き出し
# ============================================================================
def load_pubmed():
    df = pd.read_csv(PUBMED_FULL_PATH, dtype={"id": str})
    if len(df) != N_PUBMED or not df["id"].is_unique:
        raise ValueError(f"Unexpected PubMed full test: n={len(df)}")
    df["pmid"] = df["id"].str.split("-").str[0].astype(float).astype(int)
    return df


def extract_shard(args):
    path, pmids = args
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        con.execute("CREATE TEMP TABLE target(pmid INT PRIMARY KEY)")
        con.executemany("INSERT INTO target VALUES (?)", [(p,) for p in pmids])
        sents = con.execute(
            "SELECT i.pmid, s.sent_id, s.type, s.num, s.sentence FROM id i "
            "JOIN target t ON i.pmid = t.pmid JOIN sentence s ON s.sent_id = i.sent_id").fetchall()
        preds = con.execute(
            "SELECT i.pmid, ps.sent_id, p.pred_id, p.predicate, p.sub_name, p.sub_ty, p.obj_name, p.obj_ty, "
            "a.sub_text, a.obj_text FROM id i JOIN target t ON i.pmid = t.pmid "
            "JOIN pred_sent ps ON ps.sent_id = i.sent_id JOIN predication p ON p.pred_id = ps.pred_id "
            "LEFT JOIN pred_aux pa ON pa.pred_id = p.pred_id LEFT JOIN aux a ON a.pred_aux_id = pa.pred_aux_id"
        ).fetchall()
    finally:
        con.close()
    shard = os.path.basename(path)
    return ([(shard, *r) for r in sents], [(shard, *r) for r in preds])


def extract():
    pmids = sorted(load_pubmed()["pmid"].unique().tolist())
    files = sorted(f for f in os.listdir(SEMMEDDB_DIR) if f.endswith("_semmed.db"))
    if len(files) != N_SHARDS:
        raise ValueError(f"Unexpected number of SemMedDB files: {len(files)} (expected {N_SHARDS})")
    os.makedirs(EXP_OUTPUT_DIR, exist_ok=True)
    sent_rows, pred_rows = [], []
    with Pool(2) as pool:
        for i, (s, p) in enumerate(pool.imap(extract_shard, [(os.path.join(SEMMEDDB_DIR, f), pmids) for f in files],
                                             chunksize=8)):
            sent_rows += s
            pred_rows += p
            if (i + 1) % 500 == 0:
                print(f"[Info] {i + 1}/{len(files)} files, sentences {len(sent_rows)}, predications {len(pred_rows)}",
                      flush=True)
    sents = pd.DataFrame(sent_rows, columns=["shard", "pmid", "sent_id", "type", "num", "sentence"])
    preds = pd.DataFrame(pred_rows, columns=["shard", "pmid", "sent_id", "pred_id", "predicate", "sub_name", "sub_ty",
                                             "obj_name", "obj_ty", "sub_text", "obj_text"])
    sents.to_csv(SENT_PATH, index=False)
    preds.to_csv(PRED_PATH, index=False)
    print(f"[Info] PMIDs found: {sents['pmid'].nunique()}/{len(pmids)}, sentences {len(sents)}, "
          f"predications {len(preds)}")
    print(f"[Info] Saved {SENT_PATH}, {PRED_PATH}")


# ============================================================================
#  段階2: 解析
# ============================================================================
def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(PROJECT_ROOT, "experiments", rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MATCH_RATIO = 0.9
N_BOOT = 10000
BOOT_SEED = 0
# interacts = 2つの言及を結ぶ述語にINTERACTS_WITHがある(SemMedの集め方と同じ)、pair_other = 結ぶ述語はあるが
# INTERACTS_WITHではない(PART_OF・LOCATION_OFなど)
GROUPS = ["interacts", "pair_other", "cellcell", "none", "unmatched"]
GROUP_LABEL = {"interacts": "PubMed: SemRep INTERACTS_WITH between the two cells",
               "pair_other": "PubMed: other SemRep predicate between the two cells",
               "cellcell": "PubMed: other cell-cell predication",
               "none": "PubMed: no cell-cell predication", "unmatched": "PubMed: sentence not in SemMedDB",
               "semmed": "SemMed test (all)", "semmed_interacts": "SemMed test: INTERACTS_WITH"}
# 図の目盛り用の短い名前(詳しい定義はreport.txtとGROUP_LABEL)
SHORT_LABEL = {"none": "PubMed\nno cell-cell\npred.", "cellcell": "PubMed\nother\ncell-cell", "pair_other":
               "PubMed\npair: other\npredicate", "interacts": "PubMed\npair:\nINTERACTS", "unmatched":
               "PubMed\nnot in\nSemMedDB", "semmed": "SemMed\n(all)", "semmed_interacts": "SemMed\nINTERACTS"}
COLOR = {"interacts": "#d45a1e", "pair_other": "#f5b07a", "cellcell": "#f0d2b8", "none": "#2a78d6",
         "unmatched": "#c8c8c8", "semmed": "#8f3a10", "semmed_interacts": "#5c240a"}


def norm(text):
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def mentions(sentence):
    m0 = re.search(r"<E0>(.*?)</E0>", sentence)
    m1 = re.search(r"<E1>(.*?)</E1>", sentence)
    if m0 is None or m1 is None:
        raise ValueError(f"Entity tags not found: {sentence}")
    return norm(m0.group(1)), norm(m1.group(1))


def same_mention(a, b):
    return bool(a) and bool(b) and (a in b or b in a)


def assign_groups(pubmed, sents, preds):
    """PubMed 800件それぞれについて、SemMedDBの文の照合と群を決める。"""
    sents = sents.assign(norm=sents["sentence"].map(norm))
    preds = preds.assign(sub_n=preds["sub_text"].map(norm), obj_n=preds["obj_text"].map(norm))
    by_pmid = dict(tuple(sents.groupby("pmid")))
    rows = []
    for r in pubmed.itertuples():
        text = norm(re.sub(r"</?E[01]>", "", r.sentence))
        e0, e1 = mentions(r.sentence)
        cand = by_pmid.get(r.pmid)
        match, ratio = None, np.nan
        if cand is not None:
            exact = cand[cand["norm"] == text]
            if len(exact):
                match, ratio = exact.iloc[0], 1.0
            else:
                ratios = cand["norm"].map(lambda s: difflib.SequenceMatcher(None, s, text).ratio())
                if ratios.max() >= MATCH_RATIO:
                    match, ratio = cand.loc[ratios.idxmax()], float(ratios.max())
        group, n_pred, n_cell, pair_pred = "unmatched", 0, 0, ""
        if match is not None:
            p = preds[(preds["shard"] == match["shard"]) & (preds["sent_id"] == match["sent_id"])]
            cell = p[(p["sub_ty"] == "cell") & (p["obj_ty"] == "cell")]
            pair = p[p.apply(lambda q: (same_mention(q.sub_n, e0) and same_mention(q.obj_n, e1))
                             or (same_mention(q.sub_n, e1) and same_mention(q.obj_n, e0)), axis=1)] if len(p) else p
            n_pred, n_cell = p["pred_id"].nunique(), cell["pred_id"].nunique()
            pair_pred = ";".join(sorted(pair["predicate"].unique()))
            group = ("interacts" if "INTERACTS_WITH" in set(pair["predicate"]) else "pair_other" if len(pair)
                     else "cellcell" if len(cell) else "none")
        rows.append(dict(id=r.id, pmid=r.pmid, label=int(r.label), group=group, match_ratio=ratio,
                         n_predications=n_pred, n_cell_predications=n_cell, pair_predicates=pair_pred,
                         semmeddb_sentence=None if match is None else match["sentence"]))
    return pd.DataFrame(rows)


SEMMED_RAW_PATH = os.path.join(DATA_ROOT, "semmed", "data.csv")


def semmed_predicates(sm_df):
    """SemMed testの各行の述語。元データはpred_idが重複することがあるので、同じpred_idの行の述語が1種類に決まることを
    確かめてから付ける(決まらなければ止まる)。"""
    raw = pd.read_csv(SEMMED_RAW_PATH, dtype={"pred_id": str})
    preds = raw.groupby("pred_id")["predicate"].agg(lambda s: sorted(s.unique()))
    pid = sm_df["id"].str.replace(r"\.0$", "", regex=True)
    missing = ~pid.isin(preds.index)
    if missing.any():
        raise ValueError(f"{missing.sum()} SemMed test ids are not found in {SEMMED_RAW_PATH}")
    found = preds.loc[pid]
    ambiguous = found.map(len) != 1
    if ambiguous.any():
        raise ValueError(f"{ambiguous.sum()} SemMed test ids have more than one predicate: {found[ambiguous].head()}")
    return found.map(lambda v: v[0]).to_numpy()


def load_judges(a0039, a0045, test_df, test):
    """{判定役名: (runs x n)の予測}。testはpubmed(800件)かsemmed(300件)。"""
    if test == "pubmed":
        dec, _ = a0039.load_decoder_preds(test_df)
        api, _ = a0045.load_api_preds(test_df)
    else:
        dec, _ = a0039.load_decoder_preds_semmed(test_df)
        api, _ = a0039.load_api_preds(test_df, "semmed")
        api = {f"api:{k}": v for k, v in api.items()}
    return {f"dec:{k}": v for k, v in dec.items()} | api


def load_encoders(a0039, labels, test):
    """0037のPubMedのみのencoder(12構成 x 10 seed)をまとめた(120 x 300)の予測。"""
    preds = a0039.load_encoder_preds(labels, test)
    return np.vstack([preds[("pubmed", m)] for m in a0039.MODELS])


def recall_matrix(judges, y):
    """(判定役 x 項目)の、項目ごとの正解の割合(複数runは平均)。"""
    return np.vstack([(p == y[None, :]).mean(axis=0) for p in judges.values()])


def analyze():
    a0045 = _load("pubmed_resplit_analysis_0045", "0045_pubmed_resplit_analysis/experiment.py")
    a0039, a0029 = a0045.a0039, a0045.a0029
    pubmed = load_pubmed()
    sents, preds = pd.read_csv(SENT_PATH), pd.read_csv(PRED_PATH)
    groups = assign_groups(pubmed, sents, preds)
    groups.to_csv(os.path.join(EXP_OUTPUT_DIR, "item_groups.csv"), index=False)

    # 判定役の予測(R形式の800件。boundaryの800件とidの並びが同じことを確かめる)
    pm_r = pd.read_csv(a0039.FULL_TEST_PATH, dtype={"id": str})
    if not pm_r["id"].equals(pubmed["id"]) or not np.array_equal(pm_r["label"], pubmed["label"]):
        raise ValueError("R and B versions of PubMed 800 differ in id or label order")
    labels = a0039.a0038.load_labels()
    sm_df = labels["R"]["semmed"]
    y_pm, y_sm = pm_r["label"].to_numpy().astype(int), sm_df["label"].to_numpy().astype(int)
    judges_pm, judges_sm = load_judges(a0039, a0045, pm_r, "pubmed"), load_judges(a0039, a0045, sm_df, "semmed")
    if list(judges_pm) != list(judges_sm):
        raise ValueError("Judges differ between PubMed and SemMed")
    acc_pm, acc_sm = recall_matrix(judges_pm, y_pm), recall_matrix(judges_sm, y_sm)   # (20 x 800)、(20 x 300)

    # encoder(PubMedのみ)はsplit22のtest 300件だけ
    pm300 = labels["R"]["pubmed"]
    pos300 = pd.Series(np.arange(len(pm_r)), index=pm_r["id"]).loc[pm300["id"]].to_numpy()
    enc_pm = (load_encoders(a0039, labels, "pubmed") == pm300["label"].to_numpy()[None, :]).mean(axis=0)
    enc_sm = (load_encoders(a0039, labels, "semmed") == y_sm[None, :]).mean(axis=0)

    # 項目ごとの正解の割合(判定役の平均)も残す。SemMedは元データの述語(SemRepの抽出結果)を、idと文面で付ける
    groups["zeroshot_correct"] = acc_pm.mean(axis=0)
    groups.to_csv(os.path.join(EXP_OUTPUT_DIR, "item_groups.csv"), index=False)
    sm_items = sm_df[["id", "sentence", "label"]].assign(zeroshot_correct=acc_sm.mean(axis=0),
                                                         predicate=semmed_predicates(sm_df))
    sm_items.to_csv(os.path.join(EXP_OUTPUT_DIR, "semmed_items.csv"), index=False)

    # 項目の集合: (名前, 正解の割合の配列(判定役平均)、ラベル)
    g = groups["group"].to_numpy()
    sets = {grp: (acc_pm[:, g == grp].mean(axis=0), y_pm[g == grp]) for grp in GROUPS}
    sets["semmed"] = (acc_sm.mean(axis=0), y_sm)
    sm_int = (sm_items["predicate"] == "INTERACTS_WITH").to_numpy()
    sets["semmed_interacts"] = (acc_sm.mean(axis=0)[sm_int], y_sm[sm_int])
    g300 = g[pos300]
    enc_sets = {grp: (enc_pm[g300 == grp], pm300["label"].to_numpy()[g300 == grp]) for grp in GROUPS}
    enc_sets["semmed"] = (enc_sm, y_sm)
    enc_sets["semmed_interacts"] = (enc_sm[sm_int], y_sm[sm_int])

    rng = np.random.default_rng(BOOT_SEED)
    boot, rows = {}, []
    for judge, ss in (("zero-shot (20 systems)", sets), ("encoder PubMed-only (120 runs)", enc_sets)):
        for name, (acc, y) in ss.items():
            for label, metric in ((0, "tnr"), (1, "tpr")):
                v = acc[y == label]
                if len(v) == 0:
                    rows.append(dict(judge=judge, set=name, metric=metric, n=0, point=np.nan, ci_lo=np.nan, ci_hi=np.nan))
                    continue
                b = v[rng.integers(0, len(v), size=(N_BOOT, len(v)))].mean(axis=1)
                boot[(judge, name, metric)] = b
                rows.append(dict(judge=judge, set=name, metric=metric, n=len(v), point=float(v.mean()),
                                 ci_lo=float(np.percentile(b, 2.5)), ci_hi=float(np.percentile(b, 97.5))))
    rec = pd.DataFrame(rows)
    rec.to_csv(os.path.join(EXP_OUTPUT_DIR, "group_recall.csv"), index=False)

    comp = []
    for judge in ("zero-shot (20 systems)", "encoder PubMed-only (120 runs)"):
        for metric in ("tnr", "tpr"):
            for a, b in (("interacts", "none"), ("pair_other", "none"), ("semmed", "none"),
                         ("semmed_interacts", "interacts")):
                if (judge, a, metric) not in boot or (judge, b, metric) not in boot:
                    continue
                d = boot[(judge, a, metric)] - boot[(judge, b, metric)]   # 項目の集合が別なので独立に抽出した差
                pa = rec.set_index(["judge", "set", "metric"]).loc[(judge, a, metric), "point"]
                pb = rec.set_index(["judge", "set", "metric"]).loc[(judge, b, metric), "point"]
                comp.append(dict(judge=judge, metric=metric, a=a, b=b, diff=pa - pb,
                                 ci_lo=float(np.percentile(d, 2.5)), ci_hi=float(np.percentile(d, 97.5)),
                                 p=a0039.boot_p(d)))
    comp = pd.DataFrame(comp)
    comp["p_holm"] = np.nan
    for _, idx in comp.groupby(["judge", "metric"]).groups.items():
        comp.loc[idx, "p_holm"] = a0029.holm(comp.loc[idx, "p"])
    comp.to_csv(os.path.join(EXP_OUTPUT_DIR, "comparisons.csv"), index=False)

    report_path = os.path.join(EXP_OUTPUT_DIR, "report.txt")
    with open(report_path, "w") as fh, contextlib.redirect_stdout(a0029._Tee(sys.__stdout__, fh)):
        print(f"PubMed 800件の照合: PMIDがSemMedDBにある {groups['pmid'].isin(sents['pmid']).sum()}件、"
              f"文が見つかった {(groups['group'] != 'unmatched').sum()}件"
              f"(完全一致 {(groups['match_ratio'] == 1).sum()}、類似度{MATCH_RATIO}以上 "
              f"{((groups['match_ratio'] < 1) & groups['match_ratio'].notna()).sum()})")
        print("\n[群 x ラベル(PubMed 800件)]")
        print(pd.crosstab(groups["group"], groups["label"]).reindex(GROUPS).to_string())
        print("\n[pair群の述語]")
        print(groups.loc[groups["group"].isin(["interacts", "pair_other"]),
                         ["pair_predicates", "label"]].value_counts().to_string())
        print(f"\n[判定役] {list(judges_pm)}")
        print(f"\n[群ごとの正解率(判定役の平均) [項目bootstrapの95%CI]、B={N_BOOT}]")
        for r in rec.itertuples():
            print(f"  {r.judge:32s} {r.metric}  {GROUP_LABEL[r.set]:40s} n={r.n:>4d}  "
                  f"{r.point:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]")
        print("\n[述語の種類ごとの負例の正解率(学習していない20システムの平均。件数が少ないので参考)]")
        neg = groups[(groups["label"] == 0) & groups["group"].isin(["interacts", "pair_other"])]
        for pred, sub in neg.groupby("pair_predicates"):
            print(f"  PubMed pair  {pred:24s} n={len(sub):>4d}  {sub['zeroshot_correct'].mean():.3f}")
        for pred, sub in sm_items[sm_items["label"] == 0].groupby("predicate"):
            print(f"  SemMed       {pred:24s} n={len(sub):>4d}  {sub['zeroshot_correct'].mean():.3f}")
        print("\n[比較(差 = a - b、判定役 x 指標ごとにHolm。項目の集合が別なので、それぞれ独立に抽出した差)]")
        for r in comp.itertuples():
            print(f"  {r.judge:32s} {r.metric}  {r.a:8s} - {r.b:8s} {r.diff:+.3f} [{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]"
                  f"  p={r.p:.4f} holm={r.p_holm:.4f} {a0029.stars(r.p_holm)}")
    print(f"[Info] Saved {report_path}")
    plot_recall(rec, a0029.COLOR_INK)


def plot_recall(rec, ink):
    order = ["none", "cellcell", "pair_other", "interacts", "unmatched", "semmed", "semmed_interacts"]
    judges = rec["judge"].unique()
    fig, axes = plt.subplots(len(judges), 2, figsize=(11, 3.4 * len(judges)), sharey=True, squeeze=False)
    for i, judge in enumerate(judges):
        for j, metric in enumerate(["tnr", "tpr"]):
            ax = axes[i, j]
            s = rec[(rec.judge == judge) & (rec.metric == metric)].set_index("set").reindex(order)
            x = np.arange(len(order))
            ok = s["n"].fillna(0).to_numpy() > 0
            ax.bar(x[ok], s["point"][ok], color=[COLOR[o] for o in np.array(order)[ok]], width=0.7,
                   edgecolor="white", linewidth=2, zorder=2)
            ax.errorbar(x[ok], s["point"][ok], yerr=[(s["point"] - s["ci_lo"])[ok], (s["ci_hi"] - s["point"])[ok]],
                        fmt="none", ecolor=ink, capsize=3, lw=1, zorder=3)
            for k in x[ok]:
                ax.text(k, s["ci_hi"].iloc[k] + 0.02, f"{s['point'].iloc[k]:.2f}\n(n={int(s['n'].iloc[k])})",
                        ha="center", fontsize=7, color=ink)
            ax.set_xticks(x, [SHORT_LABEL[o] for o in order], fontsize=7)
            ax.set_ylim(0, 1.15)
            ax.set_title(f"{judge}: {'TNR (label 0)' if metric == 'tnr' else 'TPR (label 1)'}", fontsize=9, color=ink)
            ax.grid(axis="y", color="#e5e5e5", lw=0.6, zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = os.path.join(EXP_OUTPUT_DIR, "group_recall.png")
    fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[Info] Saved {path}")


def main():
    parser = argparse.ArgumentParser(description="SemMedの負例の難しさの解析。")
    parser.add_argument("stage", choices=["extract", "analyze"])
    args = parser.parse_args()
    if args.stage == "extract":
        extract()
    else:
        analyze()


if __name__ == "__main__":
    main()
