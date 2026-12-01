"""
experiments/0026_fixed_split_preprocess/experiment.py

train/testを1つの分割に固定したデータを作る(学習のseedだけを振る0027_ft_fixed_split用)。
0001_ft_preprocessと同じ母集団(SemMed 1500件、PubMed 800件)を使い、0001の出力
(data/{semmed,pubmed}/{seed}/)には触れない。

出力: data/fixed_split/split{split_seed}_train{n_train}_test{n_test}/
    semmed/train_{boundary,replacement}.csv  trainからさらにvalを10%抜いた残り
    semmed/val_{boundary,replacement}.csv    early stopping用(0001系の学習と同じく10%、層化)
    semmed/test_{boundary,replacement}.csv   ID test (n_test件、層化)
    pubmed/test_full_{boundary,replacement}.csv     OOD test 全件(800件)
    pubmed/test_matched_{boundary,replacement}.csv  OOD test のうちIDとサイズをそろえた分
                                                    (各ラベルn_test/2件、test_fullの部分集合)
"""

import argparse
import importlib.util
import os
import re
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.path.join(os.path.dirname(__file__), "../.."))
sys.path.append(PROJECT_ROOT)
EXP_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "0026_fixed_split_preprocess")

# 0001の母集団の作り方・R形式への変換をそのまま使う(実装を2重に持たないため)
_spec = importlib.util.spec_from_file_location(
    "ft_preprocess_0001", os.path.join(PROJECT_ROOT, "experiments", "0001_ft_preprocess", "experiment.py"))
ft_preprocess_0001 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ft_preprocess_0001)

SEMMED_POOL_PER_LABEL = 750
PUBMED_POOL_PER_LABEL = 400
VAL_RATIO = 0.1  # 0001系の学習(experiment_runner)と同じ
TAG_RE = re.compile(r"</?E[01]>")


def parse_args():
    parser = argparse.ArgumentParser(description="Fixed train/test split for 0027_ft_fixed_split")
    parser.add_argument("--split_seed", type=int, default=22, help="分割(train/val/test、PubMedの抜き出し)の乱数")
    parser.add_argument("--n_test", type=int, default=300, help="SemMed testの件数。PubMedのサイズをそろえたテストも同じ件数")
    parser.add_argument("--data_dir", type=str, default=os.environ.get("DATASET_DIR", "data"), help="Root data directory")
    return parser.parse_args()


def check_pool(df, name, n_per_label):
    counts = df["label"].value_counts().to_dict()
    if counts != {0: n_per_label, 1: n_per_label}:
        raise ValueError(f"[{name}] unexpected label counts: {counts}")
    if df["id"].duplicated().any():
        raise ValueError(f"[{name}] duplicated ids: {df.loc[df['id'].duplicated(), 'id'].tolist()[:10]}")


def plain_text(sentence):
    """タグを外して空白と大文字小文字をそろえた文(trainとtestで同じ文が入っていないかの確認用)。"""
    return " ".join(TAG_RE.sub("", str(sentence)).lower().split())


def save_both_forms(df_boundary, out_dir, name):
    """境界タグ形式(B)と置換形式(R)の両方を書き出す。行・idは同じ。"""
    df_replacement = df_boundary.copy()
    df_replacement["sentence"] = df_replacement["sentence"].apply(ft_preprocess_0001.to_replacement)
    df_boundary.to_csv(os.path.join(out_dir, f"{name}_boundary.csv"), index=False)
    df_replacement.to_csv(os.path.join(out_dir, f"{name}_replacement.csv"), index=False)


def main():
    args = parse_args()
    if args.n_test % 2 != 0:
        raise ValueError(f"--n_test must be even (half per label), got {args.n_test}")
    n_train_total = 2 * SEMMED_POOL_PER_LABEL - args.n_test
    out_root = os.path.join(args.data_dir, "fixed_split",
                            f"split{args.split_seed}_train{n_train_total}_test{args.n_test}")
    if os.path.exists(out_root):
        raise FileExistsError(f"{out_root} already exists. Refusing to overwrite a fixed split.")
    os.makedirs(EXP_OUTPUT_DIR, exist_ok=True)

    # ---------------- SemMed: train / val / test ----------------
    semmed = ft_preprocess_0001.build_semmed_pool(args.data_dir)
    check_pool(semmed, "SemMed", SEMMED_POOL_PER_LABEL)
    train_all, test = train_test_split(
        semmed, test_size=args.n_test, stratify=semmed["label"], random_state=args.split_seed)
    train, val = train_test_split(
        train_all, test_size=VAL_RATIO, stratify=train_all["label"], random_state=args.split_seed)

    # ---------------- PubMed: 全件 / サイズをそろえた部分集合 ----------------
    pool_0, pool_1 = ft_preprocess_0001.build_pubmed_pool(args.data_dir)
    full = ft_preprocess_0001.finalize_pubmed(pd.concat([pool_0, pool_1]).sort_index())
    check_pool(full, "PubMed", PUBMED_POOL_PER_LABEL)
    n_per_label = args.n_test // 2
    matched_ids = set(ft_preprocess_0001.finalize_pubmed(pd.concat([
        pool_0.sample(n=n_per_label, random_state=args.split_seed),
        pool_1.sample(n=n_per_label, random_state=args.split_seed),
    ]))["id"])
    matched = full[full["id"].isin(matched_ids)]
    if len(matched) != args.n_test:
        raise ValueError(f"[PubMed] matched test has {len(matched)} rows, expected {args.n_test}")

    # ---------------- 書き出し ----------------
    semmed_dir = os.path.join(out_root, "semmed")
    pubmed_dir = os.path.join(out_root, "pubmed")
    os.makedirs(semmed_dir)
    os.makedirs(pubmed_dir)
    for name, df in (("train", train), ("val", val), ("test", test)):
        save_both_forms(df, semmed_dir, name)
    save_both_forms(full, pubmed_dir, "test_full")
    save_both_forms(matched, pubmed_dir, "test_matched")
    print(f"[Info] Saved fixed split to {out_root}")

    # ---------------- 件数と、文の重なりの確認 ----------------
    # 重複排除はpred_id単位なので、同じ文で細胞ペアだけが違う行がtrainとtestに分かれうる。
    # 分割は普通に行う方針(2026-10-27 ユーザー判断)なので、ここでは件数を記録するだけにする。
    split_name = os.path.basename(out_root)
    train_text = set(pd.concat([train, val])["sentence"].map(plain_text))
    rows = []
    for name, df in (("semmed_train", train), ("semmed_val", val), ("semmed_test", test),
                     ("pubmed_test_full", full), ("pubmed_test_matched", matched)):
        text = df["sentence"].map(plain_text)
        rows.append(dict(split=split_name, part=name, n=len(df),
                         n_label0=int((df["label"] == 0).sum()), n_label1=int((df["label"] == 1).sum()),
                         n_unique_sentence=int(text.nunique()),
                         n_sentence_in_semmed_train_or_val=(
                             int(text.isin(train_text).sum()) if name in ("semmed_test", "pubmed_test_full",
                                                                         "pubmed_test_matched") else None)))
    summary = pd.DataFrame(rows)
    summary_path = os.path.join(EXP_OUTPUT_DIR, f"{split_name}_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(summary.to_string(index=False))
    print(f"[Info] Saved {summary_path}")

    overlap = test[test["sentence"].map(plain_text).isin(train_text)]
    overlap_path = os.path.join(EXP_OUTPUT_DIR, f"{split_name}_semmed_test_sentences_in_train.csv")
    overlap.to_csv(overlap_path, index=False)
    print(f"[Info] SemMed test rows whose sentence also appears in train/val: {len(overlap)} -> {overlap_path}")


if __name__ == "__main__":
    main()
