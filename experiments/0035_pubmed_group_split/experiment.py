"""
experiments/0035_pubmed_group_split/experiment.py

PubMed 800件を主なベンチマークにするための分割(2026-10-31)。同じ論文・同じ文がテストと学習にまたがらないよう、
PMID・sent_id・文面(タグと記号を外して小文字にしたもの)のどれかが同じ行を1つのグループにまとめ、グループ単位で分ける。

  - テスト: 300件(各ラベル150件)。グループを乱数順に見て、ラベルごとの上限を超えないものを入れていく
  - 学習用: 残りの500件。同じやり方でdev 50件(各ラベル25件)を選び、残りの450件をtrainにする(`split`列)
  - SemMed: 0026の分割のtrain 1080件 / val 120件。PubMed 800件のどれかと文面が一致する行は外す
    (テストとの一致はリーク、学習用との一致はdevへのリークになるため)

母集団は0026と同じ(0001の`build_pubmed_pool`/`finalize_pubmed`)。0026の出力には触れない。

出力: data/pubmed_group_split/split{split_seed}_test{n_test}/
    pubmed/test_{boundary,replacement}.csv   id/sentence/label
    pubmed/pool_{boundary,replacement}.csv   id/sentence/label/split(train/dev)
    semmed/{train,val}_{boundary,replacement}.csv
outputs/0035_pubmed_group_split/split{split_seed}_test{n_test}/: summary.csv、semmed_removed.csv
  (2026-11-09に分割ごとのディレクトリへ変更。split22の分は直下から移した)
"""

import argparse
import importlib.util
import os
import re

import numpy as np
import pandas as pd

PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.path.join(os.path.dirname(__file__), "../.."))
EXP_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "0035_pubmed_group_split")


def _load(name, rel_path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(PROJECT_ROOT, rel_path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# 0001の母集団の作り方と、0026の書き出し・件数確認をそのまま使う
ft_preprocess_0001 = _load("ft_preprocess_0001", "experiments/0001_ft_preprocess/experiment.py")
fixed_split_0026 = _load("fixed_split_0026", "experiments/0026_fixed_split_preprocess/experiment.py")

PUBMED_POOL_PER_LABEL = 400
SEMMED_SPLIT = "split22_train1200_test300"  # 0026の分割
SEMMED_SIZES = {"train": 1080, "val": 120}
TAG_RE = re.compile(r"</?E[01]>")
ID_RE = re.compile(r"^(\d+\.0)-(\d+\.0)-CL:\d+-CL:\d+$")


def parse_args():
    parser = argparse.ArgumentParser(description="Group (PMID/sentence) split of PubMed 800")
    parser.add_argument("--split_seed", type=int, default=22, help="テスト・devの抜き出しの乱数")
    parser.add_argument("--n_test", type=int, default=300, help="テストの件数(各ラベル半分)")
    parser.add_argument("--n_dev", type=int, default=50, help="学習用500件から抜くdevの件数(各ラベル半分)")
    parser.add_argument("--data_dir", type=str, default=os.environ.get("DATASET_DIR", "data"), help="Root data directory")
    return parser.parse_args()


def text_key(sentence):
    """文面の比較用キー。タグを外し、英数字以外を除いて小文字にする(SemMedの記号表記のゆれを吸収するため)。"""
    return re.sub(r"[^a-z0-9]", "", TAG_RE.sub("", str(sentence)).lower())


def assign_groups(df):
    """PMID・sent_id・文面のどれかが同じ行を同じグループにする(union-find)。グループ番号の配列を返す。"""
    parent = list(range(len(df)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for col in ("pmid", "sent_id", "text_key"):
        first = {}
        for i, key in enumerate(df[col]):
            if key in first:
                parent[find(i)] = find(first[key])
            else:
                first[key] = i
    return np.array([find(i) for i in range(len(df))])


def select_groups(df, n_per_label, seed):
    """グループを乱数順に見て、ラベルごとの件数がn_per_labelを超えないグループを選ぶ。ちょうど埋まらなければ止まる。"""
    counts = df.groupby("group")["label"].value_counts().unstack(fill_value=0)
    order = np.random.RandomState(seed).permutation(counts.index.to_numpy())
    chosen, n0, n1 = [], 0, 0
    for g in order:
        c0, c1 = int(counts.at[g, 0]), int(counts.at[g, 1])
        if n0 + c0 <= n_per_label and n1 + c1 <= n_per_label:
            chosen.append(g)
            n0, n1 = n0 + c0, n1 + c1
    if (n0, n1) != (n_per_label, n_per_label):
        raise ValueError(f"Could not fill the selection exactly: label0={n0}, label1={n1}, expected {n_per_label} each")
    return set(chosen)


def check_disjoint(parts):
    """PMID・sent_id・文面が、どの2つのパートにもまたがっていないことを確かめる。"""
    names = list(parts)
    for col in ("pmid", "sent_id", "text_key"):
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                shared = set(parts[a][col]) & set(parts[b][col])
                if shared:
                    raise ValueError(f"{col} shared between {a} and {b}: {sorted(shared)[:5]}")


def main():
    args = parse_args()
    if args.n_test % 2 != 0 or args.n_dev % 2 != 0:
        raise ValueError(f"--n_test and --n_dev must be even (half per label), got {args.n_test}, {args.n_dev}")
    out_root = os.path.join(args.data_dir, "pubmed_group_split", f"split{args.split_seed}_test{args.n_test}")
    if os.path.exists(out_root):
        raise FileExistsError(f"{out_root} already exists. Refusing to overwrite a fixed split.")
    summary_dir = os.path.join(EXP_OUTPUT_DIR, os.path.basename(out_root))
    os.makedirs(summary_dir, exist_ok=True)

    # ---------------- PubMed 800件とグループ ----------------
    pool_0, pool_1 = ft_preprocess_0001.build_pubmed_pool(args.data_dir)
    full = ft_preprocess_0001.finalize_pubmed(pd.concat([pool_0, pool_1]).sort_index()).reset_index(drop=True)
    fixed_split_0026.check_pool(full, "PubMed", PUBMED_POOL_PER_LABEL)
    full["label"] = full["label"].astype(int)
    parsed = full["id"].str.extract(ID_RE)
    if parsed.isna().any().any():
        raise ValueError(f"Unexpected PubMed id format: {full.loc[parsed.isna().any(axis=1), 'id'].tolist()[:5]}")
    full["pmid"], full["sent_id"] = parsed[0], parsed[1]
    full["text_key"] = full["sentence"].map(text_key)
    full["group"] = assign_groups(full)

    # ---------------- テスト / 学習用(train / dev) ----------------
    test_groups = select_groups(full, args.n_test // 2, args.split_seed)
    is_test = full["group"].isin(test_groups)
    test, pool = full[is_test].copy(), full[~is_test].copy()
    dev_groups = select_groups(pool, args.n_dev // 2, args.split_seed)
    pool["split"] = np.where(pool["group"].isin(dev_groups), "dev", "train")
    parts = {"pubmed_test": test, "pubmed_train": pool[pool["split"] == "train"],
             "pubmed_dev": pool[pool["split"] == "dev"]}
    check_disjoint(parts)

    # ---------------- SemMed: PubMedと文面が一致する行を外す ----------------
    semmed_src = os.path.join(args.data_dir, "fixed_split", SEMMED_SPLIT, "semmed")
    pubmed_test_keys, pubmed_pool_keys = set(test["text_key"]), set(pool["text_key"])
    semmed, removed = {}, []
    for name, n_expected in SEMMED_SIZES.items():
        df = pd.read_csv(os.path.join(semmed_src, f"{name}_boundary.csv"), dtype={"id": str})
        if len(df) != n_expected:
            raise ValueError(f"SemMed {name}: {len(df)} rows, expected {n_expected}")
        keys = df["sentence"].map(text_key)
        match = np.where(keys.isin(pubmed_test_keys), "pubmed_test",
                         np.where(keys.isin(pubmed_pool_keys), "pubmed_pool", ""))
        removed.append(df[match != ""].assign(semmed_part=name, matched=match[match != ""]))
        semmed[name] = df[match == ""]

    # ---------------- 書き出し ----------------
    pubmed_dir, semmed_dir = os.path.join(out_root, "pubmed"), os.path.join(out_root, "semmed")
    os.makedirs(pubmed_dir)
    os.makedirs(semmed_dir)
    fixed_split_0026.save_both_forms(test[["id", "sentence", "label"]], pubmed_dir, "test")
    fixed_split_0026.save_both_forms(pool[["id", "sentence", "label", "split"]], pubmed_dir, "pool")
    for name, df in semmed.items():
        fixed_split_0026.save_both_forms(df, semmed_dir, name)
    print(f"[Info] Saved split to {out_root}")

    # ---------------- 件数の記録 ----------------
    rows = []
    for name, df in parts.items():
        rows.append(dict(part=name, n=len(df), n_label0=int((df["label"] == 0).sum()),
                         n_label1=int((df["label"] == 1).sum()), n_pmid=df["pmid"].nunique(),
                         n_groups=df["group"].nunique(),
                         # 同じパートの中で、別の行と同じ文になっている行の数(リークではないが独立ではない)
                         n_rows_sharing_sentence=int(df["text_key"].duplicated(keep=False).sum())))
    for name, df in semmed.items():
        rows.append(dict(part=f"semmed_{name}", n=len(df), n_label0=int((df["label"] == 0).sum()),
                         n_label1=int((df["label"] == 1).sum())))
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(summary_dir, "summary.csv"), index=False)
    print(summary.to_string(index=False))
    group_sizes = full["group"].value_counts()
    print(f"[Info] PubMed groups: {len(group_sizes)} (groups with >1 rows: {(group_sizes > 1).sum()}, "
          f"max size: {group_sizes.max()})")

    removed = pd.concat(removed, ignore_index=True)
    removed.to_csv(os.path.join(summary_dir, "semmed_removed.csv"), index=False)
    print(f"[Info] SemMed rows removed (same sentence as PubMed): {len(removed)} "
          f"{removed.groupby(['semmed_part', 'matched']).size().to_dict()}")


if __name__ == "__main__":
    main()
