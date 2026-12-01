import colorsys
import pandas as pd
import numpy as np
import os
import re
import argparse
import sys
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

sys.path.append(os.environ.get("PROJECT_ROOT", os.path.join(os.path.dirname(__file__), '../..')))
from src.cc_bert.utils import apply_boundary_tags, normalize_boundary_tags, strip_bracket_annotations

PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.path.join(os.path.dirname(__file__), '../..'))
EXP_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "0001_ft_preprocess")

def to_replacement(text):
    t = str(text)
    t = re.sub(r'<E0>.*?</E0>', '[CELL0]', t)
    t = re.sub(r'<E1>.*?</E1>', '[CELL1]', t)
    t = re.sub(r'\[CELL([01])\]s\b', r'[CELL\1]', t)
    t = re.sub(r'\[CELL([01])\]es\b', r'[CELL\1]', t)
    # normalize
    m = re.search(r'\[CELL[01]\]', t)
    if m and m.group() == '[CELL1]':
        tmp_token = '[TMP_CELL_TOKEN]'
        t = t.replace('[CELL0]', tmp_token).replace('[CELL1]', '[CELL0]').replace(tmp_token, '[CELL1]')
    return t


def parse_args():
    parser = argparse.ArgumentParser(description="Data Preprocessing for 0001_preprocess")
    parser.add_argument("--seed", type=int, default=22, help="Seed for directory name and train/test split")
    parser.add_argument("--data_dir", type=str, default=os.environ.get("DATASET_DIR", "data"), help="Root data directory")
    parser.add_argument(
        "--plot_only",
        action="store_true",
        help="label/relationship内訳の二重ドーナツ図のみを生成する。process_pubmed/process_semmed"
             "(train/test分割の再生成、data/配下への書き込み)は一切実行しない。",
    )
    return parser.parse_args()


def _lighten(hex_color, amount):
    """hex_colorをHLS空間でamount(0-1)だけ明るくする(単一色相の濃淡ランプ生成用)。"""
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    l = l + (1 - l) * amount
    r, g, b = colorsys.hls_to_rgb(h, l, s)
    return f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"


def _label_relationship_composition(csv_path, head_n):
    """process_semmed()/process_pubmed()が実際に学習・評価へ回す行(先頭からhead_n件ずつ)に
    絞った上で、label(0/1) x relationship種別の件数を集計する。

    - labelが欠損の行は除外する(アノテーション未確定行。0018_create_ds_for_hfで既知)。
    - not_cell列が存在する場合(semmed)は、process_semmed()と同じくnot_cell==FALSEのみを対象にする。
    - process_semmed()/process_pubmed()と同じ順序で、元のCSV行順のままlabel==0側・label==1側
      それぞれ独立に先頭head_n件を採用する(母集団がhead_n未満ならそのまま全件)。
    - label=0はrelationship=="no"のみ、label=1はSUBTYPE_ORDERのいずれかのみを想定する
      fail-fastな前提。想定外の値が混ざっていたら例外を出す(サイレントに無視しない)。
    """
    df = pd.read_csv(csv_path)
    n_total = len(df)

    df = df.dropna(subset=["label"]).copy()
    n_missing_label = n_total - len(df)
    df["label"] = df["label"].astype(int)

    if "not_cell" in df.columns:
        df["not_cell_str"] = df["not_cell"].astype(str).str.strip().str.upper()
        df = df[df["not_cell_str"] == "FALSE"]

    df_0 = df[df["label"] == 0].head(head_n)
    df_1 = df[df["label"] == 1].head(head_n)

    rel0 = set(df_0["relationship"].unique())
    if rel0 - {"no"}:
        raise ValueError(f"{csv_path}: label=0 に想定外のrelationship値があります: {rel0 - {'no'}}")

    rel1 = set(df_1["relationship"].unique())
    if rel1 - set(SUBTYPE_ORDER):
        raise ValueError(f"{csv_path}: label=1 に想定外のrelationship値があります: {rel1 - set(SUBTYPE_ORDER)}")

    n_label0 = len(df_0)
    subtype_counts = (
        df_1["relationship"]
        .value_counts()
        .reindex(SUBTYPE_ORDER, fill_value=0)
        .astype(int)
    )
    return n_total, n_missing_label, n_label0, subtype_counts


# process_semmed()/process_pubmed()が実際に採用する先頭N件(train/testに使われる母数)
HEAD_N = {"semmed": 750, "pubmed": 400}

SUBTYPE_ORDER = ["change", "unidirectional", "bidirectional"]
COLOR_LABEL0 = "#2a78d6"  # blue (dataviz skill categorical slot1)
COLOR_LABEL1 = "#eb6834"  # orange (dataviz skill categorical slot2)
# 内側(label)と同じ色相を_lighten()で明るくして外側(relationship内訳)にする。
# 両ファミリーで同じ関数・似た明度レンジを使うことで、片方だけ薄く/濃く浮くのを防ぐ。
OUTER_COLOR_NO = _lighten(COLOR_LABEL0, 0.40)  # label0側の唯一の子カテゴリ"no"
OUTER_COLORS_SUBTYPE = [_lighten(COLOR_LABEL1, a) for a in (0.55, 0.32, 0.12)]  # change/uni/bi(浅い順)


def _add_wedge_labels(ax, wedges, sizes, names, radius, width, color, fontsize):
    """ウェッジの中にカテゴリ名・%を横書きで直接書き込む。

    ax.pie()のwedgeprops=dict(width=W)はradiusを外縁とする幅Wのリングを描くので、
    ラベルはリングの中心線(radius - W/2)上に置く(radius*0.85だと外縁からはみ出す)。
    """
    total = sum(sizes)
    r_mid = radius - width / 2.0
    for w, s, name in zip(wedges, sizes, names):
        if s == 0 or total == 0:
            continue
        ang = np.deg2rad((w.theta1 + w.theta2) / 2.0)
        x, y = r_mid * np.cos(ang), r_mid * np.sin(ang)
        pct = s / total * 100
        ax.text(x, y, f"{name}\n{pct:.1f}%", ha="center", va="center",
                fontsize=fontsize, color=color, fontweight="bold", linespacing=1.3)


def plot_label_composition_donut(data_dir, output_dir):
    """SemMed/PubMedそれぞれについて、label(内側リング)とrelationship種別(外側リング)の
    構成比を二重ドーナツ図として`output_dir`にPNG保存する(Figure 2用)。

    process_semmed()/process_pubmed()が実際にtrain/testへ回す先頭N件(HEAD_N)に絞った
    データを対象にする。読み込むのは生データ(data/{semmed,pubmed}/data.csv)のみで、
    process_pubmed/process_semmedが書き込むtrain/test分割ファイル
    (data/{semmed,pubmed}/{seed}/*.csv)には一切触れない。
    """
    sns.set_theme(style="whitegrid")
    os.makedirs(output_dir, exist_ok=True)

    datasets = [
        ("semmed", os.path.join(data_dir, "semmed", "data.csv"), HEAD_N["semmed"]),
        ("pubmed", os.path.join(data_dir, "pubmed", "data.csv"), HEAD_N["pubmed"]),
    ]

    for name, csv_path, head_n in datasets:
        if not os.path.exists(csv_path):
            print(f"[Warning] {name}: raw data not found at {csv_path}, skip.")
            continue

        n_total, n_missing_label, n_label0, subtype_counts = _label_relationship_composition(csv_path, head_n)
        n_label1 = int(subtype_counts.sum())
        n_labeled = n_label0 + n_label1
        print(f"[{name}] raw rows={n_total}, excluded (no label)={n_missing_label}, "
              f"used (head({head_n}) per label)={n_labeled}")

        inner_sizes = [n_label0, n_label1]
        outer_sizes = [n_label0] + list(subtype_counts.values)
        outer_colors = [OUTER_COLOR_NO] + OUTER_COLORS_SUBTYPE

        fig, ax = plt.subplots(figsize=(9, 9))

        outer_radius, outer_width = 1.0, 0.30
        inner_radius, inner_width = 0.70, 0.30

        wedges_outer, _ = ax.pie(
            outer_sizes, radius=outer_radius, colors=outer_colors,
            wedgeprops=dict(width=outer_width, edgecolor="white", linewidth=2),
            startangle=90, counterclock=False,
        )
        wedges_inner, _ = ax.pie(
            inner_sizes, radius=inner_radius, colors=[COLOR_LABEL0, COLOR_LABEL1],
            wedgeprops=dict(width=inner_width, edgecolor="white", linewidth=2),
            startangle=90, counterclock=False,
        )

        # 凡例(色の対応表)を見に行かなくても済むよう、ラベル名・%はどちらのリングも
        # ウェッジの中に横書きで直接書き込む(グラフ外への引き出し線は使わない)。
        _add_wedge_labels(
            ax, wedges_inner, inner_sizes, ["label=0", "label=1"],
            inner_radius, inner_width, color="white", fontsize=13,
        )
        _add_wedge_labels(
            ax, wedges_outer, outer_sizes, ["no"] + SUBTYPE_ORDER,
            outer_radius, outer_width, color="#222222", fontsize=11,
        )

        display_name = {"semmed": "SemMed", "pubmed": "PubMed"}[name]
        ax.set_title(f"label composition ({display_name})", fontsize=20, pad=4)

        plot_path = os.path.join(output_dir, f"{name}_label_composition_donut.png")
        plt.savefig(plot_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"[{name}] Saved donut chart to {plot_path}")

        summary_rows = [{"label": 0, "relationship": "no", "count": n_label0,
                          "ratio_of_labeled": n_label0 / n_labeled}]
        for s, cnt in zip(SUBTYPE_ORDER, subtype_counts.values):
            summary_rows.append({"label": 1, "relationship": s, "count": int(cnt),
                                  "ratio_of_labeled": int(cnt) / n_labeled})
        csv_out_path = os.path.join(output_dir, f"{name}_label_composition.csv")
        pd.DataFrame(summary_rows).to_csv(csv_out_path, index=False)
        print(f"[{name}] Saved composition summary to {csv_out_path}")

def build_pubmed_pool(data_dir):
    """PubMedのテストの母集団(ラベルごとに先頭400件)を、境界タグ形式で返す。
    返り値: (label==0の400件, label==1の400件)。0026_fixed_split_preprocessからも使う。"""
    raw_path = os.path.join(data_dir, "pubmed", "data.csv")
    df = pd.read_csv(raw_path)

    # sent_id/ID_A/ID_Bが同じ行(=同一の文・エンティティペア)が重複して
    # 存在する場合、先頭の1件だけを残す(head(400)がちょうど全件になる
    # ラベルがあると、重複がそのままhead(400)に残ってしまうため)。
    # sent_idは通し番号でpmidと1対1対応しているため、pmidはキーに含めない。
    df = df.drop_duplicates(subset=["sent_id", "ID_A", "ID_B"]).reset_index(drop=True)

    # Restore boundary tags: [CELL0] -> <E0>Selected_Term_A</E0>, [CELL1] -> <E1>Selected_Term_B</E1>
    # 直後の複数形語尾(s/es)はタグの内側に入れる([CELL0]s -> <E0>Selected_Term_As</E0>)。
    # SemMed側(apply_boundary_tags)と同じ規約にそろえるため(2026-10-24修正。
    # それまではPubMedのBだけ<E0>T cell</E0>sの形になっていた)。判定はto_replacementの
    # 語尾除去と同じ\bの規則で、Rの出力は変わらない。
    def restore_boundary(row):
        sent = str(row["Sentence"])
        term_a = str(row["Selected_Term_A"])
        term_b = str(row["Selected_Term_B"])
        sent = re.sub(r'\[CELL0\](?:(es|s)\b)?', lambda m: f"<E0>{term_a}{m.group(1) or ''}</E0>", sent)
        sent = re.sub(r'\[CELL1\](?:(es|s)\b)?', lambda m: f"<E1>{term_b}{m.group(1) or ''}</E1>", sent)
        if "[CELL0]" in sent or "[CELL1]" in sent:
            raise ValueError(f"[PubMed] [CELLn] left after restoring boundary tags: {sent}")
        return sent
    df["Sentence"] = df.apply(restore_boundary, axis=1).apply(normalize_boundary_tags)

    return df[df["label"] == 0].head(400), df[df["label"] == 1].head(400)


def finalize_pubmed(df):
    """idを付け、id/sentence/labelの3列にする。0026_fixed_split_preprocessからも使う。"""
    df = df.copy()
    # IDの作成: pmid-sent_id-ID_A-ID_B
    df["id"] = (
        df["pmid"].astype(str) + "-" +
        df["sent_id"].astype(str) + "-" +
        df["ID_A"].astype(str) + "-" +
        df["ID_B"].astype(str)
    )

    # 列名の変更: Sentence -> sentence
    df = df.rename(columns={"Sentence": "sentence"})

    # 必要な列だけを抽出
    return df[["id", "sentence", "label"]]


def process_pubmed(data_dir, seed):
    raw_path = os.path.join(data_dir, "pubmed", "data.csv")
    if not os.path.exists(raw_path):
        print(f"[Warning] PubMed raw data not found at {raw_path}")
        return

    df_pool_0, df_pool_1 = build_pubmed_pool(data_dir)

    # Balance labels (75 each, shuffled by seed, restricted to the original 800 items)
    df_0 = df_pool_0.sample(n=75, random_state=seed)
    df_1 = df_pool_1.sample(n=75, random_state=seed)

    # 0と1を75件ずつ取得して結合し、再度シャッフル
    df_balanced = pd.concat([df_0, df_1]).sample(frac=1, random_state=seed)

    df_final = finalize_pubmed(df_balanced)

    # 保存
    out_dir = os.path.join(data_dir, "pubmed", str(seed))
    os.makedirs(out_dir, exist_ok=True)
    
    df_final_boundary = df_final.copy()
    df_final_replacement = df_final.copy()
    df_final_replacement["sentence"] = df_final_replacement["sentence"].apply(to_replacement)
    
    df_final_boundary.to_csv(os.path.join(out_dir, "test_boundary.csv"), index=False)
    df_final_replacement.to_csv(os.path.join(out_dir, "test_replacement.csv"), index=False)
    print(f"[PubMed] Saved boundary and replacement test files to {out_dir}")

def build_semmed_pool(data_dir):
    """SemMedのtrain/testの母集団(ラベルごとに先頭750件、計1500件)を、
    境界タグ形式のid/sentence/labelの3列で返す。0026_fixed_split_preprocessからも使う。"""
    raw_path = os.path.join(data_dir, "semmed", "data.csv")
    df = pd.read_csv(raw_path)
    
    # not_cell == False のもののみ抽出
    # 文字列でもboolでも対応できるようにする
    df["not_cell_str"] = df["not_cell"].astype(str).str.strip().str.upper()
    df = df[df["not_cell_str"] == "FALSE"]
    print(f"[Debug] After not_cell == False filter, size is {len(df)}")
    
    # Labelの欠損値（NaN）を除外してからintに変換
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    # pred_idが重複する行(=元データ側の重複行)は先頭の1件だけを残す
    # (head(750)がちょうど全件になるラベルがあると、重複がそのまま
    # head(750)に残ってしまうため)。文(ann_other_cleaned)に記号表記ゆれが
    # あり文面一致での判定は厳密すぎるため、pred_idのみで判定する。
    df = df.drop_duplicates(subset=["pred_id"]).reset_index(drop=True)

    # Labelを750ずつ取得して結合
    df_0 = df[df["label"] == 0].head(750)
    df_1 = df[df["label"] == 1].head(750)
    print(f"[Debug] df_0 size: {len(df_0)}, df_1 size: {len(df_1)}")
    
    df_balanced = pd.concat([df_0, df_1])
    print(f"[Debug] balanced size: {len(df_balanced)}")
    
    if len(df_balanced) == 0:
        raise ValueError("Balanced dataframe is empty. Check filtering conditions.")
        
    # IDの作成: pred_id
    df_balanced["id"] = df_balanced["pred_id"]
    
    # 列名の変更: ann_other_cleaned -> sentence
    df_balanced = df_balanced.rename(columns={"ann_other_cleaned": "sentence"})
    
    # 【】括弧を境界タグに変換し、出現順序を正規化する。その後、エンティティとは
    # 無関係な「」(修飾語の注釈)も含め、残存する括弧記号を削除してからtrain/test
    # に分割する。
    df_balanced["sentence"] = (
        df_balanced["sentence"]
        .apply(apply_boundary_tags)
        .apply(normalize_boundary_tags)
        .apply(strip_bracket_annotations)
    )
    
    # 必要な列だけを抽出
    return df_balanced[["id", "sentence", "label"]].copy()


def process_semmed(data_dir, seed):
    raw_path = os.path.join(data_dir, "semmed", "data.csv")
    if not os.path.exists(raw_path):
        print(f"[Warning] SemMed raw data not found at {raw_path}")
        return

    df_final_boundary = build_semmed_pool(data_dir)
    df_final_replacement = df_final_boundary.copy()
    df_final_replacement["sentence"] = df_final_replacement["sentence"].apply(to_replacement)
    
    # 1350(train) と 150(test) に分割 (stratifyでラベル比率を維持)
    test_size = 150 if len(df_final_boundary) >= 1500 else 0.1
    
    df_train_boundary, df_test_boundary = train_test_split(
        df_final_boundary, 
        test_size=test_size, 
        stratify=df_final_boundary["label"], 
        random_state=seed
    )
    df_train_replacement, df_test_replacement = train_test_split(
        df_final_replacement, 
        test_size=test_size, 
        stratify=df_final_replacement["label"], 
        random_state=seed
    )
    
    # 保存
    out_dir = os.path.join(data_dir, "semmed", str(seed))
    os.makedirs(out_dir, exist_ok=True)
    
    df_train_boundary.to_csv(os.path.join(out_dir, "train_boundary.csv"), index=False)
    df_test_boundary.to_csv(os.path.join(out_dir, "test_boundary.csv"), index=False)
    df_train_replacement.to_csv(os.path.join(out_dir, "train_replacement.csv"), index=False)
    df_test_replacement.to_csv(os.path.join(out_dir, "test_replacement.csv"), index=False)
    print(f"[SemMed] Saved boundary and replacement files to {out_dir}")

def main():
    args = parse_args()
    print(f"Starting preprocessing...")
    print(f"Data Dir: {args.data_dir}")
    print(f"Seed    : {args.seed}")

    if args.plot_only:
        print("[plot_only] Generating label composition donut charts only "
              "(train/test split will NOT be regenerated).")
        plot_label_composition_donut(args.data_dir, EXP_OUTPUT_DIR)
        print("Plot-only run completed successfully.")
        return

    process_pubmed(args.data_dir, args.seed)
    process_semmed(args.data_dir, args.seed)

    print("Preprocessing completed successfully.")

if __name__ == "__main__":
    main()