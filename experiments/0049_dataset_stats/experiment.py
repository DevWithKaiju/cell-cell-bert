"""
experiments/0049_dataset_stats/experiment.py

論文のデータセットの記述用の統計(2026-11-17、ユーザー依頼)。学習はしない。
対象は実験で使ったデータそのもの:
  - PubMed 800件: 0035の分割(split22)のtest 300件 + pool 500件(train 450 + dev 50)。
  - SemMed 1500件: 0035のSemMed train 1080件 + val 120件(学習に使う1200件)と、fixed_splitのSemMed test 300件。
元データ(data/pubmed/data.csv、data/semmed/data.csv)とidで突き合わせて、関係の種類(relationship)・in vitro・
PMID・細胞のIDを付ける。PubMedのidは「pmid-sent_id-ID_A-ID_B」(数値は小数表記)、SemMedのidはpred_id。

出力: outputs/0049_dataset_stats/
  summary.csv            データセットごとの件数・ラベル・PMID・細胞の種類・文の長さ・in vitroの割合
  label_types.csv        関係の種類(no / change / unidirectional / bidirectional)の件数と割合
  vitro_by_label.csv     in vitroの文の件数(ラベル別)
  split_composition.csv  PubMedの分割(split22・24・42)ごとのtest/train/devの件数とラベル・関係の種類
  top_cells_pubmed.csv   PubMedでよく出る細胞(CLのID・語)
  label_types.png        関係の種類の分布(PubMed・SemMedのドーナツ。凡例はラベル0/1ごとにまとめる)
  label_types_bar.png    同じ内容の100%積み上げ棒
  sentence_length.png    文の長さ(単語数)の分布
  top_cells_pubmed.png   PubMedでよく出る細胞の上位20
  report.txt
"""

import os
import re
import sqlite3
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
EXP_NAME = "0049_dataset_stats"
DATA = os.path.join(PROJECT_ROOT, "data")
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", EXP_NAME)
SPLITS = [22, 24, 42]
EXPECTED = {"pubmed": 800, "semmed": 1500}
REL_ORDER = ["no", "change", "unidirectional", "bidirectional"]
REL_LABEL = {"no": "No relation (0)", "change": "Change (1)", "unidirectional": "Unidirectional (1)",
             "bidirectional": "Bidirectional (1)"}
# 2026-11-17: 結果の図の色(encoderの青・橙、LoRAの紫、APIの緑、公開LLMのピンク)と被らない、彩度の低いスレート系に
# (ユーザー依頼: アカデミックな見た目、色覚によらず区別できるよう明度に段差をつける)。
# 明度(L*)はおよそ 94 / 75 / 55 / 30 で、関係なし→change→unidirectional→bidirectionalの順に暗くなる
REL_COLOR = {"no": "#eeeeee", "change": "#a9bccf", "unidirectional": "#6a87a6", "bidirectional": "#2f4a66"}
REL_TEXT = {"no": "#222222", "change": "#222222", "unidirectional": "white", "bidirectional": "white"}
# ドーナツの内側の輪(ラベル0/1)。0は外側の「関係なし」と同じ薄いグレー、1は外側の3色より暗い中立色
LABEL_COLOR = {0: "#eeeeee", 1: "#3d3d3d"}
LABEL_TEXT = {0: "#222222", 1: "white"}
DS_LABEL = {"pubmed": "PubMed", "semmed": "SemMed"}
DS_COLOR = {"pubmed": "#2a78d6", "semmed": "#e8702a"}
DPI = 600
PUBMED_ID_RE = re.compile(r"^(\d+\.0)-(\d+\.0)-(CL:\d+)-(CL:\d+)$")


def read_ids(path):
    df = pd.read_csv(path, dtype={"id": str})
    if not df["id"].is_unique:
        raise ValueError(f"Duplicated ids: {path}")
    return df


def load_pubmed():
    split_dir = os.path.join(DATA, "pubmed_group_split", "split22_test300", "pubmed")
    test = read_ids(os.path.join(split_dir, "test_replacement.csv")).assign(split="test")
    pool = read_ids(os.path.join(split_dir, "pool_replacement.csv"))
    df = pd.concat([test, pool], ignore_index=True)
    df = add_original_sentence(df, [os.path.join(split_dir, f"{s}_boundary.csv") for s in ("test", "pool")])
    if len(df) != EXPECTED["pubmed"] or not df["id"].is_unique:
        raise ValueError(f"Unexpected PubMed size: {len(df)}")
    if not df["id"].str.match(PUBMED_ID_RE).all():
        raise ValueError("Unexpected PubMed id format")

    raw = pd.read_csv(os.path.join(DATA, "pubmed", "data.csv"))
    raw = raw.dropna(subset=["label"])
    raw["id"] = (raw["pmid"].astype(float).astype(str) + "-" + raw["sent_id"].astype(float).astype(str)
                 + "-" + raw["ID_A"] + "-" + raw["ID_B"])
    if not raw["id"].is_unique:
        raise ValueError("Duplicated ids in data/pubmed/data.csv")
    m = df.merge(raw[["id", "pmid", "ID_A", "ID_B", "Selected_Term_A", "Selected_Term_B", "label", "vitro",
                      "relationship"]].rename(columns={"label": "raw_label"}), on="id", how="left",
                 validate="one_to_one")
    check_merge(m, "PubMed")
    return m


def load_semmed():
    parts = [read_ids(os.path.join(DATA, "pubmed_group_split", "split22_test300", "semmed", f"{s}_replacement.csv"))
             .assign(split=s) for s in ("train", "val")]
    parts.append(read_ids(os.path.join(DATA, "fixed_split", "split22_train1200_test300", "semmed",
                                       "test_replacement.csv")).assign(split="test"))
    df = pd.concat(parts, ignore_index=True)
    df = add_original_sentence(df, [os.path.join(DATA, "pubmed_group_split", "split22_test300", "semmed",
                                                 f"{s}_boundary.csv") for s in ("train", "val")]
                               + [os.path.join(DATA, "fixed_split", "split22_train1200_test300", "semmed",
                                               "test_boundary.csv")])
    if len(df) != EXPECTED["semmed"] or not df["id"].is_unique:
        raise ValueError(f"Unexpected SemMed size or duplicated ids: {len(df)}")

    raw = pd.read_csv(os.path.join(DATA, "semmed", "data.csv"))
    # 元データにはpred_idが空の行と、同じpred_idが2回ある行(中身も同じ)がある。使った1500件のidに絞り、
    # 完全に同じ行は1つにまとめ、それでも重なるidがあれば止める
    raw["id"] = raw["pred_id"].astype(float).astype(str)
    raw = raw[raw["id"].isin(df["id"])].drop_duplicates(
        subset=["id", "sub_name", "obj_name", "label", "vitro", "relationship"])
    if not raw["id"].is_unique:
        raise ValueError(f"Conflicting rows for the same pred_id: {raw.loc[raw['id'].duplicated(), 'id'].tolist()[:5]}")
    m = df.merge(raw[["id", "sub_name", "obj_name", "label", "vitro", "relationship"]]
                 .rename(columns={"label": "raw_label"}), on="id", how="left", validate="one_to_one")
    check_merge(m, "SemMed")
    return m


def check_merge(m, name):
    """全行が元データと突き合い、ラベルが一致し、関係の種類がラベルと矛盾しないことを確かめる。"""
    if m["raw_label"].isna().any():
        raise ValueError(f"{name}: {m['raw_label'].isna().sum()} rows not found in the raw data")
    if not (m["raw_label"].astype(int) == m["label"]).all():
        raise ValueError(f"{name}: labels differ from the raw data")
    if not m["relationship"].isin(REL_ORDER).all():
        raise ValueError(f"{name}: unexpected relationship values {set(m['relationship']) - set(REL_ORDER)}")
    if not ((m["relationship"] == "no") == (m["label"] == 0)).all():
        raise ValueError(f"{name}: relationship 'no' does not match label 0")


def add_original_sentence(df, boundary_paths):
    """replacement形式の文は細胞名が[CELL0]の1語になるので、文長はboundary形式から<E0>等のタグを外した元の文で数える
    (2026-11-18修正。以前はreplacement形式で数えていて、文長を短く出していた)。"""
    b = pd.concat([read_ids(p) for p in boundary_paths], ignore_index=True)
    if not b["id"].is_unique:
        raise ValueError("Duplicated ids in boundary files")
    b["sentence_orig"] = b["sentence"].str.replace(r"</?E[01]>", "", regex=True)
    if b["sentence_orig"].str.contains(r"<[^>]+>|\[CELL", regex=True).any():
        raise ValueError("Unexpected markup left in original sentences")
    m = df.merge(b[["id", "sentence_orig"]], on="id", how="left", validate="one_to_one")
    if m["sentence_orig"].isna().any():
        raise ValueError(f"{m['sentence_orig'].isna().sum()} rows have no boundary sentence")
    return m


def n_words(sentences):
    return sentences.str.split().str.len()


SEMMEDDB_DIR = os.path.join(DATA, "raw", "semmed", "01_semmed_db")
SEMMED_PMID_CACHE = os.path.join(OUT_DIR, "semmed_pmids.csv")


def norm_text(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def add_semmed_pmid(df):
    """SemMedのidはSemMedDBのpred_id。SemMedDBの全ファイルからpred_id -> sent_id -> pmid と文を引き、
    元の文(タグを外したもの)と文面(英数字の小文字)が一致する行だけを採る(2026-11-18、ユーザー依頼)。
    結果はsemmed_pmids.csvに保存し、次からはそれを読む。"""
    if not os.path.exists(SEMMED_PMID_CACHE):
        ids = sorted({int(float(i)) for i in df["id"]})
        marks = ",".join("?" * len(ids))
        rows = []
        files = sorted(f for f in os.listdir(SEMMEDDB_DIR) if f.endswith("_semmed.db"))
        for f in files:
            con = sqlite3.connect(f"file:{os.path.join(SEMMEDDB_DIR, f)}?mode=ro", uri=True)
            rows += [(f, *r) for r in con.execute(
                f"SELECT ps.pred_id, i.pmid, s.sentence FROM pred_sent ps JOIN id i ON i.sent_id = ps.sent_id "
                f"JOIN sentence s ON s.sent_id = ps.sent_id WHERE ps.pred_id IN ({marks})", ids)]
            con.close()
        hits = pd.DataFrame(rows, columns=["shard", "pred_id", "pmid", "db_sentence"])
        hits.to_csv(SEMMED_PMID_CACHE, index=False)
        print(f"[Info] Saved {SEMMED_PMID_CACHE} ({len(hits)} rows from {len(files)} files)")
    hits = pd.read_csv(SEMMED_PMID_CACHE)
    hits["id"] = hits["pred_id"].astype(float).astype(str)
    orig = df.set_index("id")["sentence_orig"].map(norm_text)
    hits = hits[hits["id"].isin(orig.index)]
    hits = hits[hits["db_sentence"].astype(str).map(norm_text).to_numpy() == orig.loc[hits["id"]].to_numpy()]
    pm = hits.groupby("id")["pmid"].agg(lambda s: sorted(set(s)))
    if (pm.str.len() > 1).any():
        raise ValueError(f"pred_ids mapped to several PMIDs: {pm[pm.str.len() > 1].head().to_dict()}")
    missing = sorted(set(df["id"]) - set(pm.index))
    if missing:
        raise ValueError(f"{len(missing)} SemMed items have no matching SemMedDB sentence, e.g. {missing[:5]}")
    return df.assign(pmid=df["id"].map(pm.str[0]))


def summarize(name, df, cells):
    lengths = n_words(df["sentence_orig"])
    row = dict(dataset=DS_LABEL[name], n=len(df), n_pos=int((df["label"] == 1).sum()),
               n_neg=int((df["label"] == 0).sum()), pos_rate=(df["label"] == 1).mean(),
               n_cell_types=len(cells), words_median=lengths.median(), words_mean=lengths.mean(),
               words_min=lengths.min(), words_max=lengths.max(), vitro_rate=df["vitro"].astype(bool).mean())
    row["n_pmid"] = df["pmid"].nunique() if "pmid" in df else np.nan
    return row


def plot_label_types(rel):
    fig, ax = plt.subplots(figsize=(7.5, 2.6))
    datasets = list(DS_LABEL)
    for i, ds in enumerate(datasets):
        left = 0.0
        sub = rel[rel["dataset"] == DS_LABEL[ds]].set_index("relationship")
        for r in REL_ORDER:
            frac, n = sub.loc[r, "fraction"], sub.loc[r, "n"]
            # 隣の区切りとの間に背景色の細い隙間を入れる
            ax.barh(i, frac, left=left, color=REL_COLOR[r], edgecolor="white", linewidth=1.5, height=0.6)
            if frac >= 0.03:
                ax.text(left + frac / 2, i, f"{n}\n({frac:.0%})", ha="center", va="center",
                        fontsize=7 if frac >= 0.07 else 5.5,
                        color=REL_TEXT[r])
            left += frac
    ax.set_yticks(range(len(datasets)), [f"{DS_LABEL[d]}\n(n={int(rel[rel['dataset'] == DS_LABEL[d]]['n'].sum())})"
                                         for d in datasets])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.spines[["top", "right"]].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=REL_COLOR[r], edgecolor="#555555", linewidth=0.6, label=REL_LABEL[r])
               for r in REL_ORDER]
    ax.legend(handles=handles, ncol=4, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    # 論文の図なのでタイトルは付けない(説明はキャプションに書く、2026-11-19)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "label_types_bar.png"), dpi=DPI)
    plt.close(fig)


def plot_label_types_pie(rel):
    """関係の種類のドーナツ(2026-11-17 ユーザー依頼)。論文の図の体裁: パネル記号(a)(b)とタイトル、扇形の中に割合、
    右に凡例(ラベル0/1ごとにまとめる。label 1 = change + unidirectional + bidirectional)、中央に件数。
    棒の版はlabel_types_bar.png。"""
    from matplotlib.lines import Line2D
    edge = dict(edgecolor="#4d4d4d", linewidth=0.5)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for k, (ax, ds) in enumerate(zip(axes, DS_LABEL)):
        sub = rel[rel["dataset"] == DS_LABEL[ds]].set_index("relationship").loc[REL_ORDER]
        total = int(sub["n"].sum())
        wedges, _ = ax.pie(sub["n"], radius=1.0, colors=[REL_COLOR[r] for r in REL_ORDER], startangle=90,
                           counterclock=False, wedgeprops=dict(width=0.42, **edge))
        for w, r in zip(wedges, REL_ORDER):
            frac = sub.loc[r, "fraction"]
            ang = np.deg2rad((w.theta1 + w.theta2) / 2)
            if frac >= 0.08:
                ax.text(0.79 * np.cos(ang), 0.79 * np.sin(ang), f"{frac * 100:.1f}%", ha="center", va="center",
                        fontsize=7, color=REL_TEXT[r])
            else:
                # 細い扇形は、輪のすぐ外から短い引き出し線を出し、水平に折って書く(輪から離れすぎないように)
                cx, cy = np.cos(ang), np.sin(ang)
                side = 1 if cx >= 0 else -1
                x1, y1 = 1.08 * cx, 1.08 * cy
                ax.plot([1.0 * cx, x1, x1 + 0.1 * side], [1.0 * cy, y1, y1], color="#4d4d4d", lw=0.5)
                ax.text(x1 + 0.13 * side, y1, f"{frac * 100:.1f}%", ha="left" if side > 0 else "right",
                        va="center", fontsize=7, color="#222222")
        ax.text(0, 0, f"n = {total:,}", ha="center", va="center", fontsize=8, color="#222222")
        ax.set_title(f"({'ab'[k]}) {DS_LABEL[ds]}", fontsize=9, loc="center", color="#222222")
        ax.set_aspect("equal")
    # 凡例: ラベル0/1ごとに見出しを付けてまとめる(見出しは空のハンドル)
    blank = Line2D([], [], linestyle="none")
    handles = [blank, plt.Rectangle((0, 0), 1, 1, facecolor=REL_COLOR["no"], **edge),
               blank] + [plt.Rectangle((0, 0), 1, 1, facecolor=REL_COLOR[r], **edge) for r in REL_ORDER[1:]]
    labels = ["Label 0", "No relation", "Label 1"] + [REL_LABEL[r].split(" (")[0] for r in REL_ORDER[1:]]
    leg = fig.legend(handles, labels, loc="center right", fontsize=7.5, frameon=False, handlelength=1.1,
                     borderaxespad=0.3, labelspacing=0.45)
    for t, lab in zip(leg.get_texts(), labels):
        if lab.startswith("Label"):
            t.set_fontweight("bold")
            t.set_x(-18)   # 見出しは色の四角の位置から始める
    fig.subplots_adjust(left=0.01, right=0.80, top=0.90, bottom=0.03, wspace=0.08)
    fig.savefig(os.path.join(OUT_DIR, "label_types.png"), dpi=DPI)
    plt.close(fig)


def plot_sentence_length(data):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    bins = np.arange(0, 101, 4)
    for ds, df in data.items():
        lengths = n_words(df["sentence_orig"]).clip(upper=100)
        ax.hist(lengths, bins=bins, density=True, histtype="step", linewidth=2, color=DS_COLOR[ds],
                label=f"{DS_LABEL[ds]} (median {n_words(df['sentence_orig']).median():.0f})")
    ax.set_xlabel("Sentence length (words; >100 shown at 100)")
    ax.set_ylabel("Density")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "sentence_length.png"), dpi=DPI)
    plt.close(fig)


def plot_top_cells(top):
    fig, ax = plt.subplots(figsize=(6, 5))
    t = top.head(20).iloc[::-1]
    ax.barh(range(len(t)), t["n"], color=DS_COLOR["pubmed"], height=0.7)
    ax.set_yticks(range(len(t)), t["term"], fontsize=7)
    for i, n in enumerate(t["n"]):
        ax.text(n + 0.5, i, str(n), va="center", fontsize=6, color="#444444")
    ax.set_xlabel("Occurrences in PubMed 800 (cell A or B)")
    # 論文の図なのでタイトルは付けない(説明はキャプションに書く、2026-11-19)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "top_cells_pubmed.png"), dpi=DPI)
    plt.close(fig)


def split_composition(pubmed):
    """各分割のtest/train/devの件数・ラベル・関係の種類。分割のファイルの全idがPubMed 800件と一致することを確かめる。"""
    rel = pubmed.set_index("id")["relationship"]
    rows = []
    for s in SPLITS:
        d = os.path.join(DATA, "pubmed_group_split", f"split{s}_test300", "pubmed")
        test = read_ids(os.path.join(d, "test_replacement.csv")).assign(part="test")
        pool = read_ids(os.path.join(d, "pool_replacement.csv")).rename(columns={"split": "part"})
        df = pd.concat([test, pool], ignore_index=True)
        if set(df["id"]) != set(pubmed["id"]) or len(df) != len(pubmed):
            raise ValueError(f"split{s} does not cover exactly the PubMed 800")
        df["relationship"] = df["id"].map(rel)
        for part, g in df.groupby("part"):
            row = dict(split=f"split{s}", part=part, n=len(g), n_pos=int((g["label"] == 1).sum()),
                       n_neg=int((g["label"] == 0).sum()))
            row.update({r: int((g["relationship"] == r).sum()) for r in REL_ORDER})
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    pubmed, semmed = load_pubmed(), add_semmed_pmid(load_semmed())
    data = {"pubmed": pubmed, "semmed": semmed}

    pubmed_cells = Counter(list(pubmed["ID_A"]) + list(pubmed["ID_B"]))
    id2term = {}
    for a, b in (("ID_A", "Selected_Term_A"), ("ID_B", "Selected_Term_B")):
        for i, t in zip(pubmed[a], pubmed[b]):
            id2term.setdefault(i, Counter())[t] += 1
    semmed_cells = Counter(list(semmed["sub_name"].str.lower()) + list(semmed["obj_name"].str.lower()))

    summary = pd.DataFrame([summarize("pubmed", pubmed, pubmed_cells), summarize("semmed", semmed, semmed_cells)])
    summary.to_csv(os.path.join(OUT_DIR, "summary.csv"), index=False)

    rel_rows = []
    for ds, df in data.items():
        counts = df["relationship"].value_counts()
        for r in REL_ORDER:
            rel_rows.append(dict(dataset=DS_LABEL[ds], relationship=r, label=0 if r == "no" else 1,
                                 n=int(counts.get(r, 0)), fraction=counts.get(r, 0) / len(df)))
    rel = pd.DataFrame(rel_rows)
    rel.to_csv(os.path.join(OUT_DIR, "label_types.csv"), index=False)

    vitro = pd.concat([pd.crosstab(df["label"], df["vitro"].astype(bool)).assign(dataset=DS_LABEL[ds])
                       for ds, df in data.items()]).reset_index()
    vitro.to_csv(os.path.join(OUT_DIR, "vitro_by_label.csv"), index=False)

    comp = split_composition(pubmed)
    comp.to_csv(os.path.join(OUT_DIR, "split_composition.csv"), index=False)

    top = pd.DataFrame([dict(cl_id=i, term=id2term[i].most_common(1)[0][0], n=n)
                        for i, n in pubmed_cells.most_common()])
    top.to_csv(os.path.join(OUT_DIR, "top_cells_pubmed.csv"), index=False)

    plot_label_types(rel)
    plot_label_types_pie(rel)
    plot_sentence_length(data)
    plot_top_cells(top)

    with open(os.path.join(OUT_DIR, "report.txt"), "w") as f:
        f.write("0049 データセットの統計\n\n")
        f.write("全体(細胞の種類: PubMedはCLのID、SemMedは名前の種類。PMIDはPubMedのみ):\n")
        f.write(summary.round(3).to_string(index=False) + "\n\n")
        f.write("関係の種類:\n" + rel.round(3).to_string(index=False) + "\n\n")
        f.write("in vitro(列: vitro):\n" + vitro.to_string(index=False) + "\n\n")
        f.write("PubMedの分割ごとの構成:\n" + comp.to_string(index=False) + "\n\n")
        f.write("PubMedでよく出る細胞(上位20):\n" + top.head(20).to_string(index=False) + "\n")
    print(open(os.path.join(OUT_DIR, "report.txt")).read())


if __name__ == "__main__":
    main()
