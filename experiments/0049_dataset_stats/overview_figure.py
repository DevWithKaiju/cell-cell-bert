"""
experiments/0049_dataset_stats/overview_figure.py

論文の実験概要の図(2026-11-17、ユーザー依頼)。元の図(outputs/0049_dataset_stats/image.png、旧研究のencoderだけの図)
の体裁(3パネル・パネルごとの色・円柱のアイコン)を引き継ぎ、今回の研究の内容に合わせて描き直す。
  (A) Data construction: PubMed 800件(PMIDでまとめた分割 train 450 / dev 50 / test 300、分割3通り)と
      SemMed 1,500件(train 1,200 / test 300)。PubMedはCPTのコーパスにもなる。
  (B) Models: 上がencoder(実体の表現 2 x 事前学習 2 x 分類器 3 = 12構成、学習データ2通り、10 seed)、
      下がdecoder(QA4REの4-shotで公開LLM 11モデル・13条件(Qwen3.8-27Bとgemma-4-31Bは思考なし・ありの2条件)、
      OpenAI API 8条件、gemma-4のLoRA)。
  (C) Evaluation: PubMed test 300件(主)とSemMed test 300件、指標。
出力: outputs/0049_dataset_stats/overview.svg と overview.png(600 dpi)。SVGは文字をテキストのまま残す(編集用)。
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "0049_dataset_stats")

# 元の図の配色を引き継ぐ
BLUE, GREEN, ORANGE = "#1f4e79", "#2e7d32", "#b5520f"
BLUE_EDGE, GREEN_EDGE, ORANGE_EDGE = "#8fb3d9", "#9ccc8a", "#f0a868"
PUBMED, PUBMED_FILL = "#a3336b", "#f6dbe7"
SEMMED, SEMMED_FILL = "#5b4a9e", "#e3def5"
BOX_FILL, BOX_EDGE = "#e6f2e1", "#4f9a4a"
INK = "#222222"

plt.rcParams["svg.fonttype"] = "none"   # SVGの文字をパスにしない(あとで編集できるように)


def rbox(ax, x, y, w, h, text, fc=BOX_FILL, ec=BOX_EDGE, fs=8.5, bold=True, lw=1.4, color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", color=color, linespacing=1.15)


def cylinder(ax, cx, cy, w, h, fc, ec, text="", fs=8.5, lw=1.4, dark=False):
    """データの円柱。(cx, cy)は中心。darkならデータベースのアイコン(塗りつぶし・横線あり)。"""
    e = h * 0.18
    ax.add_patch(Rectangle((cx - w / 2, cy - h / 2 + e / 2), w, h - e, fc=fc, ec="none"))
    ax.add_patch(Ellipse((cx, cy - h / 2 + e / 2), w, e, fc=fc, ec=ec, lw=lw))
    ax.add_patch(Rectangle((cx - w / 2, cy - h / 2 + e / 2), w, h - e, fc=fc, ec="none"))
    ax.plot([cx - w / 2, cx - w / 2], [cy - h / 2 + e / 2, cy + h / 2 - e / 2], color=ec, lw=lw)
    ax.plot([cx + w / 2, cx + w / 2], [cy - h / 2 + e / 2, cy + h / 2 - e / 2], color=ec, lw=lw)
    ax.add_patch(Ellipse((cx, cy + h / 2 - e / 2), w, e, fc=fc, ec=ec, lw=lw))
    if dark:
        for k in (1, 2):
            yy = cy + h / 2 - e / 2 - k * (h - e) / 3
            ax.add_patch(Arc((cx, yy), w, e, color="white", lw=1.2, theta1=180, theta2=360))
    if text:
        ax.text(cx, cy - e * 0.25, text, ha="center", va="center", fontsize=fs, fontweight="bold", color=INK,
                linespacing=1.15)


def arrow(ax, xy0, xy1, color, lw=1.6, ls="-", style="-|>", conn="arc3"):
    ax.add_patch(FancyArrowPatch(xy0, xy1, arrowstyle=style, mutation_scale=9, color=color, lw=lw,
                                 linestyle=ls, connectionstyle=conn, shrinkA=0, shrinkB=0))


def elbow(ax, pts, color, lw=1.6, ls="-"):
    """折れ線の矢印(最後の区間に矢じり)。"""
    xs, ys = zip(*pts)
    ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, solid_capstyle="butt")
    arrow(ax, pts[-2], pts[-1], color, lw=lw, ls=ls)


def panel(ax, x, y, w, h, title, color, edge):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec=edge,
                                lw=2.0))
    ax.text(x + w / 2, y + h - 3.2, title, ha="center", va="center", fontsize=13, fontweight="bold", color=color)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(16, 6.2))
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 62)
    ax.axis("off")

    # ---------------- (A) Data construction ----------------
    panel(ax, 1, 1, 44, 60, "(A) Data Construction", BLUE, BLUE_EDGE)
    # PubMed
    cylinder(ax, 8, 39, 8, 11, PUBMED, PUBMED, dark=True)
    ax.text(8, 31.2, "PubMed", ha="center", va="center", fontsize=10, fontweight="bold", color=PUBMED)
    ax.text(21.5, 42.2, "≥2 cells / sentence\nmanual annotation", ha="center", va="center", fontsize=6.5,
            color="#555555", linespacing=1.1)
    arrow(ax, (12.5, 39), (28.5, 39), PUBMED)
    cylinder(ax, 35.5, 39, 13, 12, PUBMED_FILL, PUBMED, "PubMed\ncorpus\n(800)", fs=8.5)
    ax.text(35.5, 30.0, "Train 450 / Dev 50 / Test 300\n(PMID-grouped, 3 splits)", ha="center", va="center",
            fontsize=6.5, color=INK, linespacing=1.15)
    # SemMedDB
    cylinder(ax, 8, 15, 8, 11, SEMMED, SEMMED, dark=True)
    ax.text(8, 7.2, "SemMedDB", ha="center", va="center", fontsize=10, fontweight="bold", color=SEMMED)
    ax.text(21.5, 18.2, "cell-cell predicate\nmanual annotation", ha="center", va="center", fontsize=6.5,
            color="#555555", linespacing=1.1)
    arrow(ax, (12.5, 15), (28.5, 15), SEMMED)
    cylinder(ax, 35.5, 15, 13, 12, SEMMED_FILL, SEMMED, "SemMed\ncorpus\n(1,500)", fs=8.5)
    ax.text(35.5, 6.0, "Train 1,200 / Test 300", ha="center", va="center", fontsize=6.5, color=INK)

    # ---------------- (B) Models ----------------
    panel(ax, 47, 1, 72, 60, "(B) Model Configuration", GREEN, GREEN_EDGE)
    ax.plot([49, 117], [29.5, 29.5], color=GREEN_EDGE, lw=1.0)
    # Encoder
    ax.text(50, 53.5, "Encoder (BERT):  2 × 2 × 3 = 12 configurations × 2 training sets × 10 seeds",
            ha="left", va="center", fontsize=8.5, fontweight="bold", color=GREEN)
    cols = [(50, "Entity\nrepresentation", ["Replacement", "Boundary"]),
            (67, "Pre-training", ["CPT", "Base"]),
            (84, "Classifier", ["CLS-only", "Hybrid", "Entity-aware"]),
            (101, "Training data", ["PubMed 450", "+ SemMed 1,200"])]
    bw, bh = 15, 4.2
    centers = {}
    for x, head, items in cols:
        ax.text(x + bw / 2, 48.6, head, ha="center", va="center", fontsize=8, fontweight="bold", color=INK,
                linespacing=1.1)
        ys = [41.5, 34.0] if len(items) == 2 else [42.0, 36.8, 31.6]
        for y, item in zip(ys, items):
            fc = PUBMED_FILL if item == "PubMed 450" else SEMMED_FILL if item.startswith("+ SemMed") else BOX_FILL
            ec = PUBMED if item == "PubMed 450" else SEMMED if item.startswith("+ SemMed") else BOX_EDGE
            rbox(ax, x, y, bw, bh, item, fc=fc, ec=ec, fs=7.5)
            centers[item] = (x, y + bh / 2)
    for k in range(3):
        xs = cols[k][0] + bw + 0.4
        ax.text(xs + 0.8, 38.6, "×", ha="center", va="center", fontsize=11, color=GREEN, fontweight="bold")
    # Decoder
    ax.text(50, 26.0, "Decoder (LLM)", ha="left", va="center", fontsize=8.5, fontweight="bold", color=GREEN)
    ax.text(66, 21.3, "Prompting (QA4RE, 4-shot, binary)", ha="center", va="center", fontsize=8,
            fontweight="bold", color=INK)
    rbox(ax, 51, 12.6, 30, 5.6, "Open LLMs (11 models, 13 settings)\ngreedy / thinking", fs=7.5)
    rbox(ax, 51, 4.6, 30, 5.6, "OpenAI API (8 settings)", fs=7.5)
    ax.text(101, 21.3, "LoRA fine-tuning", ha="center", va="center", fontsize=8, fontweight="bold", color=INK)
    rbox(ax, 86, 12.6, 30, 5.6, "gemma-4-12B / 31B\n(same prompt)", fs=7.5)
    rbox(ax, 86, 4.6, 14.4, 5.6, "PubMed 450", fc=PUBMED_FILL, ec=PUBMED, fs=7.2)
    rbox(ax, 101.6, 4.6, 14.4, 5.6, "+ SemMed\n1,200", fc=SEMMED_FILL, ec=SEMMED, fs=7.2)

    # データの流れ: PubMedのコーパス -> CPT(破線)、学習データ
    # パネルの見出しや各列の見出しと重ならないよう、見出しの下(y=51)を通して、CPTの箱に左から入れる
    elbow(ax, [(8, 44.6), (8, 51.0), (65.6, 51.0), (65.6, centers["CPT"][1]), (67, centers["CPT"][1])],
          PUBMED, lw=1.3, ls=(0, (4, 2.5)))
    ax.text(26, 51.6, "CPT corpus (unlabeled PubMed abstracts)", ha="center", va="bottom", fontsize=6.5,
            color=PUBMED)

    # ---------------- (C) Evaluation ----------------
    panel(ax, 121, 1, 38, 60, "(C) Evaluation", ORANGE, ORANGE_EDGE)
    ax.add_patch(FancyBboxPatch((123, 12), 12, 39, boxstyle="round,pad=0,rounding_size=0.8", fc="#fbd9c0",
                                ec=ORANGE, lw=1.6))
    ax.text(129, 31.5, "Trained /\nprompted\nmodels", ha="center", va="center", fontsize=9, fontweight="bold",
            color=INK, linespacing=1.2)
    arrow(ax, (116.8, 38.6), (123, 38.6), ORANGE, lw=1.8)
    arrow(ax, (116.8, 15.4), (123, 15.4), ORANGE, lw=1.8)
    cylinder(ax, 148, 40, 15, 12, PUBMED_FILL, PUBMED, "PubMed Test\n300 (main)", fs=8.5)
    cylinder(ax, 148, 22, 15, 12, SEMMED_FILL, SEMMED, "SemMed Test\n300", fs=8.5)
    arrow(ax, (135, 40), (140.4, 40), PUBMED)
    arrow(ax, (135, 22), (140.4, 22), SEMMED)
    ax.text(140, 6.2, "Accuracy · MCC · F1 · TPR / TNR\nmean ± SD over runs\n3 PubMed splits", ha="center",
            va="center", fontsize=6.8, color=INK, linespacing=1.25)

    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    for ext in ("svg", "png"):
        path = os.path.join(OUT_DIR, f"overview.{ext}")
        fig.savefig(path, dpi=600)
        print(f"[Info] Saved {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
