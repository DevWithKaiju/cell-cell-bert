"""
experiments/0049_dataset_stats/dataset_figure.py

データセット作成過程の図(2026-11-17、ユーザー依頼)。旧図(outputs/0049_dataset_stats/image.png、ID/OOD構成)の
体裁(縦3段・Database/Process/Corpusの凡例)を引き継ぎ、今の研究に合わせて描き直す。
  (a) PubMed RE dataset(主): PubMed -> 細胞2つ以上の文 -> 人手アノテーション -> 800文(400/400)
      -> Train 450 / Dev 50 / Test 300(PMIDでまとめた分割、3通り)
  (b) SemMed RE dataset(補助): SemMedDB -> 細胞どうしの述語 -> 人手アノテーション -> 1,500文(750/750)
      -> Train 1,200(学習データの追加) / Test 300(別コーパスでの評価)
  (c) CPT corpus(ラベルなし): PubMed -> 細胞の語で絞り込み -> 2,121,113
アノテーション手順(人数・κ)は入れない(ユーザー指示)。
出力: outputs/0049_dataset_stats/dataset_construction.svg / .png(600 dpi)。
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, Polygon, Rectangle

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
OUT_DIR = os.path.join(PROJECT_ROOT, "outputs", "0049_dataset_stats")

INK, SUB, EDGE = "#222222", "#555555", "#444444"
PUBMED_FILL, SEMMED_FILL = "#f6dbe7", "#e3def5"   # overview図と同じデータの色
PROC_FILL = "#f0f0f0"
CORPUS_FILL = "#ffffff"
TRAIN_FILL, DEV_FILL, TEST_FILL, CPT_FILL = "#d5e8d4", "#e6e6e6", "#fde3c4", "#d6e6f5"

plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["font.family"] = "DejaVu Sans"


def cylinder(ax, cx, cy, w, h, fc, text):
    e = h * 0.24
    ax.add_patch(Rectangle((cx - w / 2, cy - h / 2 + e / 2), w, h - e, fc=fc, ec="none", zorder=1))
    ax.add_patch(Ellipse((cx, cy - h / 2 + e / 2), w, e, fc=fc, ec=EDGE, lw=1.1, zorder=0))
    ax.plot([cx - w / 2] * 2, [cy - h / 2 + e / 2, cy + h / 2 - e / 2], color=EDGE, lw=1.1, zorder=2)
    ax.plot([cx + w / 2] * 2, [cy - h / 2 + e / 2, cy + h / 2 - e / 2], color=EDGE, lw=1.1, zorder=2)
    ax.add_patch(Ellipse((cx, cy + h / 2 - e / 2), w, e, fc=fc, ec=EDGE, lw=1.1, zorder=2))
    if text:
        ax.text(cx, cy - e * 0.2, text, ha="center", va="center", fontsize=9, fontweight="bold", color=INK, zorder=3)


def process(ax, x, y, w, h, title, sub=None):
    """右上・左下を切った処理の箱(旧図と同じ形)。"""
    c = 1.4
    pts = [(x, y + c), (x + c, y), (x + w, y), (x + w, y + h - c), (x + w - c, y + h), (x, y + h)]
    ax.add_patch(Polygon(pts, closed=True, fc=PROC_FILL, ec=EDGE, lw=1.1))
    if sub:
        ax.text(x + w / 2, y + h / 2 + 1.3, title, ha="center", va="center", fontsize=8.5, fontweight="bold",
                color=INK, linespacing=1.1)
        ax.text(x + w / 2, y + h / 2 - 2.2, sub, ha="center", va="center", fontsize=7.5, color=SUB)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=8.5, fontweight="bold",
                color=INK, linespacing=1.1)


def corpus(ax, x, y, w, h, title, sub, fc):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=EDGE, lw=1.1))
    ax.text(x + w / 2, y + h / 2 + 1.4, title, ha="center", va="center", fontsize=8.5, fontweight="bold", color=INK)
    ax.text(x + w / 2, y + h / 2 - 1.9, sub, ha="center", va="center", fontsize=7.5, color=SUB)


def arrow(ax, p0, p1):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=8, color=EDGE, lw=1.0,
                                 shrinkA=0, shrinkB=0))


def section(ax, y, title, role):
    t = ax.text(1, y, title, ha="left", va="center", fontsize=10.5, fontweight="bold", color=INK)
    # タイトルの実際の幅を測って、すぐ右に役割を置く
    fig = ax.figure
    bb = t.get_window_extent(renderer=fig.canvas.get_renderer()).transformed(ax.transData.inverted())
    ax.text(bb.x1 + 1.2, y, f"({role})", ha="left", va="center", fontsize=8.5, style="italic", color=SUB)


def splits(ax, x, y, items, w=15, h=6.4, gap=1.0):
    """分割の箱を縦に並べる。itemsは(タイトル, 説明, 色)。上から順に描き、各箱の左中央の座標を返す。"""
    anchors = []
    for i, (t, s, fc) in enumerate(items):
        yy = y - i * (h + gap)
        corpus(ax, x, yy, w, h, t, s, fc)
        anchors.append((x, yy + h / 2))
    return anchors


def fan(ax, src, anchors):
    """corpusの右端から分割の箱へ折れ線でつなぐ。"""
    xm = src[0] + 2.2
    ax.plot([src[0], xm], [src[1], src[1]], color=EDGE, lw=1.0)
    ys = [a[1] for a in anchors] + [src[1]]
    ax.plot([xm, xm], [min(ys), max(ys)], color=EDGE, lw=1.0)
    for a in anchors:
        arrow(ax, (xm, a[1]), a)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    fig = plt.figure(figsize=(8.0, 7.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 92.5)
    ax.axis("off")

    cyl_x, cyl_w, cyl_h = 8, 13, 9
    p1x, p2x, pw, ph = 19, 38, 15, 9
    cx, cw, ch = 59, 17, 9
    sx = 82

    # (a) PubMed
    section(ax, 89, "(a) PubMed RE dataset", "main")
    ya = 72
    cylinder(ax, cyl_x, ya, cyl_w, cyl_h, PUBMED_FILL, "PubMed")
    process(ax, p1x - 1, ya - ph / 2, pw, ph, "Sentence\nextraction", None)
    ax.text(p1x - 1 + pw / 2, ya - ph / 2 - 1.8, "≥2 cell mentions", ha="center", va="center", fontsize=7.2,
            color=SUB)
    process(ax, p2x, ya - ph / 2, pw, ph, "Manual\nannotation", None)
    corpus(ax, cx, ya - ch / 2, cw, ch, "PubMed RE Corpus", "800 (400 / 400)", PUBMED_FILL)
    arrow(ax, (cyl_x + cyl_w / 2, ya), (p1x - 1, ya))
    arrow(ax, (p1x - 1 + pw, ya), (p2x, ya))
    arrow(ax, (p2x + pw, ya), (cx, ya))
    anc = splits(ax, sx, 80.6, [("Train", "450", TRAIN_FILL), ("Dev", "50", DEV_FILL), ("Test", "300", TEST_FILL)])
    fan(ax, (cx + cw, ya), anc)
    ax.text(sx + 7.5, 63.4,"PMID-grouped, 3 splits", ha="center", va="center", fontsize=7.2, color=SUB)
    ax.plot([1, 99], [58.5, 58.5], color="#bbbbbb", lw=0.8)

    # (b) SemMed
    section(ax, 55, "(b) SemMed RE dataset", "auxiliary")
    yb = 42
    cylinder(ax, cyl_x, yb, cyl_w, cyl_h, SEMMED_FILL, "SemMedDB")
    process(ax, p1x - 1, yb - ph / 2, pw, ph, "Cell–cell\npredicates", None)
    process(ax, p2x, yb - ph / 2, pw, ph, "Manual\nannotation", None)
    corpus(ax, cx, yb - ch / 2, cw, ch, "SemMed RE Corpus", "1,500 (750 / 750)", SEMMED_FILL)
    arrow(ax, (cyl_x + cyl_w / 2, yb), (p1x - 1, yb))
    arrow(ax, (p1x - 1 + pw, yb), (p2x, yb))
    arrow(ax, (p2x + pw, yb), (cx, yb))
    anc = splits(ax, sx, 46.7, [("Train", "1,200", TRAIN_FILL), ("Test", "300", TEST_FILL)])
    fan(ax, (cx + cw, yb), anc)
    ax.plot([1, 99], [32.5, 32.5], color="#bbbbbb", lw=0.8)

    # (c) CPT
    section(ax, 29, "(c) CPT corpus", "unlabeled")
    yc = 18
    cylinder(ax, cyl_x, yc, cyl_w, cyl_h, PUBMED_FILL, "PubMed")
    process(ax, p2x - 9.5, yc - ph / 2, pw, ph, "Filter by\ncell terms", None)
    corpus(ax, cx, yc - ch / 2, cw, ch, "CPT Corpus", "2,121,113", CPT_FILL)
    arrow(ax, (cyl_x + cyl_w / 2, yc), (p2x - 9.5, yc))
    arrow(ax, (p2x - 9.5 + pw, yc), (cx, yc))
    ax.plot([1, 99], [9.5, 9.5], color="#bbbbbb", lw=0.8)

    # 凡例
    yl = 4.5
    cylinder(ax, 7, yl, 8, 5.2, "white", "")
    ax.text(12.5, yl, "Database", ha="left", va="center", fontsize=8.5, color=INK)
    process(ax, 34, yl - 2.6, 8, 5.2, "")
    ax.text(43.5, yl, "Process", ha="left", va="center", fontsize=8.5, color=INK)
    ax.add_patch(Rectangle((62, yl - 2.6), 8, 5.2, fc="white", ec=EDGE, lw=1.1))
    ax.text(71.5, yl, "Corpus / split", ha="left", va="center", fontsize=8.5, color=INK)

    for ext in ("svg", "png"):
        path = os.path.join(OUT_DIR, f"dataset_construction.{ext}")
        fig.savefig(path, dpi=600)
        print(f"保存: {path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
