"""
src/cc_gemma/prompts.py

Gemma 用の cell-cell relation extraction プロンプトビルダー（実験 0021）。

2 種類のプロンプトスタイルを、zero/few-shot の decoder 実験から移植している:
  - "fewshot" : experiments/0014_decoder（指示文 + 6 個の worked example）
  - "qa4re"   : experiments/0015_decoder_qa4re（QA4RE 形式の選択肢選択）

各スタイルは、対象文のエンティティ提示フォーマット 2 種と組み合わせる:
  - "replacement" : エンティティを [CELL0] / [CELL1] で表す
  - "boundary"    : エンティティを <E0>name</E0> / <E1>name</E1> で囲む

worked example 自体は提示フォーマットに依らず常に [CELL0]/[CELL1] 表記を使う
（例は構造を示すためのもので、事実を主張しない）。これにより 2 つの提示
アームの差が「対象文の表現」だけになるようにしている。

`build_prompt` が返すのはユーザーターンの本文（文字列）。呼び出し側で
chat template を適用する。
"""

from __future__ import annotations

PROMPT_STYLES = ("fewshot", "qa4re")
PRESENTATIONS = ("replacement", "boundary")

# 対象文中でエンティティがどう示されるかの説明。提示フォーマットごとに差し替える。
_MARKING_NOTE = {
    "replacement": (
        "In the input sentence, the two target cell entities are written as the "
        "placeholders `[CELL0]` and `[CELL1]`."
    ),
    "boundary": (
        "In the input sentence, the two target cell entities are wrapped in tags: "
        "the first as `<E0>...</E0>` and the second as `<E1>...</E1>`."
    ),
}

# 関係ラベルの定義（0014 / 0015 の内容を踏襲）。
_LABEL_DEFINITION = """\
Decide whether the sentence states a **direct biological relationship** between the two target cell entities (call them A and B).

Answer `1` when the sentence describes any of the following:
  1. Interaction (A-B): non-directional, bidirectional, or mutual relationships such as
     physical binding, contact, mutual recognition, communication, or cross-regulation.
     This includes cases where the mere presence of one cell affects the other with no
     clear direction (e.g. interact, associate, bind, recognize, cross-talk).
  2. Regulation / control (A->B): directional influence where one cell regulates, induces,
     inhibits, promotes, mediates, or converts the other, including any stated effect on
     the other cell's behavior, differentiation, or activity (e.g. induce, promote,
     inhibit, mediate, regulate, convert, affect).
  3. Differentiation (A->A'): one cell type develops, transforms, or differentiates into
     the other (explicitly in vitro studies are included).

Answer `0` when there is **no direct biological relationship**, for example:
  - Marker / expression description only (e.g. "A expresses marker B", "A is a marker for B").
  - Methodological or experimental context only (both cells merely isolated, analyzed, or
     measured together, with no interaction described).
  - Indirect relationships mediated by a third entity.
  - The two cells have no described connection at all."""

# few-shot の worked example（[CELL0]/[CELL1] 表記、構造のみ）。
_FEWSHOT_EXAMPLES = [
    ("Thus, [CELL0] from adult human pancreas can differentiate to [CELL1].", 1),
    ("We analyzed the expression profile of [CELL0], which is a well-known marker for [CELL1].", 0),
    ("[CELL0] could differentiate into [CELL1] in vitro and have been shown to reconstitute the impaired myocardium in vivo.", 1),
    ("Living tissue imaging provides evidence of interactions between differentiating [CELL0] and [CELL1].", 1),
    ("The patient cohort showed a significant decrease in the number of circulating [CELL0] after treatment, while [CELL1] remained unchanged.", 0),
    ("[CELL0] targeting [CELL1] were monitored by specific markers.", 1),
]


def _fewshot_prompt(sentence: str, presentation: str) -> str:
    lines = [
        "You are a biomedical expert.",
        "",
        _LABEL_DEFINITION,
        "",
        _MARKING_NOTE[presentation],
        "",
        "Output only the single digit `0` or `1`, with no explanation.",
        "",
        "### Examples",
    ]
    for ex_sentence, ex_label in _FEWSHOT_EXAMPLES:
        lines.append(f"Sentence: {ex_sentence}")
        lines.append(f"Output: {ex_label}")
    lines += [
        "",
        "### Input",
        f"Sentence: {sentence}",
        "",
        "### Output",
    ]
    return "\n".join(lines)


_QA4RE_OPTIONS = (
    "1: A and B have a direct biological relationship "
    "(interaction, regulation/control, or differentiation).\n"
    "0: A and B have no direct biological relationship."
)

_QA4RE_EXAMPLES = [
    ("Thus, [CELL0] from adult human pancreas can differentiate to [CELL1].", 1),
    ("We analyzed the expression profile of [CELL0], which is a well-known marker for [CELL1].", 0),
    ("Both [CELL0] and [CELL1] were isolated from peripheral blood using density gradient centrifugation.", 0),
    ("[CELL0] targeting [CELL1] were monitored by specific markers.", 1),
]


def _qa4re_prompt(sentence: str, presentation: str) -> str:
    lines = [
        "You are a biomedical expert.",
        "",
        "Determine which option can be inferred from the given sentence.",
        "",
        _LABEL_DEFINITION,
        "",
        _MARKING_NOTE[presentation],
        "",
        "Answer with only the option number (`1` or `0`), without any explanation.",
        "",
        "### Examples",
    ]
    for ex_sentence, ex_label in _QA4RE_EXAMPLES:
        lines.append(f"Sentence: {ex_sentence}")
        lines.append("Options:")
        lines.append(_QA4RE_OPTIONS)
        lines.append("Which option can be inferred from the given sentence?")
        lines.append(f"Option: {ex_label}")
    lines += [
        "",
        "### Input",
        f"Sentence: {sentence}",
        "Options:",
        _QA4RE_OPTIONS,
        "Which option can be inferred from the given sentence?",
        "Option:",
    ]
    return "\n".join(lines)


def build_prompt(prompt_style: str, presentation: str, sentence: str) -> str:
    """(prompt_style, presentation) に応じた user ターン本文を返す。"""
    if prompt_style not in PROMPT_STYLES:
        raise ValueError(f"Unknown prompt_style: {prompt_style!r}. Expected one of {PROMPT_STYLES}.")
    if presentation not in PRESENTATIONS:
        raise ValueError(f"Unknown presentation: {presentation!r}. Expected one of {PRESENTATIONS}.")

    if prompt_style == "fewshot":
        return _fewshot_prompt(sentence, presentation)
    return _qa4re_prompt(sentence, presentation)
