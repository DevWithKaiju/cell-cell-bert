"""Entity markup: turn a sentence and its entity spans into model input text.

Two strategies are used throughout the paper:

- boundary (B): entities are wrapped with tags, e.g. ``<E0>T cells</E0> activate <E1>B cells</E1>``
- replacement (R): entities are replaced by placeholder tokens, e.g. ``[CELL0] activate [CELL1]``

``entity_0`` is always the entity that appears first in the sentence. An entity can be mentioned
several times; every mention is marked. In the labelled data (``pubmed_relations``,
``semmed_relations``) spans cover the whole mention including a plural suffix; in ``cpt_relations``
they exclude a trailing plural ``s``/``es`` (it stays outside the tag). The replacement text drops
such a suffix (``[CELL0]s`` -> ``[CELL0]``), exactly as in the original preprocessing.
"""

import re

Span = tuple[int, int]

TAG_RE = re.compile(r"</?E[01]>")


def validate_spans(sentence: str, spans0: list[Span], spans1: list[Span]) -> str | None:
    """Return a reason string if the spans cannot be applied to ``sentence``, else None."""
    if not spans0 or not spans1:
        return "missing_entity_span"
    spans = sorted(spans0 + spans1)
    for start, end in spans:
        if not (0 <= start < end <= len(sentence)):
            return "entity_span_out_of_sentence"
        text = sentence[start:end]
        if text != text.strip():
            return "entity_span_has_surrounding_whitespace"
    for (_, prev_end), (next_start, _) in zip(spans, spans[1:]):
        if next_start < prev_end:
            return "entity_spans_overlap"
    if min(spans0)[0] > min(spans1)[0]:
        return "entity_0_not_first"
    return None


def to_boundary(sentence: str, spans0: list[Span], spans1: list[Span]) -> str:
    """Wrap every mention of entity_0/entity_1 with <E0>...</E0> / <E1>...</E1>."""
    reason = validate_spans(sentence, spans0, spans1)
    if reason is not None:
        raise ValueError(f"Invalid entity spans ({reason}): spans0={spans0} spans1={spans1} sentence={sentence!r}")
    marks = [(s, e, 0) for s, e in spans0] + [(s, e, 1) for s, e in spans1]
    out = sentence
    for start, end, idx in sorted(marks, reverse=True):
        out = f"{out[:start]}<E{idx}>{out[start:end]}</E{idx}>{out[end:]}"
    return out


def to_replacement(boundary_text: str) -> str:
    """<E0>..</E0> -> [CELL0], <E1>..</E1> -> [CELL1], dropping a trailing plural suffix."""
    text = re.sub(r"<E0>.*?</E0>", "[CELL0]", boundary_text)
    text = re.sub(r"<E1>.*?</E1>", "[CELL1]", text)
    text = re.sub(r"\[CELL([01])\]s\b", r"[CELL\1]", text)
    text = re.sub(r"\[CELL([01])\]es\b", r"[CELL\1]", text)
    if "[CELL0]" not in text or "[CELL1]" not in text:
        raise ValueError(f"Replacement text lost an entity: {text!r}")
    return text


def strip_tags(boundary_text: str) -> str:
    """Remove the boundary tags, i.e. return the plain sentence."""
    return TAG_RE.sub("", boundary_text)


def parse_spans(starts: str, ends: str) -> list[Span]:
    """Parse the HF offset columns. Multiple mentions are joined with '|' (e.g. '3|40', '9|47')."""
    s_list = [int(x) for x in str(starts).split("|")]
    e_list = [int(x) for x in str(ends).split("|")]
    if len(s_list) != len(e_list):
        raise ValueError(f"start/end count mismatch: {starts!r} / {ends!r}")
    return list(zip(s_list, e_list))
