"""Reading LLM outputs.

:func:`parse_prediction` turns a generated answer into 0/1, or -1 when no answer can be read (counted as wrong in
the paper). :func:`split_thinking` separates the reasoning of a thinking model from its final answer.
"""

import re

ENTITY_TOKEN_RE = re.compile(r"\[cell\d+\]?|</?e\d+>")
BARE_ANSWER_RE = re.compile(r"[*\"'`]*([01])[*\"'`]*\.?")
OPTION_LINE_RE = re.compile(r"([01])\s*:")
EXPLICIT_ANSWER_RE = re.compile(r"(?:output|option|answer|label)(?: is)?\s*:?\s*[*\"'`]*([01])(?!\d)")


def parse_prediction(text) -> int:
    """0/1 from a generated answer; -1 if it cannot be read.

    1. Lower-case and drop entity tokens ([CELLn], <En>) so that their digits are not read as the answer.
    2. A single digit (optionally quoted / bold / followed by a period) is the answer.
    3. An answer starting with ``1:`` / ``0:`` (an option line echoed back) gives that digit.
    4. Otherwise every explicit answer phrase (``output/option/answer/label (is) (:) X``) is collected; one distinct
       digit is the answer, 0 and 1 together give -1.
    5. Anything else (digits only inside the text, an echoed prompt, ...) gives -1.
    """
    text = ENTITY_TOKEN_RE.sub(" ", str(text).lower()).strip()
    m = BARE_ANSWER_RE.fullmatch(text)
    if m:
        return int(m.group(1))
    m = OPTION_LINE_RE.match(text)
    if m:
        return int(m.group(1))
    answers = set(EXPLICIT_ANSWER_RE.findall(text))
    if len(answers) == 1:
        return int(answers.pop())
    return -1


# End-of-thinking delimiters; only the text after ``end`` is the answer.
#   Qwen3.8: the template already emits "<think>\n"; the model writes "...</think>answer" ("</think>" is not special).
#   gemma-4: "<|channel>thought\n...<channel|>answer" (special tokens: decode with skip_special_tokens=False).
#   gpt-oss: harmony format "<|channel|>analysis<|message|>...<|channel|>final<|message|>answer<|return|>";
#            it cannot switch reasoning off, and the effort is set in the template.
THINKING_FORMATS = {
    "qwen": {"start": None, "end": "</think>", "template_kwargs": {}},
    "gemma": {"start": "<|channel>", "end": "<channel|>", "template_kwargs": {}},
    "gpt-oss": {"start": "<|channel|>analysis", "end": "<|channel|>final<|message|>",
                "template_kwargs": {"reasoning_effort": "medium"}},
}


def thinking_format(model_name: str) -> dict:
    name = model_name.lower()
    matched = [key for key in THINKING_FORMATS if key in name]
    if len(matched) != 1:
        raise ValueError(f"No thinking delimiter defined for {model_name} (known: {list(THINKING_FORMATS)})")
    return THINKING_FORMATS[matched[0]]


def split_thinking(text: str, fmt: dict, finish_reason: str, special_tokens: list[str]) -> tuple[str, str, str]:
    """(reasoning, answer, status) of one generation.

    status: ``ok`` (thinking closed), ``no_thinking`` (answered without thinking; only when ``fmt`` has a start
    token), ``truncated`` (hit the token limit inside the thinking; empty answer) or ``unclosed`` (stopped inside
    the thinking without hitting the limit; empty answer).
    """
    end = fmt["end"]
    if end in text:
        reasoning, answer = text.rsplit(end, 1)
        status = "ok"
    elif fmt["start"] is not None and fmt["start"] not in text:
        reasoning, answer, status = "", text, "no_thinking"
    else:
        reasoning, answer = text, ""
        status = "truncated" if finish_reason == "length" else "unclosed"
    for tok in special_tokens:   # longest first; removes end-of-turn tokens kept by skip_special_tokens=False
        answer = answer.replace(tok, "")
    return reasoning.strip(), answer.strip(), status
