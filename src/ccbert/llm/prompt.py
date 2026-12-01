"""QA4RE-style prompt shared by every LLM setting (zero-shot, LoRA and API).

The prompt refers to the two cells as ``[CELL1]`` / ``[CELL2]``, while the replacement format of the dataset uses
``[CELL0]`` / ``[CELL1]``; :func:`to_prompt_cell_tokens` shifts the numbers right before a sentence is inserted.

Open LLMs get a single user turn ``"You are a biomedical expert.\\n\\n" + prompt`` (some chat templates, e.g. Gemma,
have no system role); the OpenAI API gets ``"You are a biomedical expert."`` as the system message and the prompt as
the user message.
"""

import textwrap

SYSTEM_PROMPT = "You are a biomedical expert."

PROMPT_TEMPLATE = textwrap.dedent("""\
    Determine which option can be inferred from the given sentence.

    ### Instructions
    Evaluate the biological relationship between [CELL1] and [CELL2] based on the sentence, and choose the option that can be inferred.

    Choose option `1` when a **direct biological relationship** exists, which strictly includes:
      1. *Interaction (A↔B or A–B)*: Non-directional, bidirectional, or mutual relationships such as physical binding, contact, mutual recognition, communication, or cross-regulation. This also covers cases where the mere presence of one cell type affects the other even when no clear direction is stated (e.g., *interact, associate, bind, recognize, cross-talk*).
      2. *Regulation / Control (A→B)*: Directional influence where one cell type regulates, induces, inhibits, promotes, mediates, or converts another. This includes any stated effect on the other cell's behavior, differentiation, or activity, and phrasings such as *effect on* or *mediated by* (e.g., *induce, promote, inhibit, mediate, regulate, convert, affect*).
      3. *Differentiation (A→A')*: One cell type develops, transforms, or differentiates into another (studies explicitly stated as *in vitro* are included).

    Choose option `0` when **no direct biological relationship** exists, which applies to:
      1. *Marker/Expression description*: Statements only describing that a cell expresses a certain marker or is a marker for another (e.g., "A expresses marker B").
      2. *Experimental/Methodological context*: Mentioning both cells merely within isolation, analysis, or experimental procedures without describing a biological interaction between them.
      3. *Indirect relationships*: Causal chains mediated via a third entity (e.g., A affects C, which then recruits B).
      4. *Unrelated statements*: Statements where the two cells have no connection described at all.

    Answer with only the option number (`1` or `0`), without any explanation.
    ---

    ### Examples

    Sentence: Thus, [CELL1] from adult human pancreas can differentiate to [CELL2].
    Options:
    1: [CELL1] and [CELL2] have a direct biological relationship (interaction, regulation/control, or differentiation).
    0: [CELL1] and [CELL2] have no direct biological relationship.
    Which option can be inferred from the given sentence?
    Option: 1
    Sentence: We analyzed the expression profile of [CELL1], which is a well-known marker for [CELL2].
    Options:
    1: [CELL1] and [CELL2] have a direct biological relationship (interaction, regulation/control, or differentiation).
    0: [CELL1] and [CELL2] have no direct biological relationship.
    Which option can be inferred from the given sentence?
    Option: 0
    Sentence: Both [CELL1] and [CELL2] were isolated from peripheral blood using density gradient centrifugation.
    Options:
    1: [CELL1] and [CELL2] have a direct biological relationship (interaction, regulation/control, or differentiation).
    0: [CELL1] and [CELL2] have no direct biological relationship.
    Which option can be inferred from the given sentence?
    Option: 0
    Sentence: [CELL1] targeting [CELL2] were monitored by specific markers.
    Options:
    1: [CELL1] and [CELL2] have a direct biological relationship (interaction, regulation/control, or differentiation).
    0: [CELL1] and [CELL2] have no direct biological relationship.
    Which option can be inferred from the given sentence?
    Option: 1
    ---

    ### Input

    Sentence: {sentence}
    Options:
    1: [CELL1] and [CELL2] have a direct biological relationship (interaction, regulation/control, or differentiation).
    0: [CELL1] and [CELL2] have no direct biological relationship.
    Which option can be inferred from the given sentence?
    Option: \
""").strip()


def to_prompt_cell_tokens(sentence: str) -> str:
    """``[CELL0]`` / ``[CELL1]`` -> ``[CELL1]`` / ``[CELL2]``."""
    if "[CELL0]" not in sentence or "[CELL1]" not in sentence or "[CELL2]" in sentence:
        raise ValueError(f"Expected a sentence with [CELL0] and [CELL1] and without [CELL2]: {sentence!r}")
    return sentence.replace("[CELL1]", "[CELL2]").replace("[CELL0]", "[CELL1]")


def build_prompt(sentence: str) -> str:
    """The QA4RE prompt for one replacement-format sentence."""
    return PROMPT_TEMPLATE.format(sentence=to_prompt_cell_tokens(sentence))


def chat_prompt(tokenizer, sentence: str, enable_thinking: bool, **template_kwargs) -> str:
    """Chat-template string for an open LLM (it already contains BOS; tokenize with ``add_special_tokens=False``).

    ``enable_thinking`` is always passed explicitly (Qwen3.8 thinks by default); templates that do not use it
    ignore it.
    """
    content = f"{SYSTEM_PROMPT}\n\n{build_prompt(sentence)}"
    return tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=enable_thinking,
                                         **template_kwargs)


def api_messages(sentence: str) -> list[dict]:
    """Messages for the OpenAI chat completions API."""
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": build_prompt(sentence)}]
