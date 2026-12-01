"""Zero-shot evaluation of an OpenAI model with the QA4RE prompt (chat completions API).

    export OPENAI_API_KEY=...
    uv run --extra api python scripts/07_llm_api.py --condition gpt-5 --eval_set pubmed --rep 0

Conditions in the paper: gpt-5, gpt-5-mini, gpt-6-luna, gpt-6.1-terra, gpt-6.1-sol and gpt-6-astra, all reasoning
models with their default effort (no temperature is sent), at most 16,384 completion tokens, 10 runs (--rep 0-9).
Each run sends one request per sentence (about 880 prompt tokens).

Evaluation sets: ``pubmed`` = all 800 PubMed sentences (the test set of each split is cut out in the analysis),
``semmed`` = SemMed test (300).

Outputs: outputs/llm_api/{condition}/{eval_set}/results_rep{r}.csv with id, sentence, label, output, pred,
finish_reason, prompt_tokens, completion_tokens, reasoning_tokens. A finished file is skipped.
"""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from ccbert.llm.data import EVAL_SETS, load_eval_set
from ccbert.llm.parse import parse_prediction
from ccbert.llm.prompt import api_messages

# name -> (model id, mode, reasoning_effort). Conditions not listed here are refused so that a temperature is never
# sent to a reasoning model by mistake. "greedy" (temperature 0, 10 tokens) is for non-reasoning models such as gpt-4o.
CONDITIONS = {
    "gpt-5": ("gpt-5", "reasoning", None),
    "gpt-5-mini": ("gpt-5-mini", "reasoning", None),
    "gpt-6-luna": ("gpt-6-luna", "reasoning", None),
    "gpt-6.1-terra": ("gpt-6.1-terra", "reasoning", None),
    "gpt-6.1-sol": ("gpt-6.1-sol", "reasoning", None),
    "gpt-6-astra": ("gpt-6-astra", "reasoning", None),
}
MAX_TOKENS = {"greedy": 10, "reasoning": 16384}


def make_request(model: str, mode: str, effort: str | None, sentence: str) -> dict:
    kwargs = {"model": model, "messages": api_messages(sentence), "max_completion_tokens": MAX_TOKENS[mode]}
    if mode == "greedy":
        kwargs["temperature"] = 0.0
    elif effort is not None:
        kwargs["reasoning_effort"] = effort
    return kwargs


def call(client, kwargs: dict) -> dict:
    resp = client.chat.completions.create(**kwargs)
    choice = resp.choices[0]
    details = getattr(resp.usage, "completion_tokens_details", None)
    return {"output": (choice.message.content or "").strip(),
            "finish_reason": choice.finish_reason,
            "prompt_tokens": resp.usage.prompt_tokens,
            "completion_tokens": resp.usage.completion_tokens,
            "reasoning_tokens": getattr(details, "reasoning_tokens", None) if details is not None else None}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--condition", required=True, choices=list(CONDITIONS))
    p.add_argument("--eval_set", required=True, choices=EVAL_SETS)
    p.add_argument("--rep", type=int, default=0, help="Repetition index (the paper used 0-9 for reasoning models)")
    p.add_argument("--workers", type=int, default=8, help="Concurrent requests")
    p.add_argument("--splits_dir", type=Path, default=Path("data/splits"))
    p.add_argument("--output_root", type=Path, default=Path("outputs/llm_api"))
    args = p.parse_args()

    out = args.output_root / args.condition / args.eval_set / f"results_rep{args.rep}.csv"
    if out.exists():
        print(f"Skip (already finished): {out}")
        return
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY is not set")

    from openai import OpenAI

    model, mode, effort = CONDITIONS[args.condition]
    df = load_eval_set(args.eval_set, args.splits_dir)
    client = OpenAI(max_retries=8, timeout=600)
    requests = [make_request(model, mode, effort, s) for s in df["sentence"]]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        rows = list(tqdm(ex.map(lambda kw: call(client, kw), requests), total=len(requests), desc=str(out)))
    res = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    res.insert(res.columns.get_loc("output") + 1, "pred", res["output"].map(parse_prediction))

    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out.with_suffix(".tmp"), index=False)
    out.with_suffix(".tmp").replace(out)
    print(f"accuracy {(res['pred'] == res['label']).mean():.3f} (unreadable {(res['pred'] == -1).sum()}/{len(res)}), "
          f"tokens per item: prompt {res['prompt_tokens'].mean():.0f}, completion {res['completion_tokens'].mean():.0f}"
          f" -> {out}")


if __name__ == "__main__":
    main()
