"""Zero-shot evaluation of an open LLM with the QA4RE prompt (vLLM, one GPU unless --tensor_parallel_size).

    # No thinking: greedy, at most 10 new tokens, one run
    uv run --extra llm python scripts/05_llm_zeroshot.py --model google/gemma-4-31B-it

    # Thinking: sampling with the model's generation_config, at most 16,384 new tokens, one run per --gen_seeds
    uv run --extra llm python scripts/05_llm_zeroshot.py --model Qwen/Qwen3.8-27B --thinking

Models in the paper (no thinking): meta-llama/Llama-3.1-8B-Instruct, BioMistral/BioMistral-7B-DARE,
Qwen/Qwen3-4B-Instruct-2507, google/medgemma-4b-it, google/gemma-4-E4B-it, google/gemma-4-12B-it,
google/gemma-4-26B-A4B-it, google/gemma-4-31B-it, google/medgemma-27b-text-it, Qwen/Qwen3.8-27B.
Thinking: Qwen/Qwen3.8-27B, openai/gpt-oss-20b (reasoning effort medium), google/gemma-4-31B-it.

Evaluation sets: ``pubmed`` = all 800 PubMed sentences (the test set of each split is cut out in the analysis),
``semmed`` = SemMed test (300).

Outputs: outputs/llm_zeroshot/{model}[-thinking]/{pubmed,semmed}/results.csv (no thinking) or
results_genseed{g}.csv (thinking), with id, sentence, label, output, pred (+ thinking_status, finish_reason,
n_output_tokens, reasoning). ``pred`` is 0/1 or -1 (unreadable). A finished file is skipped.
"""

import argparse
from pathlib import Path

import pandas as pd

from ccbert.llm.data import EVAL_SETS, load_eval_set
from ccbert.llm.parse import parse_prediction, split_thinking, thinking_format
from ccbert.llm.prompt import chat_prompt

GEN_SEEDS = [22, 24, 42, 57, 75, 11, 33, 66, 88, 99]
MAX_MODEL_LEN = 32768
MAX_NEW_TOKENS = {False: 10, True: 16384}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Hugging Face model id")
    p.add_argument("--thinking", action="store_true")
    p.add_argument("--gen_seeds", type=int, nargs="+", default=GEN_SEEDS, help="Sampling seeds (--thinking only)")
    p.add_argument("--eval_sets", nargs="+", default=EVAL_SETS, choices=EVAL_SETS)
    p.add_argument("--tensor_parallel_size", type=int, default=1)
    p.add_argument("--splits_dir", type=Path, default=Path("data/splits"))
    p.add_argument("--output_root", type=Path, default=Path("outputs/llm_zeroshot"))
    args = p.parse_args()

    out_root = args.output_root / (args.model.replace("/", "_") + ("-thinking" if args.thinking else ""))
    if args.thinking:
        fmt = thinking_format(args.model)
        jobs = [(name, f"results_genseed{g}.csv", g) for name in args.eval_sets for g in args.gen_seeds]
    else:
        fmt = {"template_kwargs": {}}
        jobs = [(name, "results.csv", None) for name in args.eval_sets]
    jobs = [j for j in jobs if not (out_root / j[0] / j[1]).exists()]
    if not jobs:
        print(f"Skip (already finished): {out_root}")
        return

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    llm = LLM(model=args.model, gpu_memory_utilization=0.90, max_model_len=MAX_MODEL_LEN,
              tensor_parallel_size=args.tensor_parallel_size)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    special_tokens = sorted({t.content for t in tokenizer.added_tokens_decoder.values() if t.special}
                            | set(tokenizer.all_special_tokens), key=len, reverse=True)

    def sampling_params(gen_seed):
        if not args.thinking:
            return SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS[False])
        # The model's recommended temperature / top_p / top_k (greedy decoding tends to loop while thinking)
        return SamplingParams.from_optional(**{**llm.model_config.get_diff_sampling_param(),
                                               "max_tokens": MAX_NEW_TOKENS[True], "seed": gen_seed,
                                               "skip_special_tokens": False})

    for name, fname, gen_seed in jobs:
        df = load_eval_set(name, args.splits_dir)
        prompts = [chat_prompt(tokenizer, s, enable_thinking=args.thinking, **fmt["template_kwargs"])
                   for s in df["sentence"]]
        bos = tokenizer.bos_token
        if bos is not None and not all(q.startswith(bos) and not q.startswith(bos + bos) for q in prompts):
            raise ValueError(f"The chat template output does not start with exactly one BOS ({bos!r})")
        # The template already contains BOS; do not let vLLM add it again
        outputs = llm.generate(prompts, sampling_params(gen_seed), tokenization_kwargs={"add_special_tokens": False})

        res = df.copy()
        if args.thinking:
            parts = [split_thinking(o.outputs[0].text, fmt, o.outputs[0].finish_reason, special_tokens)
                     for o in outputs]
            res["output"] = [a for _, a, _ in parts]
            res["thinking_status"] = [s for _, _, s in parts]
            res["finish_reason"] = [o.outputs[0].finish_reason for o in outputs]
            res["n_output_tokens"] = [len(o.outputs[0].token_ids) for o in outputs]
            res["reasoning"] = [r for r, _, _ in parts]
        else:
            res["output"] = [o.outputs[0].text.strip() for o in outputs]
        res.insert(res.columns.get_loc("output") + 1, "pred", res["output"].map(parse_prediction))

        out = out_root / name / fname
        out.parent.mkdir(parents=True, exist_ok=True)
        res.to_csv(out.with_suffix(".tmp"), index=False)
        out.with_suffix(".tmp").replace(out)
        acc = (res["pred"] == res["label"]).mean()
        print(f"[{name} {fname}] accuracy {acc:.3f} (unreadable {(res['pred'] == -1).sum()}/{len(res)}) -> {out}")


if __name__ == "__main__":
    main()
