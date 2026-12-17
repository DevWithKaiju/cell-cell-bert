"""Relation of every cell pair of a CCC dataset predicted by the 10 LoRA models (vLLM with LoRA adapters).

    uv run --extra llm python scripts/10_ccc_llm_predict.py --dataset ccl4

Uses the adapters of scripts/06_llm_lora.py (``--train_data pubmed_semmed``, seeds 22 24 42 57 75 11 33 66 88 99 on
split 22) and the same prompt and greedy decoding (at most 10 new tokens) as their evaluation
(:func:`ccbert.llm.prompt.chat_prompt` without thinking). Needs ``cell_pairs.csv`` of scripts/09_ccc_cell_pairs.py.
Runs in the main environment (not the ``ccc`` one); one GPU that holds the 31B model in bf16.

Outputs: outputs/ccc/{dataset}/llm/seed{seed}/results.csv (pmid, sent_id, ID_A, ID_B, sentence, output).
A seed whose results.csv exists is skipped.

@Author: Mei Yoshikawa
"""

import argparse
from pathlib import Path

import pandas as pd

from ccbert.ccc import LORA_SEEDS
from ccbert.ccc.literature import KEYS
from ccbert.ccc.scrna import DATASETS
from ccbert.llm.lora import MAX_NEW_TOKENS
from ccbert.llm.parse import parse_prediction
from ccbert.llm.prompt import chat_prompt

MAX_MODEL_LEN = 2048
# GPU memory share for vLLM: 0.6 fits the 31B weights (~59 GiB) and a KV cache for 2,048-token prompts on a GPU
# with ~120 GiB, leaving room for the OS on unified-memory nodes (GH200)
GPU_MEMORY_UTILIZATION = 0.6


def main():
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--model", default="google/gemma-4-31B-it")
    p.add_argument("--split_seed", type=int, default=22)
    p.add_argument("--lora_root", type=Path, default=Path("outputs/llm_lora"))
    p.add_argument("--output_root", type=Path, default=Path("outputs/ccc"))
    p.add_argument("--gpu_memory_utilization", type=float, default=GPU_MEMORY_UTILIZATION)
    args = p.parse_args()

    df = pd.read_csv(args.output_root / args.dataset / "literature" / "cell_pairs.csv")
    if df.empty or df.duplicated(KEYS).any():
        raise ValueError(f"Unexpected input: n={len(df)}")
    run_root = args.lora_root / args.model.replace("/", "_") / f"split{args.split_seed}" / "pubmed_semmed"
    for seed in LORA_SEEDS:
        run = run_root / f"seed{seed}"
        if not (run / "metrics.json").exists() or not (run / "adapter").is_dir():
            raise FileNotFoundError(f"Finished LoRA run not found (scripts/06_llm_lora.py): {run}")
    out_root = args.output_root / args.dataset / "llm"
    todo = [s for s in LORA_SEEDS if not (out_root / f"seed{s}" / "results.csv").exists()]
    print(f"{args.dataset}: {len(df)} cell pairs, seeds to predict: {todo}", flush=True)
    if not todo:
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    texts = [chat_prompt(tokenizer, s, enable_thinking=False) for s in df["replaced_sentence"]]
    n_tok = [len(tokenizer(t, add_special_tokens=False)["input_ids"]) for t in texts]
    print(f"Longest prompt: {max(n_tok)} tokens", flush=True)
    if max(n_tok) + MAX_NEW_TOKENS > MAX_MODEL_LEN:
        raise ValueError(f"A prompt does not fit in max_model_len={MAX_MODEL_LEN} (prompts are never truncated)")
    bos = tokenizer.bos_token
    if bos is not None and not all(t.startswith(bos) and not t.startswith(bos + bos) for t in texts):
        raise ValueError(f"The chat template output does not start with exactly one BOS ({bos!r})")

    llm = LLM(model=args.model, enable_lora=True, max_lora_rank=16, max_loras=1, max_model_len=MAX_MODEL_LEN,
              gpu_memory_utilization=args.gpu_memory_utilization)
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS)
    for i, seed in enumerate(todo):
        lora = LoRARequest(f"seed{seed}", i + 1, str(run_root / f"seed{seed}" / "adapter"))
        outs = llm.generate(texts, sp, lora_request=lora, tokenization_kwargs={"add_special_tokens": False})
        res = pd.DataFrame({"pmid": df["pmid"].values, "sent_id": df["sent_id"].values,
                            "ID_A": df["ID_A"].values, "ID_B": df["ID_B"].values,
                            "sentence": df["replaced_sentence"].values,
                            "output": [o.outputs[0].text.strip() for o in outs]})
        out = out_root / f"seed{seed}"
        out.mkdir(parents=True, exist_ok=True)
        res.to_csv(out / "results.csv", index=False, encoding="utf-8-sig")
        pred = res["output"].apply(parse_prediction)
        print(f"seed {seed}: positive_rate={(pred == 1).mean():.3f} anomalies={int((pred == -1).sum())}/{len(res)}",
              flush=True)


if __name__ == "__main__":
    main()
