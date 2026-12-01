"""LoRA SFT of an LLM with the QA4RE prompt, then evaluation on the PubMed and SemMed test sets.

    uv run --extra lora python scripts/06_llm_lora.py --train_data pubmed_semmed --seed 22

Paper: google/gemma-4-31B-it, --train_data {pubmed, pubmed_semmed}, seeds 22 24 42 57 75 11 33 66 88 99 on split 22
(one GPU that holds the 31B model in bf16).
Training data and dev set are the same as for the encoders (scripts/04_finetune_encoder.py).

Outputs: outputs/llm_lora/{model}/split{S}/{train_data}/seed{seed}/
    adapter/ (best epoch), training_log.csv, metrics.json, {pubmed,semmed}/results.csv (id, sentence, label, output,
    pred). Re-running an interrupted run resumes from the last epoch checkpoint; a finished run is skipped.
"""

import argparse
from pathlib import Path

from ccbert.llm.data import load_lora_data
from ccbert.llm.lora import finetune_lora


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train_data", required=True, choices=["pubmed", "pubmed_semmed"])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--model", default="google/gemma-4-31B-it")
    p.add_argument("--split_seed", type=int, default=22)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--splits_dir", type=Path, default=Path("data/splits"))
    p.add_argument("--output_root", type=Path, default=Path("outputs/llm_lora"))
    args = p.parse_args()

    run_dir = (args.output_root / args.model.replace("/", "_") / f"split{args.split_seed}" / args.train_data
               / f"seed{args.seed}")
    if (run_dir / "metrics.json").exists():
        print(f"Skip (already finished): {run_dir}")
        return
    train, dev, tests = load_lora_data(args.train_data, args.split_seed, args.splits_dir)
    print(f"train {len(train)}, dev {len(dev)}, " + ", ".join(f"{k} test {len(v)}" for k, v in tests.items())
          + f" -> {run_dir}")
    finetune_lora(train, dev, tests, args.model, run_dir, seed=args.seed, lr=args.lr)


if __name__ == "__main__":
    main()
