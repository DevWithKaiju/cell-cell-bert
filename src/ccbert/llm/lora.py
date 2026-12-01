"""LoRA SFT of an instruction-tuned LLM on the QA4RE prompt.

Training and inference use the same prompt string as the zero-shot setting without thinking
(:func:`ccbert.llm.prompt.chat_prompt` with ``enable_thinking=False``); the completion is ``"0"`` or ``"1"`` followed
by the chat template's end-of-turn token. Settings used in the paper (gemma-4-31B-it): LoRA r 16, alpha 32,
dropout 0.05 on every linear layer of the language model, 3 epochs, batch 4 x gradient accumulation 4, learning
rate 5e-5 with cosine decay and 3 % warm-up, bf16, maximum length 2,048 tokens, and the epoch with the lowest dev
loss. Answers are generated greedily (at most 10 new tokens).
"""

import json
import re
from pathlib import Path

import pandas as pd
import torch

from ccbert.llm.parse import parse_prediction
from ccbert.llm.prompt import chat_prompt

LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
MAX_NEW_TOKENS = 10


def end_of_turn_token(tokenizer) -> str:
    """Special token that follows an assistant turn in the chat template (``<turn|>`` for gemma-4).

    TRL appends ``tokenizer.eos_token`` by default, but the instruction model ends its answer with the end-of-turn
    token; training on ``<eos>`` would make that single token dominate the first losses and the epoch selection.
    """
    full = tokenizer.apply_chat_template([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "1"}],
                                         tokenize=False)
    ids = tokenizer(full[full.rindex("1") + 1:], add_special_tokens=False)["input_ids"]
    if not ids:
        raise ValueError(f"No token after the assistant turn in the chat template: {full!r}")
    token = tokenizer.convert_ids_to_tokens(ids[0])
    if token not in tokenizer.all_special_tokens:
        raise ValueError(f"The token after the assistant turn is not a special token: {token!r} ({full!r})")
    return token


def to_sft_dataset(df: pd.DataFrame, tokenizer):
    from datasets import Dataset
    return Dataset.from_list([{"prompt": chat_prompt(tokenizer, s, enable_thinking=False), "completion": str(int(y))}
                              for s, y in zip(df["sentence"], df["label"])])


@torch.no_grad()
def generate(model, tokenizer, prompts: list[str], batch_size: int, max_length: int) -> list[str]:
    model.eval()
    device = next(model.parameters()).device
    tokenizer.padding_side = "left"
    outputs = []
    for start in range(0, len(prompts), batch_size):
        enc = tokenizer(prompts[start:start + batch_size], return_tensors="pt", padding=True, truncation=True,
                        max_length=max_length, add_special_tokens=False).to(device)
        if enc["input_ids"].shape[1] >= max_length:
            raise ValueError(f"A test prompt reached max_length={max_length}; it would be truncated")
        gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        outputs.extend(tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True))
    return [o.strip() for o in outputs]


def finetune_lora(train: pd.DataFrame, dev: pd.DataFrame, tests: dict[str, pd.DataFrame], model_name: str,
                  run_dir: Path, seed: int, lr: float = 5e-5, epochs: float = 3.0, lora_r: int = 16,
                  lora_alpha: int = 32, lora_dropout: float = 0.05, batch_size: int = 4, grad_accum: int = 4,
                  warmup_ratio: float = 0.03, max_length: int = 2048, eval_batch_size: int = 16) -> dict:
    """Train, keep the adapter of the best epoch, and write ``{test}/results.csv`` and ``metrics.json``.

    Checkpoints are saved every epoch under ``run_dir/train``; calling again resumes from the last one.
    """
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.trainer_utils import get_last_checkpoint
    from trl import SFTConfig, SFTTrainer

    run_dir = Path(run_dir)
    train_dir = run_dir / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    resume = get_last_checkpoint(str(train_dir))

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Eager attention for Gemma's attention soft-capping
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, attn_implementation="eager",
                                                 device_map="auto")

    train_ds, dev_ds = to_sft_dataset(train, tokenizer), to_sft_dataset(dev, tokenizer)
    # Length = prompt + answer (1 token) + end of turn (1 token); keep_end would silently cut the prompt's head
    for name, ds in (("train", train_ds), ("dev", dev_ds)):
        n_max = max(len(tokenizer(q, add_special_tokens=False)["input_ids"]) for q in ds["prompt"]) + 2
        if n_max > max_length:
            raise ValueError(f"A {name} example has {n_max} tokens > max_length={max_length}")
    eos_token = end_of_turn_token(tokenizer)

    # Only the language model: gemma-4's vision tower also has q_proj etc., which PEFT cannot wrap
    target_regex = r".*language_model.*\.(" + "|".join(LORA_TARGET_MODULES) + r")"
    targets = [n for n, _ in model.named_modules() if re.fullmatch(target_regex, n)]
    if not targets or any("vision" in n or "audio" in n for n in targets):
        raise ValueError(f"Unexpected LoRA targets: n={len(targets)} e.g. {targets[:3]}")

    peft_config = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, bias="none",
                             task_type="CAUSAL_LM", target_modules=target_regex)
    sft_config = SFTConfig(
        output_dir=str(train_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        warmup_steps=warmup_ratio,   # a float below 1 is a ratio of the total steps
        weight_decay=0.0,
        lr_scheduler_type="cosine",
        bf16=True,
        logging_strategy="steps",
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        prediction_loss_only=True,
        report_to="none",
        seed=seed,
        data_seed=seed,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=max_length,
        truncation_mode="keep_end",
        completion_only_loss=True,
        eos_token=eos_token,
        packing=False,
        dataset_num_proc=1,
    )
    trainer = SFTTrainer(model=model, args=sft_config, train_dataset=train_ds, eval_dataset=dev_ds,
                         processing_class=tokenizer, peft_config=peft_config)
    trainer.train(resume_from_checkpoint=resume)
    pd.DataFrame(trainer.state.log_history).to_csv(run_dir / "training_log.csv", index=False)
    trainer.save_model(str(run_dir / "adapter"))

    model = trainer.model
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    metrics = {"model": model_name, "seed": seed, "lr": lr, "best_checkpoint": trainer.state.best_model_checkpoint,
               "best_dev_loss": trainer.state.best_metric, "tests": {}}
    for name, df in tests.items():
        prompts = [chat_prompt(tokenizer, s, enable_thinking=False) for s in df["sentence"]]
        res = df[["id", "sentence", "label"]].reset_index(drop=True)
        res["output"] = generate(model, tokenizer, prompts, eval_batch_size, max_length)
        res["pred"] = res["output"].map(parse_prediction)
        (run_dir / name).mkdir(exist_ok=True)
        res.to_csv(run_dir / name / "results.csv", index=False)
        acc = float((res["pred"] == res["label"]).mean())
        metrics["tests"][name] = {"n": len(res), "accuracy": acc, "unreadable": int((res["pred"] == -1).sum())}
        print(f"[{name}] accuracy {acc:.3f}")
    # Written last: its presence marks a finished run
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics
