"""
src/cc_gemma/sft.py

Gemma を LoRA SFT で cell-cell relation extraction（2 値分類）に適応させ、
生成でテストセットを評価する（実験 0021_sft_gemma）。

比較する 2 軸:
  - presentation : boundary（<E0>name</E0>） vs replacement（[CELL0]）
  - prompt_style : fewshot（0014 由来） vs qa4re（0015 由来）

1 回の run は (presentation, prompt_style, seed) の 1 組。学習後、semmed /
pubmed のテストセットに対して greedy 生成を行い、0014/0015 と同じ形式
（列: sentence, output, label）で results_<seed>.csv を書き出すので、
experiments/0016_decoder_result_analysis がそのまま集計に使える。

学習は TRL の SFTTrainer + peft（LoRA）。データは prompt-completion 形式
（プレーン文字列。chat template は data.py 側で適用済み）で渡し、
completion_only_loss=True で prompt 部分を labels=-100 にマスクして
回答（"0"/"1" + eos）のみ学習する。truncation_mode="keep_end" で
max_length 超過時も回答（末尾）を必ず残す。
（TRL 1.12.0 で API を確認。SFTConfig の引数はバージョン依存のため更新時は要再確認）

出力レイアウト（0016 が期待する outputs/<exp>/<model>/<dataset>/results_<seed>.csv に一致）:
    outputs/0021_sft_gemma/<tag>/
        adapter/                      LoRA アダプタ + tokenizer
        semmed/results_<seed>.csv
        pubmed/results_<seed>.csv
        metrics_<seed>.json           acc / f1 / mcc（両データセット）
    ここで <tag> = "<model_short>_<presentation>_<prompt_style>"
"""

from __future__ import annotations

import argparse
import json
import os
import re

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

from .data import build_prompt_dataset, load_dataframe
from .prompts import build_prompt

DEFAULT_MODEL = "google/gemma-4-12B-it"
EVAL_DATASETS = ("semmed", "pubmed")
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


# --------------------------------------------------------------------------------------
# argument parsing
# --------------------------------------------------------------------------------------
def get_parser() -> argparse.ArgumentParser:
    project_root = os.environ.get("PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
    exp_name = os.environ.get("EXP_NAME", "0021_sft_gemma")

    parser = argparse.ArgumentParser(description="Gemma LoRA SFT for cell-cell relation extraction (0021)")

    # 比較軸
    parser.add_argument("--presentation", type=str, required=True, choices=["boundary", "replacement"])
    parser.add_argument("--prompt_style", type=str, required=True, choices=["fewshot", "qa4re"])
    parser.add_argument("--seed", type=int, default=22)

    # モデル / データ
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="HF model id or local path.")
    parser.add_argument("--data_root", type=str,
                        default=os.environ.get("DATASET_DIR", os.path.join(project_root, "data")))
    parser.add_argument("--output_root", type=str,
                        default=os.path.join(project_root, "outputs", exp_name))
    parser.add_argument("--size", type=int, default=1350, help="Number of training samples to use (head).")
    parser.add_argument("--eval_frac", type=float, default=0.1, help="Fraction of train held out for eval loss.")

    # LoRA
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    # 最適化
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--no_grad_checkpointing", action="store_true",
                        help="Disable gradient checkpointing (faster but more VRAM).")

    # 実行制御
    parser.add_argument("--load_in_4bit", action="store_true", help="QLoRA (bitsandbytes 4bit).")
    parser.add_argument("--eval_batch_size", type=int, default=16, help="Batch size for generation eval.")
    parser.add_argument("--debug", action="store_true", help="Use only 32 train / 10 test rows.")
    return parser


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def model_short_name(model: str) -> str:
    return model.rstrip("/").split("/")[-1].lower()


def run_tag(args) -> str:
    return f"{model_short_name(args.model)}_{args.presentation}_{args.prompt_style}"


def parse_prediction(text: str) -> int:
    """
    生成テキストを 0/1 に変換する（0016 の parse_prediction と同じ方針）。
    パースできなければ -1 を返す（呼び出し側で不正解として扱う）。
    """
    text = str(text).lower().strip()
    if "output: 1" in text or "output: `1`" in text or "option: 1" in text:
        return 1
    if "output: 0" in text or "output: `0`" in text or "option: 0" in text:
        return 0
    numbers = re.findall(r"[01]", text)
    if numbers:
        return int(numbers[0])
    return -1


def _load_model_and_tokenizer(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {
        "dtype": torch.bfloat16,
        "attn_implementation": "eager",  # Gemma は attention soft-capping のため eager が無難
        "device_map": "auto",
    }
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    model.config.use_cache = False
    return model, tokenizer


@torch.no_grad()
def _generate_predictions(model, tokenizer, prompts, eval_batch_size, max_length):
    model.eval()
    device = next(model.parameters()).device
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    outputs = []
    try:
        for start in range(0, len(prompts), eval_batch_size):
            batch = prompts[start : start + eval_batch_size]
            chat_texts = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
                )
                for p in batch
            ]
            enc = tokenizer(
                chat_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                add_special_tokens=False,
            ).to(device)
            gen = model.generate(
                **enc,
                max_new_tokens=8,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
            new_tokens = gen[:, enc["input_ids"].shape[1] :]
            outputs.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
    finally:
        tokenizer.padding_side = prev_side
    return outputs


def _evaluate_split(model, tokenizer, args, dataset, tag_dir):
    df = load_dataframe(args.data_root, dataset, args.seed, args.presentation, "test")
    if args.debug:
        df = df.head(10)

    prompts = [build_prompt(args.prompt_style, args.presentation, s) for s in df["sentence"]]
    raw_outputs = _generate_predictions(model, tokenizer, prompts, args.eval_batch_size, args.max_length)

    results = pd.DataFrame(
        {"sentence": df["sentence"].values, "output": raw_outputs, "label": df["label"].astype(int).values}
    )
    out_dir = os.path.join(tag_dir, dataset)
    os.makedirs(out_dir, exist_ok=True)
    results.to_csv(os.path.join(out_dir, f"results_{args.seed}.csv"), index=False, encoding="utf-8-sig")

    y_true = results["label"].to_numpy(dtype=int)
    # copy=True: pandas の copy-on-write 下では to_numpy() が read-only view を返し、
    # 下の y_pred[mask] = ... で ValueError になるため書き込み可能な配列にする。
    y_pred = results["output"].apply(parse_prediction).to_numpy(dtype=int, copy=True)
    anomalies = int((y_pred == -1).sum())
    # パース不能は確実に不正解としてカウント
    mask = y_pred == -1
    y_pred[mask] = 1 - y_true[mask]

    return {
        "dataset": dataset,
        "n": len(results),
        "anomalies": anomalies,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, average="binary", zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if len(set(y_true)) > 1 else 0.0,
    }


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def run_sft_experiment(args) -> None:
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    tag = run_tag(args)
    tag_dir = os.path.join(args.output_root, tag)
    adapter_dir = os.path.join(tag_dir, "adapter")
    train_dir = os.path.join(tag_dir, "train")
    os.makedirs(tag_dir, exist_ok=True)

    print(f"\n{'=' * 64}")
    print(" Gemma LoRA SFT — cell-cell RE (0021)")
    print(f"   model        : {args.model}")
    print(f"   presentation : {args.presentation}")
    print(f"   prompt_style : {args.prompt_style}")
    print(f"   seed         : {args.seed}")
    print(f"   output       : {tag_dir}")
    print(f"{'=' * 64}\n")

    # 1. モデル（chat template を使うので、データ構築より先に tokenizer が要る）
    model, tokenizer = _load_model_and_tokenizer(args)
    use_gc = not args.no_grad_checkpointing

    # 2. データ（prompt-completion。prompt マスクは SFTTrainer が行う）
    df_train_full = load_dataframe(args.data_root, "semmed", args.seed, args.presentation, "train")
    df_train_full = df_train_full.head(32 if args.debug else args.size)
    df_train = df_train_full.sample(frac=1.0 - args.eval_frac, random_state=args.seed)
    df_eval = df_train_full.drop(df_train.index)
    print(f"[data] train={len(df_train)}  eval={len(df_eval)}")

    train_ds = build_prompt_dataset(df_train, args.prompt_style, args.presentation, tokenizer)
    eval_ds = build_prompt_dataset(df_eval, args.prompt_style, args.presentation, tokenizer)

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGET_MODULES,
    )

    # 3. SFT 設定
    #  - completion_only_loss=True : prompt 部分を labels=-100 にして "0"/"1"（+終端）のみ学習
    #  - truncation_mode="keep_end": max_length 超過時も末尾（回答）を必ず残す
    #  QLoRA（load_in_4bit）時の prepare_model_for_kbit_training と、
    #  gradient checkpointing 用の input grad 有効化は SFTTrainer が peft_config
    #  経由で面倒を見るため、ここでは呼ばない。
    sft_config = SFTConfig(
        output_dir=train_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        # transformers v5 で warmup_ratio は廃止。warmup_steps が 1 未満の float を
        # 受け取ると旧 warmup_ratio と同じ「全体ステップに対する比率」として働く。
        warmup_steps=args.warmup_ratio,
        weight_decay=args.weight_decay,
        lr_scheduler_type="cosine",
        bf16=True,
        logging_strategy="steps",
        logging_steps=10,
        eval_strategy="epoch",
        prediction_loss_only=True,
        save_strategy="no",
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        gradient_checkpointing=use_gc,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=args.max_length,
        truncation_mode="keep_end",
        completion_only_loss=True,
        packing=False,
        dataset_num_proc=1,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.model.print_trainable_parameters()

    # 4. 学習
    trainer.train()
    trainer.save_model(adapter_dir)  # LoRA アダプタ + tokenizer
    pd.DataFrame(trainer.state.log_history).to_csv(
        os.path.join(tag_dir, f"training_log_{args.seed}.csv"), index=False
    )

    # 5. 生成評価
    model = trainer.model
    if use_gc and hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.config.use_cache = True
    metrics = {"tag": tag, "model": args.model, "presentation": args.presentation,
               "prompt_style": args.prompt_style, "seed": args.seed, "splits": {}}
    for dataset in EVAL_DATASETS:
        split_metrics = _evaluate_split(model, tokenizer, args, dataset, tag_dir)
        metrics["splits"][dataset] = split_metrics
        print(f"[eval] {dataset}: acc={split_metrics['accuracy']:.4f} "
              f"f1={split_metrics['f1']:.4f} mcc={split_metrics['mcc']:.4f} "
              f"(anomalies={split_metrics['anomalies']}/{split_metrics['n']})")

    with open(os.path.join(tag_dir, f"metrics_{args.seed}.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n[done] metrics -> {os.path.join(tag_dir, f'metrics_{args.seed}.json')}")
