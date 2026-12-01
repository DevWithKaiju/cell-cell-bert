"""
experiments/0041_lora_gemma31b_pubmed/experiment.py

PubMed 800件の分割(ccbert_for_iibmpの0035、encoderの0037と同じ)で、gemma-4-31BをLoRA SFTして評価する。

  - 学習データ(--train_data): pubmed = PubMed train 450件 / pubmed_semmed = その上にSemMed 1200件
    (0035のSemMed train 1080件 + val 120件。2026-11-09に1080件から変更、ユーザー判断。lr5e-05_len1024/の6 runは1080件)
  - dev: PubMed dev 50件(どちらの学習データでも同じ)。epochごとにdev lossを測り、最小のepochのadapterを使う
  - 評価: PubMed test 300件(主)、SemMed test 300件(参考)。greedyで生成し、答えは後段で0016のparse_predictionで読む
  - プロンプト: ゼロショット(0015/0028の思考なし)と同じ文字列。R形式の文を0015の関数で[CELL1]/[CELL2]に
    ずらし、userターンに"You are a biomedical expert.\n\n"+QA4REプロンプトを入れ、enable_thinking=Falseで
    chat templateを適用する。学習も推論も同じ文字列を使い、completionは"0"/"1"だけ(eosはTRLが付ける)
  - LoRA・SFTの設定は0030(0021)と同じ(r 16、alpha 32、全線形層、3 epoch、batch 4 x 累積4)。lrは5e-5
    (ccbert_for_iibmpの0042(12B)でlr 1e-4の+SemMed seed 22が発散したので、0042と合わせて5e-5にした。2026-11-05)

途中で止まっても(時間切れ・プリエンプション)、同じコマンドで再投入すればepochごとのcheckpointから続きを学習する。
完成済み(metrics.jsonがある)のrunは何もせずに終わる。

max_lengthは2048(2026-11-09に1024から変更、ユーザー判断)。1024では学習データの1件(1028 token)の先頭が
切れていた。学習・devの文が1件でもmax_lengthを超えたら止める。seedは10個(run_grace.sbatch)。

出力: outputs/0041_lora_gemma31b_pubmed/lr<lr>_len<max_length>/<train_data>/seed<seed>/(例: lr5e-05_len2048。
      max_length 1024の最初の6 runはlr5e-05_len1024/に移した)
        train/checkpoint-*/  adapter/(dev loss最小のepoch)  training_log.csv  metrics.json
        pubmed/results.csv  semmed/results.csv(列: id, sentence, output, label。行順は入力と同じ)
"""

import argparse
import importlib.util
import json
import os
import re
import sys

import pandas as pd
import torch

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
sys.path.append(PROJECT_ROOT)

from src.cc_gemma import sft  # noqa: E402

EXP_NAME = "0041_lora_gemma31b_pubmed"
DEFAULT_MODEL = "google/gemma-4-31B-it"
# dataはccbert_for_iibmp/dataへのsymlink
SPLIT_DIR = os.path.join(PROJECT_ROOT, "data", "pubmed_group_split", "split22_test300")
SEMMED_TEST_PATH = os.path.join(PROJECT_ROOT, "data", "fixed_split", "split22_train1200_test300", "semmed",
                                "test_replacement.csv")
TRAIN_DATA = ["pubmed", "pubmed_semmed"]
EXPECTED_SIZES = {"pubmed_train": 450, "pubmed_dev": 50, "semmed_train": 1200, "pubmed_test": 300, "semmed_test": 300}
MAX_NEW_TOKENS = 10   # 0015の思考なし(max_tokens=10)と同じ

_spec = importlib.util.spec_from_file_location(
    "decoder_qa4re_0015", os.path.join(PROJECT_ROOT, "experiments", "0015_decoder_qa4re", "experiment.py"))
a0015 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(a0015)


def get_parser():
    p = argparse.ArgumentParser(description="LoRA SFT of a decoder on the PubMed 800 split (QA4RE prompt, R format).")
    p.add_argument("--train_data", type=str, required=True, choices=TRAIN_DATA)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--model", type=str, default=DEFAULT_MODEL)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--max_length", type=int, default=2048)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--eval_batch_size", type=int, default=16)
    p.add_argument("--debug", action="store_true",
                   help="train 32 / dev 8 / test 10件、1 epochだけ。outputs/<exp>_debugへ書く。")
    return p


# ============================================================================
#  データとプロンプト
# ============================================================================
def read_checked(path, name):
    df = pd.read_csv(path, dtype={"id": str})
    if df["id"].duplicated().any() or df[["sentence", "label"]].isna().any().any():
        raise ValueError(f"Duplicated ids or missing values in {path}")
    df["label"] = df["label"].astype(float).astype(int)
    if set(df["label"].unique()) != {0, 1}:
        raise ValueError(f"{path} must contain both labels 0 and 1")
    if name is not None and len(df) != EXPECTED_SIZES[name]:
        raise ValueError(f"Unexpected number of rows in {name}: {len(df)} (expected {EXPECTED_SIZES[name]})")
    return df


def load_data(train_data):
    """0037のload_data(R形式)と同じ組み立て。"""
    pool = read_checked(os.path.join(SPLIT_DIR, "pubmed", "pool_replacement.csv"), None)
    pm_train = pool[pool["split"] == "train"]
    pm_dev = pool[pool["split"] == "dev"]
    for name, df in (("pubmed_train", pm_train), ("pubmed_dev", pm_dev)):
        if len(df) != EXPECTED_SIZES[name]:
            raise ValueError(f"Unexpected number of rows in {name}: {len(df)}")
    if train_data == "pubmed":
        df_train = pm_train
    else:
        sm_train = pd.concat([read_checked(os.path.join(SPLIT_DIR, "semmed", f"{split}_replacement.csv"), None)
                              for split in ("train", "val")], ignore_index=True)
        if sm_train["id"].duplicated().any() or len(sm_train) != EXPECTED_SIZES["semmed_train"]:
            raise ValueError(f"Unexpected SemMed train+val: n={len(sm_train)}")
        df_train = pd.concat([pm_train, sm_train], ignore_index=True)
    tests = {"pubmed": read_checked(os.path.join(SPLIT_DIR, "pubmed", "test_replacement.csv"), "pubmed_test"),
             "semmed": read_checked(SEMMED_TEST_PATH, "semmed_test")}
    cols = ["id", "sentence", "label"]
    return df_train[cols].reset_index(drop=True), pm_dev[cols].reset_index(drop=True), tests


def prompt_text(tokenizer, sentence):
    """0015の思考なしvLLM経路と同じプロンプト文字列(chat template適用済み)。"""
    s = a0015.to_prompt_cell_tokens(a0015.convert_boundary_to_replacement(sentence))
    content = f"You are a biomedical expert.\n\n{a0015.PROMPT_TEMPLATE.format(sentence=s)}"
    return tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)


def end_of_turn_token(tokenizer):
    """chat templateでassistantの発話の直後に来るspecial token(gemma-4は"<turn|>")。

    TRLは既定でcompletionの後ろにtokenizer.eos_token("<eos>")を足すが、gemma-4の指示モデルは答えの後に
    "<turn|>"を出すので、"<eos>"を学習させると最初のlossがその1 tokenで大きくなり(0042のdebugで約12)、
    dev lossによるepochの選択もこの1 tokenに引っ張られる。chat templateと同じ終わり方で学習させる。
    """
    full = tokenizer.apply_chat_template([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "1"}],
                                         tokenize=False)
    suffix = full[full.rindex("1") + 1:]
    ids = tokenizer(suffix, add_special_tokens=False)["input_ids"]
    if not ids:
        raise ValueError(f"No token after the assistant turn in the chat template: {full!r}")
    token = tokenizer.convert_ids_to_tokens(ids[0])
    if token not in tokenizer.all_special_tokens:
        raise ValueError(f"The token after the assistant turn is not a special token: {token!r} ({full!r})")
    return token


def to_dataset(df, tokenizer):
    from datasets import Dataset
    return Dataset.from_list([{"prompt": prompt_text(tokenizer, s), "completion": str(int(y))}
                              for s, y in zip(df["sentence"], df["label"])])


@torch.no_grad()
def generate(model, tokenizer, texts, batch_size, max_length):
    model.eval()
    device = next(model.parameters()).device
    tokenizer.padding_side = "left"
    outputs = []
    for start in range(0, len(texts), batch_size):
        enc = tokenizer(texts[start:start + batch_size], return_tensors="pt", padding=True, truncation=True,
                        max_length=max_length, add_special_tokens=False).to(device)
        if enc["input_ids"].shape[1] >= max_length:
            raise ValueError(f"A test prompt reached max_length={max_length}; it would be truncated")
        gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id)
        outputs.extend(tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True))
    return [o.strip() for o in outputs]


# ============================================================================
#  学習と評価
# ============================================================================
def main():
    from peft import LoraConfig
    from transformers.trainer_utils import get_last_checkpoint
    from trl import SFTConfig, SFTTrainer

    args = get_parser().parse_args()
    exp_dir = f"{EXP_NAME}_debug" if args.debug else EXP_NAME
    # lrごとに出力を分ける(0042と同じ)
    run_dir = os.path.join(PROJECT_ROOT, "outputs", exp_dir, f"lr{args.lr:g}_len{args.max_length}", args.train_data,
                           f"seed{args.seed}")
    if os.path.exists(os.path.join(run_dir, "metrics.json")):
        print(f"[Info] Already completed, skip: {run_dir}")
        return
    train_dir = os.path.join(run_dir, "train")
    os.makedirs(train_dir, exist_ok=True)
    resume = get_last_checkpoint(train_dir)
    print(f"[Info] model={args.model} train_data={args.train_data} seed={args.seed} lr={args.lr} "
          f"epochs={args.epochs} output={run_dir} resume_from={resume}")

    # sft._load_model_and_tokenizerはargs.modelとargs.load_in_4bitだけを見る(bf16、eager attention)
    args.load_in_4bit = False
    model, tokenizer = sft._load_model_and_tokenizer(args)

    df_train, df_dev, tests = load_data(args.train_data)
    if args.debug:
        df_train, df_dev = df_train.head(32), df_dev.head(8)
        tests = {k: v.head(10) for k, v in tests.items()}
        args.epochs = 1.0
    print(f"[data] train={len(df_train)} dev={len(df_dev)} " + " ".join(f"{k}_test={len(v)}" for k, v in tests.items()))
    train_ds, dev_ds = to_dataset(df_train, tokenizer), to_dataset(df_dev, tokenizer)
    eos_token = end_of_turn_token(tokenizer)
    # 学習の長さ = prompt + 答え1 token + eos 1 token。max_lengthを超えるとkeep_endで先頭が黙って切れるので止める
    for name, ds in (("train", train_ds), ("dev", dev_ds)):
        n_max = max(len(tokenizer(p, add_special_tokens=False)["input_ids"]) for p in ds["prompt"]) + 2
        if n_max > args.max_length:
            raise ValueError(f"A {name} example has {n_max} tokens > max_length={args.max_length}")
        print(f"[Info] longest {name} example: {n_max} tokens (max_length={args.max_length})")
    print(f"[Info] completion = label + {eos_token!r} (tokenizer.eos_token={tokenizer.eos_token!r})")

    # gemma-4-31Bは画像用のvision_towerにもq_proj等があり(Gemma4ClippableLinearでPEFTが扱えない)、名前の一覧で
    # 指定するとそこにも付いて止まる(2026-11-05のjob 19362)。言語モデルの線形層だけに付ける(PEFTは文字列を完全一致の正規表現として扱う)
    target_regex = r".*language_model.*\.(" + "|".join(sft.LORA_TARGET_MODULES) + r")"
    targets = [n for n, _ in model.named_modules() if re.fullmatch(target_regex, n)]
    if not targets or any("vision" in n or "audio" in n for n in targets):
        raise ValueError(f"Unexpected LoRA targets: n={len(targets)} e.g. {targets[:3]}")
    print(f"[Info] LoRA targets: {len(targets)} modules (e.g. {targets[0]})")
    peft_config = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        bias="none", task_type="CAUSAL_LM", target_modules=target_regex)
    sft_config = SFTConfig(
        output_dir=train_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=args.warmup_ratio,   # 1未満のfloatは全体ステップに対する比率(0021・0030と同じ)
        weight_decay=0.0,
        lr_scheduler_type="cosine",
        bf16=True,
        logging_strategy="steps",
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",            # 再開用。adapterとoptimizerの状態だけなので小さい
        load_best_model_at_end=True,      # dev loss最小のepochを使う(encoderの0037と同じ基準)
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        prediction_loss_only=True,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=args.max_length,
        truncation_mode="keep_end",
        completion_only_loss=True,
        eos_token=eos_token,              # completionの後ろに足すtoken(end_of_turn_tokenを参照)
        packing=False,
        dataset_num_proc=1,
    )
    trainer = SFTTrainer(model=model, args=sft_config, train_dataset=train_ds, eval_dataset=dev_ds,
                         processing_class=tokenizer, peft_config=peft_config)
    trainer.model.print_trainable_parameters()
    trainer.train(resume_from_checkpoint=resume)
    log = pd.DataFrame(trainer.state.log_history)
    log.to_csv(os.path.join(run_dir, "training_log.csv"), index=False)
    trainer.save_model(os.path.join(run_dir, "adapter"))
    print(f"[Info] best checkpoint (min dev loss): {trainer.state.best_model_checkpoint} "
          f"eval_loss={trainer.state.best_metric}")

    model = trainer.model
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    metrics = {"model": args.model, "train_data": args.train_data, "seed": args.seed, "lr": args.lr,
               "epochs": args.epochs, "best_checkpoint": trainer.state.best_model_checkpoint,
               "best_dev_loss": trainer.state.best_metric, "tests": {}}
    for name, df in tests.items():
        outputs = generate(model, tokenizer, [prompt_text(tokenizer, s) for s in df["sentence"]],
                           args.eval_batch_size, args.max_length)
        res = pd.DataFrame({"id": df["id"].values, "sentence": df["sentence"].values,
                            "output": outputs, "label": df["label"].values})
        out_dir = os.path.join(run_dir, name)
        os.makedirs(out_dir, exist_ok=True)
        res.to_csv(os.path.join(out_dir, "results.csv"), index=False, encoding="utf-8-sig")
        # 実行中の目安。論文用の集計は後段で0016のparse_predictionを使ってやり直す
        pred = res["output"].apply(sft.parse_prediction)
        m = {"n": len(res), "anomalies": int((pred == -1).sum()),
             "accuracy": float((pred == res["label"]).mean()), "pred_positive_rate": float((pred == 1).mean())}
        metrics["tests"][name] = m
        print(f"[eval] {name}: acc={m['accuracy']:.4f} positive_rate={m['pred_positive_rate']:.3f} "
              f"anomalies={m['anomalies']}/{m['n']}  outputs(first 5)={outputs[:5]}")
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[done] {run_dir}")


if __name__ == "__main__":
    main()
