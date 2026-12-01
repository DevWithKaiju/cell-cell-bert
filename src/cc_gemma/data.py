"""
src/cc_gemma/data.py

実験 0021 のデータ読み込み。既存の前処理済み CSV
（data/<dataset>/<seed>/{train,test}_{boundary,replacement}.csv、
列は id, sentence, label）をそのまま使う。

- presentation="boundary"    -> *_boundary.csv   （sentence に <E0>name</E0>）
- presentation="replacement" -> *_replacement.csv（sentence に [CELL0]）

SFT 用データセットは TRL SFTTrainer 向けの prompt-completion 形式で返すが、
**プレーン文字列**（conversational ではない）を使う。prompt には chat template を
add_generation_prompt=True で適用済みの文字列を入れ、completion は "0"/"1" のみ。
completion-only のラベルマスク（prompt 部分を -100）と eos 付与は TRL が行う。
"""

from __future__ import annotations

import os

import pandas as pd
from datasets import Dataset

from .prompts import build_prompt

SUFFIX_BY_PRESENTATION = {"boundary": "boundary", "replacement": "replacement"}


def load_dataframe(data_root: str, dataset: str, seed: int, presentation: str, split: str) -> pd.DataFrame:
    """指定 split（"train" / "test"）の DataFrame を返す。"""
    suffix = SUFFIX_BY_PRESENTATION[presentation]
    path = os.path.join(data_root, dataset, str(seed), f"{split}_{suffix}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Expected data file not found: {path}")

    df = pd.read_csv(path)
    missing = {"sentence", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

    df = df.dropna(subset=["sentence", "label"]).reset_index(drop=True)
    # label は "0.0" のような文字列/float で入っていることがあるため厳密に int 化する
    df["label"] = df["label"].astype(float).astype(int)
    bad = set(df["label"].unique()) - {0, 1}
    if bad:
        raise ValueError(f"{path} contains non-binary labels: {sorted(bad)}")
    return df


def build_prompt_dataset(df: pd.DataFrame, prompt_style: str, presentation: str, tokenizer) -> Dataset:
    """DataFrame を prompt-completion 形式（プレーン文字列）の Dataset に変換する。

    各行は {"prompt": <chat template 適用済みの文字列>, "completion": "0" or "1"}。
    prompt は _generate_predictions が生成時に作る文字列と完全に同一なので、
    学習時と推論時で model ターンの接頭辞が一致する。eos は TRL が completion の
    末尾に付ける。

    conversational（messages のまま渡す）形式にしない理由:
    Gemma 4 の chat template は add_generation_prompt=True のときだけ model ターンに
    `<|channel>thought\\n<channel|>` を挿入するが、会話全体を描画するときは挿入
    しない。そのため TRL が内部で行う「prompt」と「prompt+completion」の突き合わせ
    が prefix にならず、completion_mask が壊れて全サンプルが fully-masked として
    捨てられる（train が空になり num_samples=0、job 9629）。プレーン文字列なら
    prompt は prompt+completion の厳密な接頭辞になるのでこの問題が起きない。
    """
    records = [
        {
            "prompt": tokenizer.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": build_prompt(prompt_style, presentation, row["sentence"]),
                    }
                ],
                tokenize=False,
                add_generation_prompt=True,
            ),
            "completion": str(int(row["label"])),
        }
        for _, row in df.iterrows()
    ]
    return Dataset.from_list(records)
