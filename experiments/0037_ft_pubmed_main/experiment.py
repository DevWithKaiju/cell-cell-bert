"""
experiments/0037_ft_pubmed_main/experiment.py

PubMed 800件を主にしたencoderの本番(2026-11-01)。分割は0035(PMID・文の単位で分けたtest 300 / train 450 / dev 50)。
学習設定は0036の予備検討で決めた lr 1e-5、batch 16、PubMed dev 50件のdev lossでearly stopping(patience 3)、
最大30 epoch(PubMedのみでは平均16 epochで止まり、20では上限に近かったため)。学習のseedだけを振る。

学習データ(--train_data):
  - pubmed        : PubMed train 450件
  - pubmed_semmed : 上 + SemMed 1200件(0035のSemMed train 1080件 + val 120件。PubMedと文面が一致する行は0035で外してある)
    当初はtrainの1080件だけだったが、使っていなかったvalを足して1200件にした(2026-11-09、ユーザー判断)。
    1080件の結果はoutputs/0037_ft_pubmed_main/_pubmed_semmed_sm1080/に移した
devはどちらもPubMed dev 50件だけ(早期終了の基準を対象のPubMedでそろえるため)。

テスト: PubMed test 300件(主)と、SemMed test 300件(0026の分割、参考。0035のSemMed train/valとは重ならない)。
予測はテストファイルの行順(`pubmed_predictions_best.csv`の行 = `test_{suffix}.csv`の行)。
出力: outputs/0037_ft_pubmed_main/{train_data}/{model_type}/{seed}/(中身は0027/0033と同じ)
"""

import os
import sys

import pandas as pd

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT", os.path.join(os.path.dirname(__file__), "../..")
)
sys.path.append(PROJECT_ROOT)

from src.cc_bert.experiment_runner import get_parser
from src.cc_bert.trainer import run_training

EXP_NAME = "0037_ft_pubmed_main"
DATA_ROOT = os.environ.get("DATASET_DIR", os.path.join(PROJECT_ROOT, "data"))
SPLIT_DIR = os.path.join(DATA_ROOT, "pubmed_group_split", "split22_test300")
SEMMED_TEST_DIR = os.path.join(DATA_ROOT, "fixed_split", "split22_train1200_test300", "semmed")
TRAIN_DATA = ["pubmed", "pubmed_semmed"]
EXPECTED_SIZES = {"pubmed_train": 450, "pubmed_dev": 50, "pubmed_test": 300, "semmed_test": 300, "semmed_train": 1200}
# 0027/0033と同じ
CPT_MODEL_PATHS = {
    "R": "mizuno-group/ccbert-R-pretrained",
    "B": "mizuno-group/ccbert-B-pretrained",
}


def read_checked(path):
    df = pd.read_csv(path, dtype={"id": str})
    if df["id"].duplicated().any():
        raise ValueError(f"Duplicated ids in {path}")
    return df


def check_size(name, df):
    if len(df) != EXPECTED_SIZES[name]:
        raise ValueError(f"Unexpected number of rows in {name}: {len(df)} (expected {EXPECTED_SIZES[name]})")


def load_data(train_data, suffix):
    pool = read_checked(os.path.join(SPLIT_DIR, "pubmed", f"pool_{suffix}.csv"))
    pm_train, pm_dev = pool[pool["split"] == "train"], pool[pool["split"] == "dev"]
    pm_test = read_checked(os.path.join(SPLIT_DIR, "pubmed", f"test_{suffix}.csv"))
    sm_test = read_checked(os.path.join(SEMMED_TEST_DIR, f"test_{suffix}.csv"))
    for name, df in (("pubmed_train", pm_train), ("pubmed_dev", pm_dev), ("pubmed_test", pm_test),
                     ("semmed_test", sm_test)):
        check_size(name, df)

    if train_data == "pubmed":
        df_train = pm_train
    elif train_data == "pubmed_semmed":
        sm_train = pd.concat([read_checked(os.path.join(SPLIT_DIR, "semmed", f"{split}_{suffix}.csv"))
                              for split in ("train", "val")], ignore_index=True)
        if sm_train["id"].duplicated().any():
            raise ValueError("SemMed train and val share ids")
        check_size("semmed_train", sm_train)
        df_train = pd.concat([pm_train, sm_train], ignore_index=True)
    else:
        raise ValueError(f"Unknown --train_data: {train_data}")
    cols = ["id", "sentence", "label"]
    return (df_train[cols].reset_index(drop=True), pm_dev[cols].reset_index(drop=True),
            sm_test[cols].reset_index(drop=True), pm_test[cols].reset_index(drop=True))


def main():
    parser = get_parser()
    parser.add_argument("--train_data", type=str, required=True, choices=TRAIN_DATA)
    parser.set_defaults(
        output_root=os.path.join(PROJECT_ROOT, "outputs", EXP_NAME),
        lr=1e-5,
        batch_size=16,
        max_epochs=30,
        # 途中のepochの評価はしない(checkpointを毎epoch残さないため)。best_modelだけを評価する
        target_epochs=[],
    )
    args = parser.parse_args()
    if args.cpt_model_path is not None:
        raise ValueError("--cpt_model_path is decided by --model_type in this experiment; do not pass it")

    strategy, method, pretrain = args.model_type.split("-")
    if strategy not in ("R", "B") or method not in ("CLS", "ENT", "HYB") or pretrain not in ("base", "CPT"):
        raise ValueError(f"Invalid model_type: {args.model_type}")
    suffix = "replacement" if strategy == "R" else "boundary"
    model_path = args.base_model_path if pretrain == "base" else CPT_MODEL_PATHS[strategy]

    output_dir = os.path.join(args.output_root, args.train_data, args.model_type, str(args.seed))
    # 完成済みのrunは上書きしない
    if os.path.exists(os.path.join(output_dir, "pubmed_metrics_best.csv")):
        print(f"[Info] Skip (already completed): {output_dir}")
        return
    os.makedirs(output_dir, exist_ok=True)

    df_train, df_eval, df_test, df_pubmed = load_data(args.train_data, suffix)
    print(f"[Info] {args.train_data} / {args.model_type} / seed {args.seed} / model {model_path}")
    print(f"[Info] lr {args.lr:g} / bs {args.batch_size} / max_epochs {args.max_epochs}")
    print(f"[Info] Sizes: train={len(df_train)}, eval(PubMed dev)={len(df_eval)}, "
          f"semmed_test={len(df_test)}, pubmed_test={len(df_pubmed)}")
    print(f"[Info] Output: {output_dir}")

    run_training(
        df_train=df_train,
        df_eval=df_eval,
        df_test=df_test,
        df_pubmed=df_pubmed,
        model_type=f"{strategy}-{method}",
        model_name_or_path=model_path,
        output_dir=output_dir,
        num_labels=2,
        seed=args.seed,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        num_train_epochs=args.max_epochs,
        dropout_rate=args.dropout,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        target_epochs=args.target_epochs,
        save_best_model_weights=args.save_best_model_weights,
    )


if __name__ == "__main__":
    main()
