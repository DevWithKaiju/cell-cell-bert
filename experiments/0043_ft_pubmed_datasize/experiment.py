"""
experiments/0043_ft_pubmed_datasize/experiment.py

学習データの件数を変えたencoderの実験(2026-11-09)。少ないPubMedでどこまで落ちるか、そこにSemMedを足すとどうなるかを見る。
構成はR-ENT-CPTだけ(0038で+SemMedのベスト)。学習設定は0037と同じ(lr 1e-5、batch 16、PubMed dev 50件のdev lossで
early stopping(patience 3)、最大30 epoch)。

条件(--condition pm<PubMedの件数>_sm<SemMedの件数>、例: pm50_sm200):
  - PubMed {50, 100, 200, 450} x SemMed {0, 200, 400, 800, 1200} の20条件
  - SemMedのみ450件(pm0_sm450)。PubMedのみ450件と件数をそろえた比較(ユーザー指定)
  それ以外の組み合わせは受け付けない。

抜き出し方:
  - PubMedは0035のtrain 450件から、SemMedは0035のSemMed train 1080件 + val 120件(0037では使っていない)の
    計1200件から抜く。どちらもPubMed 800件と文面が重なる行は0035で外してある。
  - ラベルごとに半数ずつ(正例・負例を同数)。各ラベルの行を乱数で並べ替えて先頭から取るので、同じseedなら
    小さい集合は大きい集合に含まれる(50 ⊂ 100 ⊂ 200 ⊂ 450)。
  - 並べ替えの乱数は学習seedによらず固定(PubMedは22、SemMedは1022)。全seedで同じ学習データを使い、seed間の
    ばらつきは学習のばらつきだけにする(2026-11-09 ユーザー判断)。PubMed 450件・SemMed 1200件は全件。
  - 抜いたidは出力先のtrain_ids.csvに残す。
devはPubMed dev 50件、テストはPubMed test 300件(主)とSemMed test 300件(0037と同じ)。

出力: outputs/0043_ft_pubmed_datasize/{condition}/R-ENT-CPT/{seed}/(中身は0037と同じ + train_ids.csv)
"""

import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT", os.path.join(os.path.dirname(__file__), "../..")
)
sys.path.append(PROJECT_ROOT)

from src.cc_bert.experiment_runner import get_parser
from src.cc_bert.trainer import run_training

EXP_NAME = "0043_ft_pubmed_datasize"
DATA_ROOT = os.environ.get("DATASET_DIR", os.path.join(PROJECT_ROOT, "data"))
SPLIT_DIR = os.path.join(DATA_ROOT, "pubmed_group_split", "split22_test300")
SEMMED_TEST_DIR = os.path.join(DATA_ROOT, "fixed_split", "split22_train1200_test300", "semmed")
EXPECTED_SIZES = {"pubmed_train": 450, "pubmed_dev": 50, "pubmed_test": 300, "semmed_test": 300,
                  "semmed_pool": 1200}
N_PUBMED = [50, 100, 200, 450]
N_SEMMED = [0, 200, 400, 800, 1200]
CONDITIONS = {f"pm{p}_sm{s}": (p, s) for p in N_PUBMED for s in N_SEMMED} | {"pm0_sm450": (0, 450)}
# 抜き出しの乱数(学習seedとは別に固定)
SAMPLE_SEED_PUBMED = 22
SAMPLE_SEED_SEMMED = 1022
MODEL_TYPE = "R-ENT-CPT"
SUFFIX = "replacement"
MODEL_PATH = "mizuno-group/ccbert-R-pretrained"   # 0037のCPT_MODEL_PATHS["R"]


def read_checked(path):
    df = pd.read_csv(path, dtype={"id": str})
    if df["id"].duplicated().any():
        raise ValueError(f"Duplicated ids in {path}")
    return df


def check_size(name, df):
    if len(df) != EXPECTED_SIZES[name]:
        raise ValueError(f"Unexpected number of rows in {name}: {len(df)} (expected {EXPECTED_SIZES[name]})")


def sample_balanced(df, n, seed):
    """ラベルごとにn/2件。各ラベルの行を乱数で並べ替えて先頭から取る(同じseedなら小さいnの結果は大きいnに含まれる)。"""
    if n == 0:
        return df.iloc[:0]
    if n % 2 != 0:
        raise ValueError(f"n must be even: {n}")
    rng = np.random.default_rng(seed)
    parts = []
    for label in (0, 1):
        rows = df[df["label"] == label]
        if len(rows) < n // 2:
            raise ValueError(f"Not enough rows with label {label}: {len(rows)} < {n // 2}")
        parts.append(rows.iloc[rng.permutation(len(rows))[: n // 2]])
    return pd.concat(parts, ignore_index=True)


def load_data(n_pubmed, n_semmed):
    pool = read_checked(os.path.join(SPLIT_DIR, "pubmed", f"pool_{SUFFIX}.csv"))
    pm_train, pm_dev = pool[pool["split"] == "train"], pool[pool["split"] == "dev"]
    pm_test = read_checked(os.path.join(SPLIT_DIR, "pubmed", f"test_{SUFFIX}.csv"))
    sm_test = read_checked(os.path.join(SEMMED_TEST_DIR, f"test_{SUFFIX}.csv"))
    sm_pool = pd.concat([read_checked(os.path.join(SPLIT_DIR, "semmed", f"{split}_{SUFFIX}.csv"))
                         for split in ("train", "val")], ignore_index=True)
    if sm_pool["id"].duplicated().any():
        raise ValueError("SemMed train and val share ids")
    for name, df in (("pubmed_train", pm_train), ("pubmed_dev", pm_dev), ("pubmed_test", pm_test),
                     ("semmed_test", sm_test), ("semmed_pool", sm_pool)):
        check_size(name, df)

    df_train = pd.concat([sample_balanced(pm_train, n_pubmed, SAMPLE_SEED_PUBMED).assign(source="pubmed"),
                          sample_balanced(sm_pool, n_semmed, SAMPLE_SEED_SEMMED).assign(source="semmed")],
                         ignore_index=True)
    if len(df_train) != n_pubmed + n_semmed or df_train["label"].sum() * 2 != len(df_train):
        raise ValueError(f"Unexpected training set: n={len(df_train)}, positives={df_train['label'].sum()}")
    cols = ["id", "sentence", "label"]
    return (df_train, pm_dev[cols].reset_index(drop=True),
            sm_test[cols].reset_index(drop=True), pm_test[cols].reset_index(drop=True))


def main():
    parser = get_parser()
    parser.add_argument("--condition", type=str, required=True, choices=sorted(CONDITIONS))
    parser.set_defaults(
        output_root=os.path.join(PROJECT_ROOT, "outputs", EXP_NAME),
        lr=1e-5,
        batch_size=16,
        max_epochs=30,
        # 途中のepochの評価はしない(0037と同じ)。best_modelだけを評価する
        target_epochs=[],
    )
    args = parser.parse_args()
    n_pubmed, n_semmed = CONDITIONS[args.condition]
    if args.model_type != MODEL_TYPE or args.cpt_model_path is not None:
        # --model_typeはget_parserで必須なので、R-ENT-CPTを明示して渡す
        raise ValueError(f"This experiment uses only --model_type {MODEL_TYPE} and no --cpt_model_path")

    output_dir = os.path.join(args.output_root, args.condition, MODEL_TYPE, str(args.seed))
    # 完成済みのrunは上書きしない
    if os.path.exists(os.path.join(output_dir, "pubmed_metrics_best.csv")):
        print(f"[Info] Skip (already completed): {output_dir}")
        return
    os.makedirs(output_dir, exist_ok=True)

    df_train, df_eval, df_test, df_pubmed = load_data(n_pubmed, n_semmed)
    df_train[["id", "label", "source"]].to_csv(os.path.join(output_dir, "train_ids.csv"), index=False)
    print(f"[Info] {args.condition} / {MODEL_TYPE} / seed {args.seed} / model {MODEL_PATH}")
    print(f"[Info] lr {args.lr:g} / bs {args.batch_size} / max_epochs {args.max_epochs}")
    print(f"[Info] Sizes: train={len(df_train)} (pubmed {n_pubmed} + semmed {n_semmed}), "
          f"eval(PubMed dev)={len(df_eval)}, semmed_test={len(df_test)}, pubmed_test={len(df_pubmed)}")
    print(f"[Info] Output: {output_dir}")

    run_training(
        df_train=df_train[["id", "sentence", "label"]],
        df_eval=df_eval,
        df_test=df_test,
        df_pubmed=df_pubmed,
        model_type="R-ENT",
        model_name_or_path=MODEL_PATH,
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
