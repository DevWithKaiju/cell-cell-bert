"""
experiments/0044_ft_pubmed_resplit/experiment.py

0037(encoderの本番)を、PubMed 800件の別の分割で回し直す(2026-11-09)。0039の図(best_encoder_vs_decoder_accuracy、
LoRAを除く)の結果が、分割を変えても変わらないかを見るため。
  - 分割は0035を--split_seed 24 / 42で作ったもの(data/pubmed_group_split/split{24,42}_test300/)。作り方は今の
    split22と同じ(PMID・文単位のグループ分割、test 300 / train 450 / dev 50)。800件全体とSemMedは同じ。
  - それ以外は0037と同じ: 12構成 x 学習データ{pubmed, pubmed_semmed(+SemMed 1200件)} x 学習seed 10、
    lr 1e-5、batch 16、PubMed dev 50件のdev lossでearly stopping(patience 3)、最大30 epoch。
    データは学習seedによらず固定で、学習seedだけを振る。
  - split22の結果は0037の出力をそのまま使う(ここでは回さない)。

テスト: その分割のPubMed test 300件(主)と、SemMed test 300件(0037と同じ)。
出力: outputs/0044_ft_pubmed_resplit/split{split_seed}/{train_data}/{model_type}/{seed}/(中身は0037と同じ)

--match_split22_epochs(2026-11-12、ユーザー依頼): split24の+SemMedはdev 50件の偏りで早いepoch(平均4.9)が選ばれて
  いた(0045の節)ので、split22と同じくらいのepochまで学習させて比べる。
  - epoch数Nは、同じ学習データ・構成のsplit22(0037)の10 seedの最良epochの平均を四捨五入したもの(PubMedのみ 11〜16、
    +SemMed 6〜8)。early stoppingはせずNまで学習し、N epoch目のモデル(*_epN.csv)と、N epoch以内でdev loss最小の
    モデル(*_best.csv)の両方を評価する。
  - 出力は別のフォルダ: outputs/0044_ft_pubmed_resplit/split{split_seed}_split22epochs/{train_data}/{model_type}/{seed}/
    (既存のsplit24/は触らない)。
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

EXP_NAME = "0044_ft_pubmed_resplit"
DATA_ROOT = os.environ.get("DATASET_DIR", os.path.join(PROJECT_ROOT, "data"))
# split22は0037で回したので受け付けない
SPLIT_SEEDS = [24, 42]
SEMMED_TEST_DIR = os.path.join(DATA_ROOT, "fixed_split", "split22_train1200_test300", "semmed")
TRAIN_DATA = ["pubmed", "pubmed_semmed"]
EXPECTED_SIZES = {"pubmed_train": 450, "pubmed_dev": 50, "pubmed_test": 300, "semmed_test": 300, "semmed_train": 1200}
# 0027/0033と同じ
CPT_MODEL_PATHS = {
    "R": "mizuno-group/ccbert-R-pretrained",
    "B": "mizuno-group/ccbert-B-pretrained",
}


RUN_DIR_0037 = os.path.join(PROJECT_ROOT, "outputs", "0037_ft_pubmed_main")
SEEDS_0037 = [22, 24, 42, 57, 75, 11, 33, 66, 88, 99]


def split22_epochs(train_data, model_type):
    """split22(0037)の同じ学習データ・構成の10 seedで、dev loss最小のepochの平均を四捨五入した値。"""
    best = []
    for seed in SEEDS_0037:
        log = pd.read_csv(os.path.join(RUN_DIR_0037, train_data, model_type, str(seed), "training_log.csv"))
        ev = log.dropna(subset=["eval_loss"])
        if ev.empty or ev["epoch"].duplicated().any():
            raise ValueError(f"Unexpected eval rows in 0037 training_log: {train_data}/{model_type}/{seed}")
        best.append(float(ev.loc[ev["eval_loss"].idxmin(), "epoch"]))
    n = int(sum(best) / len(best) + 0.5)
    print(f"[Info] split22 best epochs ({train_data}/{model_type}): {best} -> N={n}")
    return n


def read_checked(path):
    df = pd.read_csv(path, dtype={"id": str})
    if df["id"].duplicated().any():
        raise ValueError(f"Duplicated ids in {path}")
    return df


def check_size(name, df):
    if len(df) != EXPECTED_SIZES[name]:
        raise ValueError(f"Unexpected number of rows in {name}: {len(df)} (expected {EXPECTED_SIZES[name]})")


def load_data(split_dir, train_data, suffix):
    pool = read_checked(os.path.join(split_dir, "pubmed", f"pool_{suffix}.csv"))
    pm_train, pm_dev = pool[pool["split"] == "train"], pool[pool["split"] == "dev"]
    pm_test = read_checked(os.path.join(split_dir, "pubmed", f"test_{suffix}.csv"))
    sm_test = read_checked(os.path.join(SEMMED_TEST_DIR, f"test_{suffix}.csv"))
    for name, df in (("pubmed_train", pm_train), ("pubmed_dev", pm_dev), ("pubmed_test", pm_test),
                     ("semmed_test", sm_test)):
        check_size(name, df)

    if train_data == "pubmed":
        df_train = pm_train
    elif train_data == "pubmed_semmed":
        sm_train = pd.concat([read_checked(os.path.join(split_dir, "semmed", f"{split}_{suffix}.csv"))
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
    parser.add_argument("--split_seed", type=int, required=True, choices=SPLIT_SEEDS)
    parser.add_argument("--train_data", type=str, required=True, choices=TRAIN_DATA)
    parser.add_argument("--match_split22_epochs", action="store_true",
                        help="early stoppingをせず、split22(0037)の同じ構成の平均の最良epochまで学習する(別フォルダに出力)")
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

    split_dir = os.path.join(DATA_ROOT, "pubmed_group_split", f"split{args.split_seed}_test300")
    split_name = f"split{args.split_seed}"
    early_stopping_patience = 3
    if args.match_split22_epochs:
        if args.target_epochs:
            raise ValueError("--target_epochs is set automatically with --match_split22_epochs")
        n_epochs = split22_epochs(args.train_data, args.model_type)
        args.max_epochs = n_epochs
        args.target_epochs = [n_epochs]
        early_stopping_patience = None
        split_name = f"split{args.split_seed}_split22epochs"
    output_dir = os.path.join(args.output_root, split_name, args.train_data, args.model_type, str(args.seed))
    # 完成済みのrunは上書きしない。--match_split22_epochsではN epoch目の評価まであれば完成
    # (2026-11-12の最初の投入はtrainerのstep数の計算違いでbestだけ出て止まったので、bestだけでは完成としない)
    done_file = f"pubmed_metrics_ep{args.max_epochs}.csv" if args.match_split22_epochs else "pubmed_metrics_best.csv"
    if os.path.exists(os.path.join(output_dir, done_file)):
        print(f"[Info] Skip (already completed): {output_dir}")
        return
    os.makedirs(output_dir, exist_ok=True)

    df_train, df_eval, df_test, df_pubmed = load_data(split_dir, args.train_data, suffix)
    print(f"[Info] split{args.split_seed} / {args.train_data} / {args.model_type} / seed {args.seed} / model {model_path}")
    print(f"[Info] lr {args.lr:g} / bs {args.batch_size} / max_epochs {args.max_epochs} / "
          f"early_stopping_patience {early_stopping_patience} / target_epochs {args.target_epochs}")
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
        early_stopping_patience=early_stopping_patience,
    )
    if args.match_split22_epochs:
        # N epoch目の評価が出ていなければ(checkpointが見つからない等)止める
        for name in ("pubmed", "semmed"):
            path = os.path.join(output_dir, f"{name}_metrics_ep{args.max_epochs}.csv")
            if not os.path.exists(path):
                raise FileNotFoundError(f"Epoch {args.max_epochs} evaluation is missing: {path}")


if __name__ == "__main__":
    main()
