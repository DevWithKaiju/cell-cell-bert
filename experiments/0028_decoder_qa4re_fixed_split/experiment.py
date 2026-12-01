"""
experiments/0028_decoder_qa4re_fixed_split/experiment.py

固定した分割(ccbert_for_iibmpの0026)のテストに対して、QA4REプロンプトで思考なし(温度0)の評価をする。
プロンプト・推論の実装は0015_decoder_qa4reをそのまま使い、入力と出力先だけを変える。
SemMedはtest(300件)、PubMedは全件(800件)を1回ずつ処理する。
出力: outputs/0028_decoder_qa4re_fixed_split/{model}/{semmed,pubmed}/results.csv
"""

import importlib.util
import os

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
)
EXP_NAME = "0028_decoder_qa4re_fixed_split"
# dataはccbert_for_iibmp/dataへのsymlink
SPLIT_DIR = os.path.join(PROJECT_ROOT, "data", "fixed_split", "split22_train1200_test300")

_spec = importlib.util.spec_from_file_location(
    "decoder_qa4re_0015", os.path.join(PROJECT_ROOT, "experiments", "0015_decoder_qa4re", "experiment.py"))
decoder_qa4re_0015 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(decoder_qa4re_0015)


def main():
    parser = decoder_qa4re_0015.get_parser()
    parser.set_defaults(split_dir=SPLIT_DIR, output_exp_name=EXP_NAME)
    args = parser.parse_args()
    if args.split_dir != SPLIT_DIR or args.output_exp_name != EXP_NAME:
        raise ValueError("--split_dir/--output_exp_name are fixed in this experiment; do not pass them")
    decoder_qa4re_0015.main(args)


if __name__ == "__main__":
    main()
