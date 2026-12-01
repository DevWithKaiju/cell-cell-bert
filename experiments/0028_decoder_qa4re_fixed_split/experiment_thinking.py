"""
experiments/0028_decoder_qa4re_fixed_split/experiment_thinking.py

固定した分割(ccbert_for_iibmpの0026)のテストに対して、QA4REプロンプトで思考ありの評価をする。
実装は0025_decoder_qa4re_thinkingをそのまま使う(サンプリングは各モデルのgeneration_configの推奨値)。
テストを固定しているので、生成のseed(--gen_seeds)を振ってばらつきを見る。
出力: outputs/0028_decoder_qa4re_fixed_split/{model}-thinking/{semmed,pubmed}/results_genseed{seed}.csv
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
    "decoder_qa4re_thinking_0025",
    os.path.join(PROJECT_ROOT, "experiments", "0025_decoder_qa4re_thinking", "experiment.py"))
decoder_qa4re_thinking_0025 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(decoder_qa4re_thinking_0025)


def main():
    parser = decoder_qa4re_thinking_0025.get_parser()
    parser.set_defaults(split_dir=SPLIT_DIR, output_exp_name=EXP_NAME, model_dir_suffix="-thinking")
    args = parser.parse_args()
    if (args.split_dir != SPLIT_DIR or args.output_exp_name != EXP_NAME
            or args.model_dir_suffix != "-thinking"):
        raise ValueError("--split_dir/--output_exp_name/--model_dir_suffix are fixed in this experiment")
    decoder_qa4re_thinking_0025.main(args)


if __name__ == "__main__":
    main()
