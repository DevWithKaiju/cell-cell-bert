import os
import sys
import argparse
import textwrap
import pandas as pd
from dotenv import load_dotenv

PROJECT_ROOT = os.environ.get("PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
sys.path.append(PROJECT_ROOT)

from src.cc_bert.utils import convert_boundary_to_replacement

load_dotenv()

PROMPT_TEMPLATE = textwrap.dedent("""\
    Determine which option can be inferred from the given sentence.

    ### Instructions
    Evaluate the biological relationship between [CELL1] and [CELL2] based on the sentence, and choose the option that can be inferred.

    Choose option `1` when a **direct biological relationship** exists, which strictly includes:
      1. *Interaction (A↔B or A–B)*: Non-directional, bidirectional, or mutual relationships such as physical binding, contact, mutual recognition, communication, or cross-regulation. This also covers cases where the mere presence of one cell type affects the other even when no clear direction is stated (e.g., *interact, associate, bind, recognize, cross-talk*).
      2. *Regulation / Control (A→B)*: Directional influence where one cell type regulates, induces, inhibits, promotes, mediates, or converts another. This includes any stated effect on the other cell's behavior, differentiation, or activity, and phrasings such as *effect on* or *mediated by* (e.g., *induce, promote, inhibit, mediate, regulate, convert, affect*).
      3. *Differentiation (A→A')*: One cell type develops, transforms, or differentiates into another (studies explicitly stated as *in vitro* are included).

    Choose option `0` when **no direct biological relationship** exists, which applies to:
      1. *Marker/Expression description*: Statements only describing that a cell expresses a certain marker or is a marker for another (e.g., "A expresses marker B").
      2. *Experimental/Methodological context*: Mentioning both cells merely within isolation, analysis, or experimental procedures without describing a biological interaction between them.
      3. *Indirect relationships*: Causal chains mediated via a third entity (e.g., A affects C, which then recruits B).
      4. *Unrelated statements*: Statements where the two cells have no connection described at all.

    Answer with only the option number (`1` or `0`), without any explanation.
    ---

    ### Examples

    Sentence: Thus, [CELL1] from adult human pancreas can differentiate to [CELL2].
    Options:
    1: [CELL1] and [CELL2] have a direct biological relationship (interaction, regulation/control, or differentiation).
    0: [CELL1] and [CELL2] have no direct biological relationship.
    Which option can be inferred from the given sentence?
    Option: 1
    Sentence: We analyzed the expression profile of [CELL1], which is a well-known marker for [CELL2].
    Options:
    1: [CELL1] and [CELL2] have a direct biological relationship (interaction, regulation/control, or differentiation).
    0: [CELL1] and [CELL2] have no direct biological relationship.
    Which option can be inferred from the given sentence?
    Option: 0
    Sentence: Both [CELL1] and [CELL2] were isolated from peripheral blood using density gradient centrifugation.
    Options:
    1: [CELL1] and [CELL2] have a direct biological relationship (interaction, regulation/control, or differentiation).
    0: [CELL1] and [CELL2] have no direct biological relationship.
    Which option can be inferred from the given sentence?
    Option: 0
    Sentence: [CELL1] targeting [CELL2] were monitored by specific markers.
    Options:
    1: [CELL1] and [CELL2] have a direct biological relationship (interaction, regulation/control, or differentiation).
    0: [CELL1] and [CELL2] have no direct biological relationship.
    Which option can be inferred from the given sentence?
    Option: 1
    ---

    ### Input

    Sentence: {sentence}
    Options:
    1: [CELL1] and [CELL2] have a direct biological relationship (interaction, regulation/control, or differentiation).
    0: [CELL1] and [CELL2] have no direct biological relationship.
    Which option can be inferred from the given sentence?
    Option: \
""").strip()


def to_prompt_cell_tokens(sentence):
    """プロンプトの指示文・例は細胞を[CELL1]/[CELL2]と呼ぶが、convert_boundary_to_replacement
    の出力は[CELL0]/[CELL1]なので、プロンプトに入れる直前に番号を1つずらして揃える。
    (結果ファイルに保存する文は[CELL0]/[CELL1]のまま。0016/0017がテストと行ごとに照合するため)
    """
    if "[CELL0]" not in sentence or "[CELL1]" not in sentence or "[CELL2]" in sentence:
        raise ValueError(f"[CELL0]と[CELL1]を含み[CELL2]を含まない文を想定しています: {sentence!r}")
    return sentence.replace("[CELL1]", "[CELL2]").replace("[CELL0]", "[CELL1]")

# 出力先の実験名(このファイルのディレクトリ名。例: 0024_decoder_thinking)
EXP_NAME = os.path.basename(os.path.dirname(os.path.abspath(__file__)))

# 思考あり条件の生成設定。
# - 思考部分を含めて生成するため、思考なし(0014/0015)の max_tokens=10 から大きく取る。
# - サンプリング(temperature/top_p/top_k)は各モデルの generation_config の推奨値を使い、
#   seed を固定して再現性を確保する(思考モードで greedy にすると反復ループしやすいため)。
MAX_MODEL_LEN = 32768
MAX_NEW_TOKENS = 16384
SAMPLING_SEED = 0

# モデル系列ごとの「思考終了」区切り。この区切りより後ろだけを回答として扱う。
# - Qwen3.8: テンプレートが "<think>\n" まで出力済み。モデルは "...</think>回答" を生成する
#   ("</think>" は special token ではないので skip_special_tokens に関係なく残る)。
# - gemma-4: モデルは "<|channel>thought\n...<channel|>回答" を生成する
#   ("<|channel>"/"<channel|>" は special token なので skip_special_tokens=False が必須)。
# - gpt-oss: harmony形式。モデルは "<|channel|>analysis<|message|>...<|end|><|start|>assistant
#   <|channel|>final<|message|>回答<|return|>" を生成する(いずれも special token)。
#   推論を切れないモデルなので思考あり条件でのみ評価し、推論の強さはテンプレートに明示する。
# template_kwargs は apply_chat_template にそのまま渡す追加引数。
THINKING_FORMATS = {
    "qwen": {"start": None, "end": "</think>", "template_kwargs": {}},
    "gemma": {"start": "<|channel>", "end": "<channel|>", "template_kwargs": {}},
    "gpt-oss": {
        "start": "<|channel|>analysis",
        "end": "<|channel|>final<|message|>",
        "template_kwargs": {"reasoning_effort": "medium"},
    },
}


def get_parser():
    parser = argparse.ArgumentParser(description="Run LLM evaluation for relation extraction (thinking enabled).")
    parser.add_argument("--model", type=str, required=True, help="Local HF model name for vLLM (e.g., Qwen/Qwen3.8-27B)")
    parser.add_argument("--datasets", type=str, nargs="+", default=["semmed", "pubmed"], choices=["semmed", "pubmed"], help="Datasets to process")
    parser.add_argument("--seeds", type=int, nargs="+", default=[22, 24, 42, 57, 75], help="List of random seeds to process.")
    parser.add_argument("--debug", action="store_true", help="Process only the first 10 rows and write to outputs/<EXP_NAME>_debug.")
    parser.add_argument(
        "--split_dir", type=str, default=None,
        help="固定した分割(ccbert_for_iibmpの0026_fixed_split_preprocessの出力)を読む。指定すると--seedsは使わず、"
             "SemMedはtest、PubMedは全件(test_full)を、--gen_seedsの各seedで生成してresults_genseed{seed}.csvに書く。",
    )
    parser.add_argument("--gen_seeds", type=int, nargs="+", default=[SAMPLING_SEED],
                        help="生成(サンプリング)のseed。複数指定できるのは--split_dirを使うときだけ。")
    parser.add_argument("--output_exp_name", type=str, default=EXP_NAME, help="outputs/配下の出力先の実験名")
    parser.add_argument("--model_dir_suffix", type=str, default="", help="出力先のモデル名ディレクトリに付ける接尾辞(例: -thinking)")
    return parser


def iter_inputs(args, dataset):
    """(出力ファイル名, 入力パス, 生成seed)を返す。"""
    if args.split_dir is not None:
        name = "test_replacement.csv" if dataset == "semmed" else "test_full_replacement.csv"
        path = os.path.join(args.split_dir, dataset, name)
        return [(f"results_genseed{g}.csv", path, g) for g in args.gen_seeds]
    if args.gen_seeds != [SAMPLING_SEED]:
        raise ValueError(f"--gen_seeds can only be changed with --split_dir (default {SAMPLING_SEED})")
    return [(f"results_{seed}.csv", os.path.join(PROJECT_ROOT, "data", dataset, str(seed), "test_replacement.csv"),
             SAMPLING_SEED) for seed in args.seeds]


def get_thinking_format(model_name):
    name = model_name.lower()
    matched = [key for key in THINKING_FORMATS if key in name]
    if len(matched) != 1:
        raise ValueError(f"思考区切りが定義されていないモデルです: {model_name} (対応: {list(THINKING_FORMATS)})")
    return THINKING_FORMATS[matched[0]]


def split_thinking(text, fmt, finish_reason, special_tokens):
    """生成テキストを (reasoning, answer, status) に分ける。

    status:
      - "ok": 思考が閉じて回答が得られた
      - "no_thinking": 思考を経ずに直接回答した(gemmaで思考開始トークンが無い場合のみ)
      - "truncated": 上限トークンで打ち切られ、思考が閉じなかった(回答は空)
      - "unclosed": 打ち切りではないのに思考が閉じなかった(回答は空)
    """
    end = fmt["end"]
    if end in text:
        reasoning, answer = text.rsplit(end, 1)
        status = "ok"
    elif fmt["start"] is not None and fmt["start"] not in text:
        reasoning, answer = "", text
        status = "no_thinking"
    else:
        reasoning, answer = text, ""
        status = "truncated" if finish_reason == "length" else "unclosed"

    # skip_special_tokens=False で残った特殊トークン(ターン終了など)を回答から除く
    for tok in special_tokens:
        answer = answer.replace(tok, "")
    return reasoning.strip(), answer.strip(), status


def main(args=None):
    if args is None:
        args = get_parser().parse_args()
    if "/" not in args.model:
        raise ValueError(f"思考ありの評価はローカルvLLMモデルのみ対応です: {args.model}")
    fmt = get_thinking_format(args.model)

    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    print(f"[Info] Loading vLLM model {args.model} locally (thinking enabled)...")
    vllm_model = LLM(model=args.model, gpu_memory_utilization=0.90, max_model_len=MAX_MODEL_LEN)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    special_tokens = sorted(
        {tok.content for tok in tokenizer.added_tokens_decoder.values() if tok.special}
        | set(tokenizer.all_special_tokens),
        key=len,
        reverse=True,
    )

    # generation_config由来の推奨値(temperature/top_p/top_k等)に、上限・seed・特殊トークン保持を上書き
    def make_sampling_params(gen_seed):
        return SamplingParams.from_optional(**{
            **vllm_model.model_config.get_diff_sampling_param(),
            "max_tokens": MAX_NEW_TOKENS,
            "seed": gen_seed,
            "skip_special_tokens": False,
        })
    print(f"[Info] sampling params: {make_sampling_params(args.gen_seeds[0])}")

    exp_dir_name = f"{args.output_exp_name}_debug" if args.debug else args.output_exp_name
    for dataset in args.datasets:
        output_dir = os.path.join(PROJECT_ROOT, "outputs", exp_dir_name,
                                  args.model.replace("/", "_") + args.model_dir_suffix, dataset)
        os.makedirs(output_dir, exist_ok=True)

        for output_name, input_path, gen_seed in iter_inputs(args, dataset):
            if not os.path.exists(input_path):
                raise FileNotFoundError(f"入力が見つかりません: {input_path}")
            sampling_params = make_sampling_params(gen_seed)

            print(f"Processing {dataset} {input_path} (gen_seed={gen_seed})...")
            df = pd.read_csv(input_path)
            df["label"] = df["label"].apply(lambda x: int(float(x)))
            if args.debug:
                df = df.head(10)
                print("[Debug Mode] Processing only the first 10 rows.")

            processed_sentences = [convert_boundary_to_replacement(s) for s in df["sentence"]]
            prompts = []
            for sentence in processed_sentences:
                prompt = PROMPT_TEMPLATE.format(sentence=to_prompt_cell_tokens(sentence))
                messages = [{"role": "user", "content": f"You are a biomedical expert.\n\n{prompt}"}]
                prompts.append(
                    tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True, enable_thinking=True,
                        **fmt["template_kwargs"],
                    )
                )

            # チャットテンプレートの文字列は必要な特殊トークン(BOS等)を既に含むので、vLLMに
            # もう一度足させない(足すとLlama-3.1/BioMistral/gemma-3系でBOSが二重になる)。
            outputs = vllm_model.generate(
                prompts, sampling_params, tokenization_kwargs={"add_special_tokens": False}
            )

            results = []
            for sentence, label, out in zip(processed_sentences, df["label"], outputs):
                completion = out.outputs[0]
                reasoning, answer, status = split_thinking(completion.text, fmt, completion.finish_reason, special_tokens)
                results.append({
                    "sentence": sentence,
                    "output": answer,
                    "label": label,
                    "thinking_status": status,
                    "finish_reason": completion.finish_reason,
                    "n_output_tokens": len(completion.token_ids),
                    "reasoning": reasoning,
                })

            df_out = pd.DataFrame(results)
            output_path = os.path.join(output_dir, output_name)
            df_out.to_csv(output_path, index=False, encoding="utf-8-sig")
            status_counts = df_out["thinking_status"].value_counts().to_dict()
            print(f"Saved results to {output_path}")
            print(f"  thinking_status: {status_counts}")
            print(f"  output tokens: mean={df_out['n_output_tokens'].mean():.0f} max={df_out['n_output_tokens'].max()}")
            print(f"  answers (first 10): {df_out['output'].head(10).tolist()}")


if __name__ == "__main__":
    main()
