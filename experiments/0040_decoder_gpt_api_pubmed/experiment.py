"""
experiments/0040_decoder_gpt_api_pubmed/experiment.py

PubMed test 300件(0035の分割、0037-0039と同じ)に対して、OpenAIのAPI(GPT)をQA4REプロンプトで評価する。
0031(旧テスト、未実行)を作り直したもの。プロンプトとsystemメッセージは0015のAPI経路・0031と同じ。

- 条件(--condition)ごとに1回だけ生成する。条件 = モデル + モード + 推論の強さ(CONDITIONSで決める)。
  - greedy   : 推論しないモデル(gpt-4o)。temperature=0
  - reasoning: 推論するモデル。temperature等は送らない。reasoning_effortは条件で指定したときだけ送る
               (指定しなければモデルの既定値)。ここに無い条件は止める。
- --n_items Nを付けると、ラベルごとにN/2件ずつ抜いた試し(料金と出力の確認用)になる。
  抜き方は乱数seed固定なので、どのモデルも同じN件になる。出力はresults_n{N}.csv、全件はresults.csv。
- --test semmedで、SemMed test 300件(0037・0028と同じfixed_splitのSemMed test)を評価する(2026-11-05に追加)。
  既定はpubmed。
- --test pubmed_restで、PubMed 800件のうちsplit22のテスト以外の500件(0035のpool = train 450 + dev 50)を評価する
  (2026-11-09に追加、ユーザー判断)。0044の別の分割(split24/42)のテストは800件の中にあるので、pubmedとpubmed_restの
  予測をつなげて、各分割のテスト300件を切り出す。プロンプトに例を入れないので、学習用の行でも条件は同じ。
- 実行後、token数と、料金(PRICESの標準料金)と、300件に引き延ばした料金の見積もりを表示する。

- --rep r(2026-11-17に追加、ユーザー判断で10回にそろえる): 同じ条件の繰り返し。0は既存のresults.csv、1〜9は
  results_rep{r}.csv。
出力: outputs/0040_decoder_gpt_api_pubmed/<condition>/<test>/results[_n{N}|_rep{r}].csv(<test>はpubmed、semmed、pubmed_rest)
列: id, sentence, output, label, pred, finish_reason, prompt_tokens, completion_tokens, reasoning_tokens。
predは0016のparse_predictionで読んだ答え(読めなければ-1)。完成済みのファイルは読み飛ばす。
"""

import argparse
import importlib.util
import os
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT", os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
EXP_NAME = "0040_decoder_gpt_api_pubmed"
TEST_PATHS = {
    "pubmed": os.path.join(PROJECT_ROOT, "data", "pubmed_group_split", "split22_test300", "pubmed",
                           "test_replacement.csv"),
    "semmed": os.path.join(PROJECT_ROOT, "data", "fixed_split", "split22_train1200_test300", "semmed",
                           "test_replacement.csv"),
    "pubmed_rest": os.path.join(PROJECT_ROOT, "data", "pubmed_group_split", "split22_test300", "pubmed",
                                "pool_replacement.csv"),
}
TEST_SIZES = {"pubmed": 300, "semmed": 300, "pubmed_rest": 500}
TEST_SIZE = 300   # 料金の見積もり(300件に引き延ばした値)の表示に使う
SAMPLE_SEED = 22
SYSTEM_PROMPT = "You are a biomedical expert."   # 0015のAPI経路と同じ
MAX_TOKENS = {"greedy": 10, "reasoning": 16384}  # greedyは0015(max_tokens=10)と同じ
# 評価する条件: 名前 -> (モデルID, モード, reasoning_effort)。名前は出力のディレクトリ名になる。
# 推論モデルにtemperatureを送る取り違えを防ぐため、ここに無い条件は止める。
# gpt-6系はモデルのページにtemperatureの記載がないので、推論モデルとして扱う(2026-11-05確認)。
# gpt-6-astraは既定ではほとんど推論しなかった(20件の試しで推論token平均4)ので、mediumに固定した条件も置く
CONDITIONS = {
    "gpt-6-astra": ("gpt-6-astra", "reasoning", None),
    "gpt-6-astra-medium": ("gpt-6-astra", "reasoning", "medium"),
    # mediumでも推論token平均8で既定と変わらなかったので、指定が効くかをhighで確かめる(まず20件、2026-11-05)
    "gpt-6-astra-high": ("gpt-6-astra", "reasoning", "high"),
    "gpt-6.1-sol": ("gpt-6.1-sol", "reasoning", None),
    "gpt-6.1-terra": ("gpt-6.1-terra", "reasoning", None),
    "gpt-6-luna": ("gpt-6-luna", "reasoning", None),
    "gpt-5": ("gpt-5", "reasoning", None),
    "gpt-5-mini": ("gpt-5-mini", "reasoning", None),
    "gpt-4o": ("gpt-4o", "greedy", None),
}
# 標準料金(USD / 1M tokens、入力・出力)。2026-11-05にOpenAIの料金ページで確認。見積もりの表示にだけ使う
PRICES = {
    "gpt-6-astra": (10.00, 50.00),
    "gpt-6.1-sol": (2.00, 10.00),
    "gpt-6.1-terra": (1.00, 5.00),
    "gpt-6-luna": (0.10, 0.50),
    "gpt-5": (1.25, 10.00),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-4o": (2.50, 10.00),
}
if set(PRICES) != {m for m, _, _ in CONDITIONS.values()}:
    raise ValueError("PRICES must list exactly the models used in CONDITIONS")
if any(mode == "greedy" and effort is not None for _, mode, effort in CONDITIONS.values()):
    raise ValueError("reasoning_effort is only for reasoning conditions")


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(PROJECT_ROOT, "experiments", rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


a0015 = _load("decoder_qa4re_0015", "0015_decoder_qa4re/experiment.py")      # プロンプト
a0016 = _load("decoder_result_analysis_0016", "0016_decoder_result_analysis/experiment.py")  # 答えの読み取り


def get_parser():
    parser = argparse.ArgumentParser(description="OpenAI API (GPT) evaluation with the QA4RE prompt on PubMed test 300.")
    parser.add_argument("--condition", type=str, required=True, choices=list(CONDITIONS),
                        help="評価する条件(CONDITIONSの名前)。モデルID・モード・推論の強さが決まる。")
    parser.add_argument("--test", type=str, default="pubmed", choices=list(TEST_PATHS),
                        help="評価するテスト(pubmed・semmedは300件、pubmed_restは500件)。")
    parser.add_argument("--n_items", type=int, default=None,
                        help="試しに使う件数(偶数、ラベルごとに半分ずつ)。指定しなければ300件すべて。")
    parser.add_argument("--workers", type=int, default=8, help="同時に送るリクエスト数。")
    # 2026-11-17: 10回にそろえる(ユーザー判断)。rep 0は既存のresults.csv、1〜9はresults_rep{r}.csv
    parser.add_argument("--rep", type=int, default=0, choices=list(range(10)),
                        help="同じ条件の何回目か(0は既存のresults.csv)。--n_itemsとは併用しない。")
    return parser


def load_test(test, n_items):
    path = TEST_PATHS[test]
    df = pd.read_csv(path, dtype={"id": str})
    if len(df) != TEST_SIZES[test] or not df["id"].is_unique or set(df["label"].unique()) != {0, 1}:
        raise ValueError(f"Unexpected test file {path}: n={len(df)}")
    if n_items is None:
        return df
    if n_items <= 0 or n_items % 2 != 0:
        raise ValueError(f"--n_items must be a positive even number: {n_items}")
    picked = df.groupby("label").sample(n=n_items // 2, random_state=SAMPLE_SEED)
    return df.loc[sorted(picked.index)].reset_index(drop=True)   # 元の行順に戻す


def make_request(model, mode, effort, sentence):
    prompt = a0015.PROMPT_TEMPLATE.format(sentence=a0015.to_prompt_cell_tokens(sentence))
    kwargs = {"model": model,
              "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                           {"role": "user", "content": prompt}],
              "max_completion_tokens": MAX_TOKENS[mode]}
    if mode == "greedy":
        kwargs["temperature"] = 0.0
    elif effort is not None:
        kwargs["reasoning_effort"] = effort
    return kwargs


def call(client, kwargs):
    resp = client.chat.completions.create(**kwargs)
    choice = resp.choices[0]
    details = getattr(resp.usage, "completion_tokens_details", None)
    return {"output": (choice.message.content or "").strip(),
            "finish_reason": choice.finish_reason,
            "prompt_tokens": resp.usage.prompt_tokens,
            "completion_tokens": resp.usage.completion_tokens,
            "reasoning_tokens": getattr(details, "reasoning_tokens", None) if details is not None else None}


def report(model, out):
    """読み取り・正解率・token数・料金を表示する。completion_tokensは推論のtokenを含む。"""
    n = len(out)
    price_in, price_out = PRICES[model]
    cost = (out["prompt_tokens"].sum() * price_in + out["completion_tokens"].sum() * price_out) / 1e6
    print(f"  finish_reason: {out['finish_reason'].value_counts().to_dict()}")
    print(f"  unparsed (pred=-1): {(out['pred'] == -1).sum()} / {n}")
    print(f"  accuracy (unparsed = wrong): {(out['pred'] == out['label']).mean():.3f}  (n={n})")
    print(f"  tokens per item: prompt={out['prompt_tokens'].mean():.0f} "
          f"completion={out['completion_tokens'].mean():.0f} "
          f"(reasoning={out['reasoning_tokens'].fillna(0).mean():.0f}, max completion={out['completion_tokens'].max()})")
    print(f"  cost: ${cost:.4f} for {n} items -> about ${cost / n * TEST_SIZE:.2f} for {TEST_SIZE} items x 1 run "
          f"(standard price, Batch API about half)")


def main():
    from openai import OpenAI

    args = get_parser().parse_args()
    model, mode, effort = CONDITIONS[args.condition]
    print(f"[Info] condition={args.condition} model={model} mode={mode} reasoning_effort={effort} "
          f"test={args.test} n_items={args.n_items}")
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("OPENAI_API_KEY is not set (put it in PROJECT_ROOT/.env)")
    if os.getenv("OPENAI_API_BASE"):
        raise ValueError("OPENAI_API_BASE is set; this experiment must call the OpenAI API directly")

    df = load_test(args.test, args.n_items)
    out_dir = os.path.join(PROJECT_ROOT, "outputs", EXP_NAME, args.condition, args.test)
    os.makedirs(out_dir, exist_ok=True)
    if args.n_items is not None and args.rep != 0:
        raise ValueError("--rep is for full runs only; do not combine with --n_items")
    if args.n_items is not None:
        fname = f"results_n{args.n_items}.csv"
    else:
        fname = "results.csv" if args.rep == 0 else f"results_rep{args.rep}.csv"
    path = os.path.join(out_dir, fname)
    if os.path.exists(path):
        print(f"[Info] Skip (already exists): {path}")
        report(model, pd.read_csv(path, dtype={"id": str}, encoding="utf-8-sig"))
        return

    client = OpenAI(max_retries=8, timeout=600)
    requests = [make_request(model, mode, effort, s) for s in df["sentence"]]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        res = list(tqdm(ex.map(lambda kw: call(client, kw), requests),
                        total=len(requests), desc=f"{args.condition}/{fname}"))
    out = pd.concat([df[["id", "sentence", "label"]], pd.DataFrame(res)], axis=1)
    out["pred"] = out["output"].map(a0016.parse_prediction)
    out = out[["id", "sentence", "output", "label", "pred", "finish_reason",
               "prompt_tokens", "completion_tokens", "reasoning_tokens"]]
    # 一時ファイルに書いてから名前を変える(途中で止まっても完成済みに見えるファイルを残さない)
    out.to_csv(path + ".tmp", index=False, encoding="utf-8-sig")
    os.replace(path + ".tmp", path)
    print(f"[Info] Saved {path}")
    report(model, out)


if __name__ == "__main__":
    main()
