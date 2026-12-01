import os
import sys
import argparse
import textwrap
import pandas as pd
from tqdm import tqdm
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

def get_parser():
    parser = argparse.ArgumentParser(description="Run LLM evaluation for relation extraction.")
    parser.add_argument("--model", type=str, default="gpt-4", help="Model name (e.g., gpt-4, gemini-1.5-flash, meta-llama/Llama-3-8b-it)")
    parser.add_argument("--datasets", type=str, nargs="+", default=["semmed", "pubmed"], choices=["semmed", "pubmed"], help="Datasets to process")
    parser.add_argument("--seeds", type=int, nargs="+", default=[22, 24, 42, 57, 75], help="List of random seeds to process.")
    parser.add_argument("--debug", action="store_true", help="Run in debug mode (only process the first 10 rows).")
    parser.add_argument("--use_hf", action="store_true", help="Use Hugging Face pipeline instead of vLLM for local models.")
    parser.add_argument(
        "--split_dir", type=str, default=None,
        help="固定した分割(ccbert_for_iibmpの0026_fixed_split_preprocessの出力)を読む。指定すると--seedsは使わず、"
             "SemMedはtest、PubMedは全件(test_full)を1回ずつ処理してresults.csvに書く。",
    )
    parser.add_argument("--output_exp_name", type=str, default="0015_decoder_qa4re", help="outputs/配下の出力先の実験名")
    return parser


def iter_inputs(args, dataset):
    """(出力ファイル名, 入力パス)を返す。固定した分割ならデータセットごとに1つ、それ以外はseedごと。"""
    if args.split_dir is not None:
        name = "test_replacement.csv" if dataset == "semmed" else "test_full_replacement.csv"
        return [("results.csv", os.path.join(args.split_dir, dataset, name))]
    return [(f"results_{seed}.csv", os.path.join(PROJECT_ROOT, "data", dataset, str(seed), "test_replacement.csv"))
            for seed in args.seeds]

def get_llm_prediction(sentence: str, model_name: str, client=None, hf_pipeline=None) -> str:
    prompt = PROMPT_TEMPLATE.format(sentence=to_prompt_cell_tokens(sentence))
    
    try:
        if hf_pipeline is not None:
            # Local Hugging Face Pipeline
            # Note: Models like Gemma do not support the "system" role, so we combine it into the user prompt.
            messages = [
                {"role": "user", "content": f"You are a biomedical expert.\n\n{prompt}"}
            ]
            outputs = hf_pipeline(
                messages,
                max_new_tokens=10,
                temperature=0.0,
                do_sample=False
            )
            reply = outputs[0]["generated_text"][-1]["content"]
            return reply.strip()
            
        elif model_name.startswith("gemini"):
            # Gemini API
            import time
            time.sleep(4.1) # Avoid Free Tier Rate Limit (15 RPM)
            for attempt in range(3):
                try:
                    response = client.generate_content(
                        "You are a biomedical expert.\n\n" + prompt,
                        generation_config={"temperature": 0.0}
                    )
                    return response.text.strip()
                except Exception as e:
                    if attempt < 2 and ("429" in str(e) or "quota" in str(e).lower()):
                        print(f"Rate limit hit, sleeping for 10 seconds...")
                        time.sleep(10)
                    else:
                        raise e
            
        else:
            # OpenAI API (or vLLM API)
            kwargs = {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": "You are a biomedical expert."},
                    {"role": "user", "content": prompt}
                ]
            }
            if "gpt-5" not in model_name.lower() and "o1" not in model_name.lower():
                kwargs["temperature"] = 0.0
                
            response = client.chat.completions.create(**kwargs)
            return response.choices[0].message.content.strip()
            
    except Exception as e:
        print(f"[Error] Prediction failed: {e}")
        return "error"

def main(args=None):
    if args is None:
        args = get_parser().parse_args()
    
    client = None
    hf_pipeline = None
    vllm_model = None
    tokenizer = None

    if "/" in args.model:
        if args.use_hf:
            # Hugging Face local inference
            import torch
            from transformers import pipeline
            print(f"[Info] Loading Hugging Face model {args.model} locally...")
            hf_pipeline = pipeline(
                "text-generation",
                model=args.model,
                model_kwargs={"torch_dtype": torch.bfloat16},
                device_map="auto"
            )
        else:
            # vLLM local inference
            from vllm import LLM
            from transformers import AutoTokenizer
            print(f"[Info] Loading vLLM model {args.model} locally...")
            vllm_args = {"model": args.model, "gpu_memory_utilization": 0.90}
            # 既定の最大文脈長(Qwen3.8/MedGemma 27Bは128k級)だとGPU1枚にKVキャッシュが
            # 収まらず起動に失敗しうるため上限を下げる。プロンプトは数千トークン以下なので影響しない。
            if "qwen" in args.model.lower() or "medgemma-27b" in args.model.lower():
                vllm_args["max_model_len"] = 32768
            vllm_model = LLM(**vllm_args)
            tokenizer = AutoTokenizer.from_pretrained(args.model)
    elif args.model.startswith("gemini"):
        # Gemini API
        import google.generativeai as genai
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable is missing.")
        genai.configure(api_key=api_key)
        client = genai.GenerativeModel(args.model)
    else:
        # OpenAI API
        from openai import OpenAI
        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_API_BASE")
        if base_url:
            client = OpenAI(api_key=api_key or "EMPTY", base_url=base_url)
        else:
            if not api_key:
                raise ValueError("OPENAI_API_KEY environment variable is missing.")
            client = OpenAI(api_key=api_key)

    for dataset in args.datasets:
        output_dir = os.path.join(PROJECT_ROOT, "outputs", args.output_exp_name, args.model.replace("/", "_"), dataset)
        os.makedirs(output_dir, exist_ok=True)

        for output_name, input_path in iter_inputs(args, dataset):
            if not os.path.exists(input_path):
                if args.split_dir is not None:
                    raise FileNotFoundError(f"Fixed split input not found: {input_path}")
                print(f"[Warning] File not found: {input_path}")
                continue

            output_path = os.path.join(output_dir, output_name)

            print(f"Processing {dataset} {input_path}...")
            df = pd.read_csv(input_path)
            if "label" in df.columns:
                df["label"] = df["label"].apply(lambda x: int(float(x)) if pd.notna(x) else x)
            
            if args.debug:
                df = df.head(10)
                print("[Debug Mode] Processing only the first 10 rows.")
    
            if vllm_model is not None:
                # Batch inference using vLLM
                from vllm import SamplingParams
                prompts = []
                valid_rows = []
                
                for _, row in df.iterrows():
                    processed_sentence = convert_boundary_to_replacement(row["sentence"])
                    prompt = PROMPT_TEMPLATE.format(sentence=to_prompt_cell_tokens(processed_sentence))
                    messages = [{"role": "user", "content": f"You are a biomedical expert.\n\n{prompt}"}]
                    # 思考なし条件で統一する(Qwen3.8はテンプレート既定で思考ONのため明示的に切る。
                    # gemma-4は既定でOFFなのでプロンプトは変わらない。テンプレートが参照しない
                    # モデルでは無視される)。思考ありは0024/0025で別途評価する。
                    try:
                        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                    except ValueError:
                        # Fallback for models without a chat_template
                        if getattr(tokenizer, "chat_template", None) is None:
                            model_name_lower = args.model.lower()
                            if "mistral" in model_name_lower or "mixtral" in model_name_lower:
                                tokenizer.chat_template = "{{ bos_token }}{% for message in messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}{% if message['role'] == 'user' %}{{ '[INST] ' + message['content'] + ' [/INST]' }}{% elif message['role'] == 'assistant' %}{{ message['content'] + eos_token}}{% else %}{{ raise_exception('Only user and assistant roles are supported!') }}{% endif %}{% endfor %}"
                            else:
                                # Default to Llama-3 format
                                tokenizer.chat_template = "{% set loop_messages = messages %}{% for message in loop_messages %}{% set content = '<|start_header_id|>' + message['role'] + '<|end_header_id|>\n\n'+ message['content'] | trim + '<|eot_id|>' %}{% if loop.index0 == 0 %}{% set content = bos_token + content %}{% endif %}{{ content }}{% endfor %}{% if add_generation_prompt %}{{ '<|start_header_id|>assistant<|end_header_id|>\n\n' }}{% endif %}"
                            prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                        else:
                            raise
                    prompts.append(prompt_text)
                    valid_rows.append(row)
                    
                sampling_params = SamplingParams(temperature=0.0, max_tokens=10)
                bos = tokenizer.bos_token
                if bos is not None and not all(p.startswith(bos) and not p.startswith(bos + bos) for p in prompts):
                    raise ValueError(f"チャットテンプレートの出力がBOS({bos!r})1つで始まっていません")
                # チャットテンプレートの文字列は必要な特殊トークン(BOS等)を既に含むので、vLLMに
                # もう一度足させない(足すとLlama-3.1/BioMistral/gemma-3系でBOSが二重になる)。
                outputs = vllm_model.generate(
                    prompts, sampling_params, tokenization_kwargs={"add_special_tokens": False}
                )
                
                results = []
                for row, out in zip(valid_rows, outputs):
                    processed_sentence = convert_boundary_to_replacement(row["sentence"])
                    answer = out.outputs[0].text.strip()
                    results.append({
                        "sentence": processed_sentence,
                        "output": answer,
                        "label": row["label"]
                    })
            else:
                # Sequential inference for APIs and HF Pipeline
                results = []
                for _, row in tqdm(df.iterrows(), total=len(df), desc=output_name):
                    original_sentence = row["sentence"]
                    gold_label = row["label"]
        
                    processed_sentence = convert_boundary_to_replacement(original_sentence)
                    answer = get_llm_prediction(
                        sentence=processed_sentence, 
                        model_name=args.model, 
                        client=client, 
                        hf_pipeline=hf_pipeline
                    )
        
                    results.append({
                        "sentence": processed_sentence,
                        "output": answer,
                        "label": gold_label
                    })
    
            pd.DataFrame(results).to_csv(output_path, index=False, encoding="utf-8-sig")
            print(f"Saved results to {output_path}")

if __name__ == "__main__":
    main()