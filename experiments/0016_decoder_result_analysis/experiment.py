import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
import re
import argparse

# Resolve directories
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
EXP_OUTPUT_DIR = os.path.join(OUTPUTS_DIR, "0016_decoder_result_analysis")

os.makedirs(EXP_OUTPUT_DIR, exist_ok=True)

# 公開版: SemMedの検索結果(ライセンスのため同梱しない)の置き場。旧解析(論文の図表には使わない)でだけ読む
SEMMED_HIT_PATH = os.path.join(PROJECT_ROOT, "data", "semmed_raw", "semmed_hit.csv")
SEMMED_DATA_PATH = os.path.join(PROJECT_ROOT, "data", "semmed", "data.csv")

def get_frequency_type(min_freq):
    if min_freq == 0: return 'Unseen (0)'
    elif min_freq < 5: return 'Rare (1-4)'
    else: return 'Frequent (5+)'

def get_original_pubmed_ids():
    raw_path = os.path.join(PROJECT_ROOT, "data", "pubmed", "data.csv")
    df = pd.read_csv(raw_path)
    df_0 = df[df["label"] == 0]
    df_1 = df[df["label"] == 1]
    min_len = 400
    df_balanced = pd.concat([df_0.head(min_len), df_1.head(min_len)])
    ids = (
        df_balanced["pmid"].astype(str) + "-" +
        df_balanced["sent_id"].astype(str) + "-" +
        df_balanced["ID_A"].astype(str) + "-" +
        df_balanced["ID_B"].astype(str)
    ).values
    return ids

# 論文の比較に使わないモデル(outputs/<exp>/<model_dir> のディレクトリ名)。
# - OpenBioLLM: 出力形式に従わず判定不能が多いため対象外(2026-10-23 ユーザー判断)
# - Qwen3.8-27B(思考なし): チャットテンプレートの既定は思考ありなので、
#   0024/0025(grace)の思考ありの結果 "Qwen_Qwen3.8-27B-thinking" を使う
EXCLUDED_MODELS = {"aaditya_Llama3-OpenBioLLM-8B", "Qwen_Qwen3.8-27B"}

ENTITY_TOKEN_RE = re.compile(r"\[cell\d+\]?|</?e\d+>")
BARE_ANSWER_RE = re.compile(r"[*\"'`]*([01])[*\"'`]*\.?")
OPTION_LINE_RE = re.compile(r"([01])\s*:")
EXPLICIT_ANSWER_RE = re.compile(r"(?:output|option|answer|label)(?: is)?\s*:?\s*[*\"'`]*([01])(?!\d)")


def parse_prediction(text):
    """
    デコーダ出力を0/1に変換する。判定できない場合は-1(anomaly、評価では強制不正解)。

    1. 小文字化し、[CELLn]・<En>等のエンティティトークンを除去する(中の数字を答えと誤読しないため)
    2. 出力全体が`1`/'0'/1.等の数字1つなら、それを答えとする
    3. 先頭が「1:」「0:」(QA4REの選択肢行をそのまま返した形)なら、その数字
    4. 「output/option/answer/label (is) (:) X」の明示的な回答表現をすべて拾い、
       数字が1種類ならそれを答え、0と1が混在すれば-1
    5. それ以外(文中の数字だけ、プロンプトの復唱等)は-1
    """
    text = ENTITY_TOKEN_RE.sub(" ", str(text).lower()).strip()

    m = BARE_ANSWER_RE.fullmatch(text)
    if m:
        return int(m.group(1))
    m = OPTION_LINE_RE.match(text)
    if m:
        return int(m.group(1))
    answers = set(EXPLICIT_ANSWER_RE.findall(text))
    if len(answers) == 1:
        return int(answers.pop())
    return -1

BASELINE_NAME = "R-ENT-CPT (Baseline)"


def holm(pvals):
    """Holm-Bonferroni補正。"""
    p = np.asarray(pvals, float)
    k = len(p)
    order = np.argsort(p)
    adj = np.empty(k)
    run = 0.0
    for i, idx in enumerate(order):
        run = max(run, (k - i) * p[idx])
        adj[idx] = min(run, 1.0)
    return adj


def test_vs_baseline(df_results, combined_tag):
    """各LLMとencoderのベースライン(R-ENT-CPT)の差を、seed内ペアのt検定で調べる(0013と同じ方式)。
    Holm補正は Experiment x Dataset x Metric ごとに、そのプロンプトの全モデルについて行う。
    is_best は0017のエラー解析と同じ基準(0014のPubMed Accuracyのseed平均が最大)で選んだモデル。
    """
    from scipy import stats

    base = df_results[df_results["Model"] == BASELINE_NAME]
    llm = df_results[df_results["Model"] != BASELINE_NAME].copy()
    llm["BaseModel"] = llm["Model"].str.replace(r" \[.*\]$", "", regex=True)

    sel = llm[(llm["Experiment"] == "0014_decoder") & (llm["Dataset"] == "pubmed")]
    best_model = sel.groupby("BaseModel")["Accuracy"].mean().idxmax() if not sel.empty else None

    rows = []
    for (exp, dataset), sub in llm.groupby(["Experiment", "Dataset"]):
        base_ds = base[base["Dataset"] == dataset].set_index("Seed")
        for metric in ["Accuracy", "MCC"]:
            for model, g in sub.groupby("BaseModel"):
                a = g.set_index("Seed")[metric]
                b = base_ds[metric]
                seeds = sorted(set(a.index) & set(b.index))
                if len(seeds) != len(a) or len(seeds) != len(b):
                    raise ValueError(f"seedがそろっていません: {exp} {model} {dataset} LLM={sorted(a.index)} base={sorted(b.index)}")
                d = a.loc[seeds].to_numpy() - b.loc[seeds].to_numpy()
                n = len(d)
                m, sd = d.mean(), d.std(ddof=1)
                t, p = stats.ttest_rel(a.loc[seeds], b.loc[seeds])
                tcrit = stats.t.ppf(0.975, n - 1)
                se = sd / np.sqrt(n)
                rows.append({
                    "Experiment": exp, "Dataset": dataset, "Metric": metric, "Model": model,
                    "is_best": model == best_model, "n_seed": n,
                    "llm_mean": a.loc[seeds].mean(), "baseline_mean": b.loc[seeds].mean(),
                    "diff": m, "ci_lo": m - tcrit * se, "ci_hi": m + tcrit * se,
                    "t": t, "p": p, "dz": m / sd if sd > 0 else np.nan,
                })
    df = pd.DataFrame(rows)
    df["p_holm"] = np.nan
    for _, idx in df.groupby(["Experiment", "Dataset", "Metric"]).groups.items():
        df.loc[idx, "p_holm"] = holm(df.loc[idx, "p"].to_numpy())
    df = df.sort_values(["Experiment", "Dataset", "Metric", "diff"], ascending=[True, True, True, False])
    path = os.path.join(EXP_OUTPUT_DIR, f"llm_vs_baseline_tests_{combined_tag}.csv")
    df.to_csv(path, index=False)
    print(f"\n[Info] LLM - {BASELINE_NAME} (seed内ペアt検定, Holmは Experiment x Dataset x Metric ごと):")
    print(df.to_string(index=False))
    print(f"[Info] Saved {path}")


def main():
    parser = argparse.ArgumentParser(description="Analyze decoder results.")
    parser.add_argument(
        "--exp_name", type=str, nargs="+", default=["0014_decoder"],
        help="Name(s) of the experiment(s) to analyze. Pass multiple values "
             "(e.g. --exp_name 0014_decoder 0015_decoder_qa4re) to line up their "
             "results side by side in the same plots."
    )
    args = parser.parse_args()

    exp_names = args.exp_name
    multi_exp = len(exp_names) > 1
    combined_tag = "_vs_".join(exp_names)

    from collections import defaultdict, Counter
    results = []
    anomalies = []
    predictions_dict = defaultdict(lambda: defaultdict(dict))
    instance_level_results = []

    for exp_name in exp_names:
        exp_path = os.path.join(OUTPUTS_DIR, exp_name)

        if not os.path.exists(exp_path):
            print(f"[Error] Directory not found: {exp_path}")
            continue

        # When comparing multiple experiments, tag each model with its source
        # experiment so identically-named models (e.g. "gpt-4") don't collide.
        model_suffix = f" [{exp_name}]" if multi_exp else ""

        # Find all CSV files in the experiment directory
        csv_files = glob.glob(os.path.join(exp_path, "**", "results_*.csv"), recursive=True)
        print(f"[Info] Found {len(csv_files)} result files for {exp_name}.")

        for file_path in csv_files:
            # Path structure: outputs/0014_decoder/<model_name>/<dataset_name>/results_<seed>.csv
            parts = file_path.split(os.sep)
            filename = parts[-1]
            dataset_name = parts[-2]
            if parts[-3] in EXCLUDED_MODELS:
                continue
            model_name = parts[-3] + model_suffix

            try:
                # Parse seed from 'results_22.csv'
                seed = int(filename.split("_")[1].split(".")[0])
            except ValueError:
                continue

            try:
                # outputは文字列で読む(空の行があると列全体が浮動小数になり"0"が"0.0"になる)
                df = pd.read_csv(file_path, dtype={"output": str})
            except Exception as e:
                print(f"[Warning] Failed to read {file_path}: {e}")
                continue

            if "label" not in df.columns or "output" not in df.columns:
                print(f"[Warning] Missing 'label' or 'output' in {file_path}")
                continue

            # 出力が空(思考の打ち切り等)の行は落とさず、判定不能として不正解に数える
            if df["label"].isna().any():
                raise ValueError(f"labelが欠損しています: {file_path}")
            df["output"] = df["output"].fillna("")

            if len(df) == 0:
                continue

            test_path = os.path.join(PROJECT_ROOT, "data", dataset_name, str(seed), "test_replacement.csv")
            df_test = None
            if os.path.exists(test_path):
                df_test = pd.read_csv(test_path)

            if dataset_name == "pubmed":
                old_ids = get_original_pubmed_ids()

                if df_test is not None:
                    overlap = df_test["id"].isin(old_ids).sum()
                    if not hasattr(main, f"overlap_printed_{seed}_{model_name}"):
                        if len(df) == 150:
                            print(f"[Info] PubMed Seed {seed} ({model_name}): {overlap}/{len(df_test)} ({overlap/len(df_test)*100:.1f}%) items are in the original 800-set. Excluding the rest.")
                            setattr(main, f"overlap_printed_{seed}_{model_name}", True)

                    if len(df) == 800:
                        df["id"] = old_ids
                    elif len(df) == len(df_test):
                        df["id"] = df_test["id"].values

                    df_test = df_test[df_test["id"].isin(old_ids)].reset_index(drop=True)
                    df = df_test[["id"]].merge(df, on="id", how="left").drop(columns=["id"])

            y_true = df["label"].astype(int).to_numpy()
            # copy=True は必須: Copy-on-Write下では .to_numpy() が読み取り専用配列を返し、
            # 下の anomaly 置換で ValueError になる
            y_pred = df["output"].apply(parse_prediction).to_numpy(copy=True)

            # Collect anomalies
            anomaly_mask = y_pred == -1
            if anomaly_mask.any():
                df_anomaly = df[anomaly_mask].copy()
                df_anomaly["Experiment"] = exp_name
                df_anomaly["Model"] = model_name
                df_anomaly["Dataset"] = dataset_name
                df_anomaly["Seed"] = seed
                anomalies.append(df_anomaly)

            # 評価（Metrics）計算のために -1 を「必ず間違える選択肢」に変換する
            # （正解が1なら0、正解が0なら1に変換して確実に不正解としてカウントさせる）
            y_pred[anomaly_mask] = 1 - y_true[anomaly_mask]

            # Store for agreement heatmap
            predictions_dict[dataset_name][seed][model_name] = y_pred.copy()

            # Calculate standard metrics
            acc = accuracy_score(y_true, y_pred)
            f1 = f1_score(y_true, y_pred, average='binary')
            mcc = matthews_corrcoef(y_true, y_pred)

            results.append({
                "Experiment": exp_name,
                "Model": model_name,
                "Dataset": dataset_name,
                "Seed": seed,
                "Accuracy": acc,
                "F1": f1,
                "MCC": mcc
            })

            # Collect instance level data for Frequency Analysis
            # Note: We need 'sentence' and 'id' from test_replacement.csv to map frequency
            if df_test is not None:
                # Since df and df_test are aligned (same length, same order), we can just assign id and sentence
                if len(df_test) == len(df):
                    df_instance = df.copy()
                    df_instance["id"] = df_test["id"].values
                    df_instance["sentence"] = df_test["sentence"].values
                    df_instance["Model"] = model_name
                    df_instance["Dataset"] = dataset_name
                    df_instance["Seed"] = seed
                    df_instance["output"] = y_pred # Override with parsed outputs
                    instance_level_results.append(df_instance)

    # === Add R-ENT-CPT Baseline ===
    # R-ENT-CPT results are in outputs/0002_ft_R_models/R-ENT-CPT/
    baseline_dir = os.path.join(OUTPUTS_DIR, "0002_ft_R_models", "R-ENT-CPT")
    if os.path.exists(baseline_dir):
        # We loop over available seeds in baseline_dir
        for seed_dir in glob.glob(os.path.join(baseline_dir, "*")):
            if not os.path.isdir(seed_dir):
                continue
            seed_str = os.path.basename(seed_dir)
            try:
                seed = int(seed_str)
            except ValueError:
                continue

            for dataset in ["pubmed", "semmed"]:
                pred_file = os.path.join(seed_dir, f"{dataset}_predictions_best.csv")
                true_file = os.path.join(PROJECT_ROOT, "data", dataset, seed_str, "test_replacement.csv")

                if os.path.exists(pred_file) and os.path.exists(true_file):
                    df_pred = pd.read_csv(pred_file)
                    df_true = pd.read_csv(true_file)

                    if "class_0" in df_pred.columns and "class_1" in df_pred.columns and "label" in df_true.columns:
                        if dataset == "pubmed":
                            old_ids = get_original_pubmed_ids()

                            if len(df_pred) == 800:
                                df_pred["id"] = old_ids
                            elif len(df_pred) == len(df_true):
                                df_pred["id"] = df_true["id"].values

                            df_true = df_true[df_true["id"].isin(old_ids)].reset_index(drop=True)
                            df_pred = df_true[["id"]].merge(df_pred, on="id", how="left").drop(columns=["id"])

                        y_pred_baseline = df_pred[["class_0", "class_1"]].values.argmax(axis=1)
                        y_true_baseline = df_true["label"].astype(int).values

                        if len(y_pred_baseline) == len(y_true_baseline):
                            # Store for agreement heatmap
                            predictions_dict[dataset][seed]["R-ENT-CPT (Baseline)"] = y_pred_baseline.copy()

                            acc = accuracy_score(y_true_baseline, y_pred_baseline)
                            f1 = f1_score(y_true_baseline, y_pred_baseline, average='binary')
                            mcc = matthews_corrcoef(y_true_baseline, y_pred_baseline)

                            results.append({
                                "Experiment": "0002_ft_R_models",
                                "Model": "R-ENT-CPT (Baseline)",
                                "Dataset": dataset,
                                "Seed": seed,
                                "Accuracy": acc,
                                "F1": f1,
                                "MCC": mcc
                            })

                            df_instance = df_true.copy()
                            df_instance["Model"] = "R-ENT-CPT (Baseline)"
                            df_instance["Dataset"] = dataset
                            df_instance["Seed"] = seed
                            df_instance["output"] = y_pred_baseline
                            instance_level_results.append(df_instance)
    # === End Baseline ===

    df_results = pd.DataFrame(results)

    # Process Frequency Types
    print(f"[Info] Loading ID mapping from {SEMMED_HIT_PATH}...")
    df_hit = pd.read_csv(SEMMED_HIT_PATH)
    name_to_id = dict(zip(df_hit['sub_name'], df_hit['sub_id']))
    name_to_id.update(dict(zip(df_hit['obj_name'], df_hit['obj_id'])))

    df_semmed_data = pd.read_csv(SEMMED_DATA_PATH)
    pred_to_names = dict(zip(df_semmed_data['pred_id'], zip(df_semmed_data['sub_name'], df_semmed_data['obj_name'])))

    # Compute id_counts per seed from train_replacement.csv
    seed_to_freq_counts = {}
    for seed in [22, 24, 42, 57, 75]:
        train_path = os.path.join(PROJECT_ROOT, "data", "semmed", str(seed), "train_replacement.csv")
        if not os.path.exists(train_path): continue
        df_train = pd.read_csv(train_path)
        train_ids = []
        for t_id in df_train['id']:
            try:
                pred_id = int(float(t_id))
                sub_name, obj_name = pred_to_names.get(pred_id, (None, None))
                if sub_name and obj_name:
                    id_a = name_to_id.get(sub_name)
                    id_b = name_to_id.get(obj_name)
                    if pd.notna(id_a): train_ids.append(id_a)
                    if pd.notna(id_b): train_ids.append(id_b)
            except ValueError:
                continue
        seed_to_freq_counts[seed] = Counter(train_ids)

    df_instance_level = pd.concat(instance_level_results, ignore_index=True) if instance_level_results else pd.DataFrame()
    if not df_instance_level.empty:
        freq_types = []
        for _, row in df_instance_level.iterrows():
            dataset = row['Dataset']
            seed = row['Seed']
            row_id = str(row['id'])
            id_counts = seed_to_freq_counts.get(seed, {})
            id_a, id_b = None, None

            if dataset == "pubmed":
                parts = row_id.split("-")
                if len(parts) >= 2:
                    id_a, id_b = parts[-2], parts[-1]
            else:
                try:
                    pred_id = int(float(row_id))
                    sub_name, obj_name = pred_to_names.get(pred_id, (None, None))
                    if sub_name and obj_name:
                        id_a = name_to_id.get(sub_name)
                        id_b = name_to_id.get(obj_name)
                except ValueError:
                    pass

            if pd.isna(id_a) or pd.isna(id_b) or not id_counts:
                freq_types.append("Unknown")
            else:
                freq_a = id_counts.get(id_a, 0)
                freq_b = id_counts.get(id_b, 0)
                freq_types.append(get_frequency_type(min(freq_a, freq_b)))

        df_instance_level['freq_type'] = freq_types

    if df_results.empty:
        print("[Info] No metrics calculated. Ensure models have output valid rows.")
        return

    # Save raw results
    raw_path = os.path.join(EXP_OUTPUT_DIR, "all_metrics_raw.csv")
    df_results.to_csv(raw_path, index=False)

    # Aggregate stats over random seeds
    agg_df = df_results.groupby(["Model", "Dataset"])[["Accuracy", "F1", "MCC"]].agg(['mean', 'std']).reset_index()
    # Flatten the multi-level columns
    agg_df.columns = ['_'.join(col).strip('_') for col in agg_df.columns.values]

    # Save summary
    summary_path = os.path.join(EXP_OUTPUT_DIR, f"summary_metrics_{combined_tag}.csv")
    agg_df.to_csv(summary_path, index=False)

    # Save raw results (update filename to include exp_name)
    raw_path = os.path.join(EXP_OUTPUT_DIR, f"all_metrics_raw_{combined_tag}.csv")
    df_results.to_csv(raw_path, index=False)

    test_vs_baseline(df_results, combined_tag)

    # Save anomalies
    anomalies_path = os.path.join(EXP_OUTPUT_DIR, f"anomalous_outputs_{combined_tag}.csv")
    if anomalies:
        df_anomalies = pd.concat(anomalies, ignore_index=True)
        df_anomalies.to_csv(anomalies_path, index=False)
        print(f"[Info] Found {len(df_anomalies)} anomalous outputs.")
        print(f"       Anomalies saved to: {anomalies_path}")
    else:
        print("[Info] No anomalous outputs found.")

    print(f"[Info] Aggregated metrics for {len(df_results)} runs.")
    print(f"       Raw metrics saved to: {raw_path}")
    print(f"       Summary metrics saved to: {summary_path}")

    # Plotting using seaborn
    sns.set_theme(style="whitegrid")

    for dataset in df_results["Dataset"].unique():
        subset = df_results[df_results["Dataset"] == dataset].copy()

        # Sort models alphabetically
        subset = subset.sort_values(by=["Model"])
        sorted_models = subset["Model"].unique()

        for metric in ["Accuracy", "F1", "MCC"]:
            plt.figure(figsize=(12, 6))

            # 論文の固定ベースライン(R-ENT-CPT)を強調する(metricごとのbestではなく常に同じモデル)
            colors = {model: "hotpink" if model == "R-ENT-CPT (Baseline)" else "skyblue" for model in sorted_models}

            # Draw the barplot
            try:
                ax = sns.barplot(
                    data=subset,
                    x="Model",
                    y=metric,
                    hue="Model",
                    palette=colors,
                    legend=False,
                    errorbar=None,
                    alpha=0.8,
                    order=sorted_models
                )
            except TypeError:
                # Fallback for older seaborn
                ax = sns.barplot(
                    data=subset,
                    x="Model",
                    y=metric,
                    palette=[colors[m] for m in sorted_models],
                    ci=None,
                    alpha=0.8,
                    order=sorted_models
                )

            # Overlay the individual seeds as a stripplot
            sns.stripplot(
                data=subset,
                x="Model",
                y=metric,
                color="black",
                jitter=True,
                alpha=0.7,
                ax=ax,
                order=sorted_models
            )

            plt.title(f"{metric} Comparison on {dataset.capitalize()} (Prompt Decoder)", fontsize=16)
            plt.ylabel(metric, fontsize=14)
            plt.xlabel("Model", fontsize=14)
            plt.xticks(rotation=45, ha='right')
            plt.ylim(0, 1)
            plt.tight_layout()

            # Save the figure
            plot_path = os.path.join(EXP_OUTPUT_DIR, f"plot_{combined_tag}_{dataset}_{metric.lower()}.png")
            plt.savefig(plot_path, dpi=300)
            plt.close()

            print(f"[Info] Saved plot to {plot_path}")

    # === Output Frequency Analysis ===
    print("[Info] Plotting Frequency Analysis (Unseen / Rare / Frequent)...")
    if not df_instance_level.empty:
        df_freq = df_instance_level[df_instance_level["freq_type"] != "Unknown"]

        # Write Frequency Distribution Summary to TXT
        for dataset in df_freq["Dataset"].unique():
            df_d = df_freq[df_freq["Dataset"] == dataset]
            txt_path = os.path.join(EXP_OUTPUT_DIR, f"{combined_tag}_{dataset}_frequency_distribution.txt")
            with open(txt_path, "w") as f:
                f.write(f"Entity Frequency Distribution for {dataset.capitalize()}\n")
                f.write("="*50 + "\n")

                if not df_d.empty:
                    first_seed = df_d["Seed"].iloc[0]
                    first_model = df_d["Model"].iloc[0]
                    subset = df_d[(df_d["Seed"] == first_seed) & (df_d["Model"] == first_model)]
                    counts = subset["freq_type"].value_counts()
                    total = counts.sum()

                    for f_type in ["Unseen (0)", "Rare (1-4)", "Frequent (5+)"]:
                        count = counts.get(f_type, 0)
                        if total > 0:
                            f.write(f" - {f_type}: {count} cases ({count/total*100:.1f}%)\n")
                        else:
                            f.write(f" - {f_type}: 0 cases\n")

        # Calculate metrics per (Model, Dataset, freq_type, Seed)
        freq_results = []
        for (model, dataset, freq_type, seed), group in df_freq.groupby(["Model", "Dataset", "freq_type", "Seed"]):
            acc = accuracy_score(group['label'], group['output'])
            if len(group['label'].unique()) > 1 or len(group['output'].unique()) > 1:
                mcc = matthews_corrcoef(group['label'], group['output'])
            else:
                mcc = 0.0
            freq_results.append({
                "Model": model,
                "Dataset": dataset,
                "freq_type": freq_type,
                "Seed": seed,
                "Accuracy": acc,
                "MCC": mcc
            })

        df_freq_metrics = pd.DataFrame(freq_results)

        for dataset in df_freq_metrics["Dataset"].unique():
            subset = df_freq_metrics[df_freq_metrics["Dataset"] == dataset].copy()
            subset = subset.sort_values(by=["Model"])
            sorted_models = subset["Model"].unique()

            for metric in ["Accuracy", "MCC"]:
                plt.figure(figsize=(14, 6))
                ax = sns.barplot(
                    data=subset,
                    x="Model",
                    y=metric,
                    hue="freq_type",
                    hue_order=["Unseen (0)", "Rare (1-4)", "Frequent (5+)"],
                    palette="viridis",
                    alpha=0.8,
                    order=sorted_models
                )
                plt.title(f"{metric} by Entity Frequency on {dataset.capitalize()}", fontsize=16)
                plt.ylabel(metric, fontsize=14)
                plt.xlabel("Model", fontsize=14)
                plt.xticks(rotation=45, ha='right')
                plt.ylim(0.0, 1)

                # Move legend outside
                plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

                if metric == 'MCC':
                    plt.axhline(0, color='gray', linestyle='--', linewidth=0.8)

                plt.tight_layout()

                plot_path = os.path.join(EXP_OUTPUT_DIR, f"plot_{combined_tag}_{dataset}_frequency_{metric.lower()}.png")
                plt.savefig(plot_path, dpi=300)
                plt.close()
                print(f"[Info] Saved frequency plot to {plot_path}")


    # === Output Agreement Heatmap ===
    print("[Info] Generating agreement heatmaps...")
    for dataset, seeds_dict in predictions_dict.items():
        models_in_dataset = set()
        for seed, models_dict in seeds_dict.items():
            models_in_dataset.update(models_dict.keys())
        models_in_dataset = sorted(list(models_in_dataset))

        if len(models_in_dataset) < 2:
            continue

        common_seeds = []
        for seed, models_dict in seeds_dict.items():
            if set(models_in_dataset).issubset(set(models_dict.keys())):
                common_seeds.append(seed)

        if not common_seeds:
            print(f"[Warning] No common seeds found across all models for dataset {dataset}. Skipping heatmap.")
            continue

        flat_preds = {m: [] for m in models_in_dataset}
        for seed in common_seeds:
            for m in models_in_dataset:
                flat_preds[m].extend(seeds_dict[seed][m])

        for m in models_in_dataset:
            flat_preds[m] = np.array(flat_preds[m])

        agreement_matrix = np.zeros((len(models_in_dataset), len(models_in_dataset)))
        for i, m1 in enumerate(models_in_dataset):
            for j, m2 in enumerate(models_in_dataset):
                agreement = np.mean(flat_preds[m1] == flat_preds[m2])
                agreement_matrix[i, j] = agreement

        agreement_df = pd.DataFrame(agreement_matrix, index=models_in_dataset, columns=models_in_dataset)

        mask = np.triu(np.ones_like(agreement_matrix, dtype=bool), k=1)

        plt.figure(figsize=(min(14, len(models_in_dataset)*1.2 + 3), min(12, len(models_in_dataset)*1.2 + 2)))
        sns.heatmap(agreement_df, annot=True, cmap="Blues", fmt=".3f", vmin=0.4, vmax=1.0,
                    mask=mask, cbar_kws={'label': 'Agreement Fraction'})
        plt.title(f"Model Prediction Agreement - {dataset.capitalize()}", fontsize=16)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()

        heatmap_path = os.path.join(EXP_OUTPUT_DIR, f"heatmap_agreement_{combined_tag}_{dataset}.png")
        plt.savefig(heatmap_path, dpi=300)
        plt.close()
        print(f"[Info] Saved agreement heatmap to {heatmap_path}")

    print("[Info] Analysis complete.")

if __name__ == "__main__":
    main()
