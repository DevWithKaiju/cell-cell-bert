# Cell-Cell BERT: a PubMed benchmark for cell–cell relation extraction

Code for our study that builds a sentence-level benchmark for cell–cell relation extraction from PubMed and
compares encoders, LoRA-tuned LLMs, open LLMs and API LLMs on it.

> Mei Yoshikawa, Tadahaya Mizuno, Yohei Ohto, Hiromi Fujimoto, Hiroyuki Kusuhara.
> *bioRxiv* (2025). https://doi.org/10.64898/2025.12.01.691726

## Environment

Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/mizuno-group/cell-cell-bert.git
cd cell-cell-bert
uv sync                    # core: data, encoders, statistics, figures
uv sync --extra llm        # + vLLM for the open-LLM evaluation
uv sync --extra lora       # + peft/trl for the LoRA fine-tuning
uv sync --extra api        # + openai for the API evaluation
uv sync --all-extras       # everything
```

`uv.lock` pins the exact versions. The paper's experiments were run on two GPU clusters with the same stack
(Python 3.12, PyTorch 2.11 with CUDA 13.0, transformers 5.14.1, vLLM 0.26.0, trl 1.13.0, accelerate 1.15.0);
the only differences were peft (0.21, used for the LoRA runs) and openai (3.13, used for the API runs), which
are the versions pinned here. To use the CUDA 13.0 build of PyTorch, add the PyTorch index
(`https://download.pytorch.org/whl/cu130`) as a uv source for `torch`.

All commands are run from the repository root. Outputs go to `outputs/<experiment>/`.

## Repository layout

```
experiments/<ID>_<name>/   one directory per experiment of the paper (IDs are kept so that every number can
                           be traced back to the code that produced it)
src/cc_bert/               encoder models, fine-tuning loop and text utilities
src/cc_gemma/              LoRA SFT of gemma-4 (data, prompts, training)
cpt/                       continued pretraining (MLM) of PubMedBERT
data/                      not distributed (see "Data")
```

Some experiments are imported by later ones as helper modules (for example, `0029` provides the ANOVA,
`0016` parses LLM answers, `0015` holds the QA4RE prompt). Their own `main()` refers to earlier experiments of
the project that are not part of this repository and is not needed to reproduce the paper.

Code comments and console messages are in Japanese; identifiers, file names and figures are in English.

## Data

The benchmark consists of 800 PubMed sentences (main) and 1,500 SemMed sentences (auxiliary training data),
each with a pair of cell mentions and a binary label (relation / no relation) plus the relation type
(change, unidirectional, bidirectional). Sentence text is not redistributed; see the dataset card for how to
obtain it. Experiments read the following files under `data/`:

- `data/pubmed/data.csv`, `data/semmed/data.csv`: annotated sentences (PubMed: `pmid`, `sent_id`, cell IDs;
  SemMed: `pred_id`)
- `data/raw/semmed/01_semmed_db/`: SemMedDB (sqlite shards; only to look up the PubMed IDs of the SemMed
  sentences in `0049`, requires a UMLS license)

## Pipeline

### 1. Dataset

| Experiment | What it does |
|---|---|
| `0001_ft_preprocess` | Entity markup: replacement (`[CELL0]`/`[CELL1]`) and boundary (`<E0>…</E0>`) formats |
| `0026_fixed_split_preprocess` | SemMed test set (300 sentences) |
| `0035_pubmed_group_split` | PubMed split grouped by PMID/sentence: test 300 / train 450 / dev 50; SemMed train/val without sentences shared with PubMed |
| `0049_dataset_stats` | Table 1, label distribution, sentence length, frequent cells, dataset-construction figure, supplementary tables |

```bash
uv run python experiments/0026_fixed_split_preprocess/experiment.py --split_seed 22 --n_test 300
uv run python experiments/0035_pubmed_group_split/experiment.py --split_seed 22 --n_test 300
```

### 2. Encoders

Twelve configurations = entity representation (R: replacement, B: boundary) × classifier (CLS-only,
Entity-only, Hybrid; `CLS`/`ENT`/`HYB`) × pre-training (`base`: PubMedBERT, `CPT`: continued pretraining),
each with two training sets (`pubmed`: PubMed 450; `pubmed_semmed`: + SemMed 1,200) and 10 seeds.

```bash
# continued pretraining (optional: the R and B checkpoints are released as mizuno-group/ccbert-{R,B}-pretrained)
uv run python cpt/run_cpt.py --variant R          # or B

# main experiment: one run = training data x configuration x seed
uv run python experiments/0037_ft_pubmed_main/experiment.py --train_data pubmed_semmed --model_type B-ENT-base --seed 22
#   --train_data {pubmed, pubmed_semmed}
#   --model_type {R,B}-{CLS,ENT,HYB}-{base,CPT}
#   --seed {22, 24, 42, 57, 75, 11, 33, 66, 88, 99}

# amount of training data (R-ENT-CPT; PubMed 50-450 x SemMed 0-1,200)
uv run python experiments/0043_ft_pubmed_datasize/experiment.py --model_type R-ENT-CPT --condition pm450_sm200 --seed 22

# alternative splits (split seeds 24 and 42)
uv run python experiments/0044_ft_pubmed_resplit/experiment.py --split_seed 24 --train_data pubmed --model_type R-ENT-base --seed 22
```

### 3. LLMs

All LLMs receive the same QA4RE prompt (defined in `0015_decoder_qa4re`; Supplementary S3).

```bash
# open LLMs, no thinking (greedy, one run)                          [--extra llm]
uv run python experiments/0028_decoder_qa4re_fixed_split/experiment.py --model google/gemma-4-31B-it
# open LLMs with thinking (10 generation seeds)                     [--extra llm]
uv run python experiments/0028_decoder_qa4re_fixed_split/experiment_thinking.py --model google/gemma-4-31B-it

# LoRA fine-tuning of gemma-4-31B (lr 5e-5, max length 2048, 10 seeds)   [--extra lora --extra llm]
uv run python experiments/0041_lora_gemma31b_pubmed/experiment.py --train_data pubmed_semmed --seed 22

# OpenAI API (10 repetitions; needs OPENAI_API_KEY)                  [--extra api]
uv run python experiments/0040_decoder_gpt_api_pubmed/experiment.py --condition gpt-5 --test pubmed --rep 0
```

Run `--help` on each script for the full list of options (models, conditions, seeds).

### 4. Analysis

| Experiment | Paper |
|---|---|
| `0038_ft_pubmed_main_analysis` | Fig. 5 / encoder table (12 configurations × training data, Δ with Holm-adjusted Welch tests), ANOVA |
| `0039_pubmed_encoder_decoder_analysis` | Fig. 4, Table 2, comparison of all systems, TPR/TNR, bootstrap comparisons, SemMed test |
| `0045_pubmed_resplit_analysis` | Robustness across three splits |
| `0046_ft_pubmed_datasize_analysis` | Fig. 6 (SemMed added to PubMed 450) and all data-size conditions |
| `0047_semmed_negative_difficulty` | Difficulty of SemMed negatives |
| `0049_dataset_stats/paper_extras.py` | Table 1, QA4RE prompt, LoRA learning curves, ANOVA table, key comparisons, numbers quoted in the text |
| `0050_error_analysis` | Error analysis of the best system of each type |

```bash
uv run python experiments/0038_ft_pubmed_main_analysis/experiment.py
uv run python experiments/0039_pubmed_encoder_decoder_analysis/experiment.py
uv run python experiments/0045_pubmed_resplit_analysis/experiment.py
uv run python experiments/0046_ft_pubmed_datasize_analysis/experiment.py
uv run python experiments/0047_semmed_negative_difficulty/experiment.py analyze
uv run python experiments/0049_dataset_stats/experiment.py
uv run python experiments/0049_dataset_stats/dataset_figure.py
uv run python experiments/0049_dataset_stats/paper_extras.py
uv run python experiments/0050_error_analysis/experiment.py
```

The analyses expect the outputs of steps 2–3 at their default locations under `outputs/`.

## Citation

```bibtex
@article{Yoshikawa2025CCBERT,
  title   = {Designing Cell-Cell Relation Extraction Models: A Systematic Evaluation of Entity Representation and Pre-training Strategies},
  author  = {Yoshikawa, Mei and Mizuno, Tadahaya and Ohto, Yohei and Fujimoto, Hiromi and Kusuhara, Hiroyuki},
  journal = {bioRxiv},
  year    = {2025},
  doi     = {10.64898/2025.12.01.691726}
}
```

## License

MIT (see `LICENSE`). The dataset sources keep their own terms: PubMed abstracts are subject to the
NLM/publisher terms, and SemMedDB requires a UMLS license.

## Contact

- Mei Yoshikawa (main contributor) – lion.giraffe.may.2525[at]gmail.com
- Tadahaya Mizuno (lead contact) – tadahaya[at]gmail.com
