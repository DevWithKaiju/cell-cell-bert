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

Seeds are fixed, but GPU training is not bit-identical across GPU types: re-training an encoder run on a
different GPU gave the same accuracy within a few test sentences (0.760 vs. 0.767 on PubMed test for one
configuration and seed), not identical predictions. Greedy LLM inference reproduced the paper's outputs
(zero-shot gemma-4-E4B: 800/800 PubMed and 299/300 SemMed answers identical; LoRA gemma-4-31B: 500/500).

All commands are run from the repository root. Outputs go to `outputs/`.

## Repository layout

```
scripts/        the pipeline, numbered in the order it is run (01-07 data and runs, 08-14 cell-cell communication,
                15-22 analyses); each script's docstring (--help) lists its settings and outputs
src/ccbert/     the code the scripts use
  data/         offsets, reconstruction, entity markup and splits
  encoder/      encoder models, fine-tuning, continued pretraining
  llm/          QA4RE prompt, answer parsing, LoRA SFT
  analysis/     statistics, tables and figures of the paper
  ccc/          cell-cell communication comparison
ccc/            separate environment for scripts 08-14 (see step 5)
data/           not distributed (see "Data")
```

## Data

The benchmark consists of 800 PubMed sentences (main) and 1,500 SemMed sentences (auxiliary training data),
each with a pair of cell mentions and a binary label (relation / no relation) plus the relation type
(change, unidirectional, bidirectional). Sentence text is not redistributed: the Hugging Face dataset
[DevWithKaiju/cell-cell-communication](https://huggingface.co/datasets/DevWithKaiju/cell-cell-communication) holds
only offsets and hashes, and `scripts/01_reconstruct_dataset.py` downloads it to `data/release/` and rebuilds the
sentences from public sources:

- PubMed: fetched with NCBI E-utilities (set `NCBI_API_KEY` for 10 instead of 3 requests per second), or read from
  downloaded PubMed baseline files (`pubmed*n*.xml.gz`) with `--pubmed_baseline_dir`. The release was built from the
  PubMed 2025 baseline; E-utilities returns the current version of each record, so records revised since then fail
  the hash check (for the cell-pair pool, `--ccc --allow_mismatch` leaves them out and lists them; the 800
  benchmark sentences matched in December 2026).
- SemMedDB VER43 (2024) from the National Library of Medicine (requires a UMLS license):
  `semmedVER43_2024_R_SENTENCE.csv.gz` for the SemMed sentences, and `semmedVER43_2024_R_PREDICATION.csv.gz` +
  `semmedVER43_2024_R_PREDICATION_AUX.csv.gz` for `scripts/19_semmed_negatives.py extract` (by default in `data/`).

- `data/release/{pubmed,semmed}_offsets.csv`: offsets of the benchmark (input of step 1)
- `data/release/splits.csv`: the splits of the paper as id lists (input of `02`)
- `data/release/cell_pair_pool.csv`: offsets of the pool of 2,121,113 PubMed cell pairs (input of `01 --ccc`);
  `01 --ccc` rebuilds the pool for the CCC comparison (step 5) and, in the boundary format, the
  continued-pretraining corpus `data/cpt/cpt_corpus.csv` (step 2)

## Pipeline

### 1. Dataset

```bash
uv run python scripts/01_reconstruct_dataset.py --semmed_sentence_csv data/semmedVER43_2024_R_SENTENCE.csv.gz
uv run python scripts/02_make_splits.py --split_seeds 22 24 42
```

`01` writes `data/corpus/{pubmed,semmed}.csv` (every sentence is checked against the released SHA-256);
`02` writes the splits to `data/splits/` (it recomputes them, checks that they equal the released
`splits.csv` and writes the released ones): PubMed grouped by PMID and sentence into test 300 / dev 50 / train 450
(split 22 is the main split; 24 and 42 are the alternative splits), and SemMed into test 300 / train 1,080 /
val 120 (train + val = the "+SemMed" training data), each in the replacement (`[CELL0]`/`[CELL1]`) and boundary
(`<E0>…</E0>`) formats.

### 2. Encoders

Twelve configurations = entity representation (R: replacement, B: boundary) × classifier (CLS-only,
Entity-only, Hybrid; `CLS`/`ENT`/`HYB`) × pre-training (`base`: PubMedBERT, `cpt`: continued pretraining),
each with two training sets (`pubmed`: PubMed 450; `pubmed_semmed`: + SemMed 1,200) and 10 seeds.

```bash
# continued pretraining (optional: the R and B checkpoints are released as mizuno-group/ccbert-{R,B}-pretrained;
# the corpus is written by `01_reconstruct_dataset.py --ccc`, see step 5)
uv run python scripts/03_run_cpt.py --variant R          # or B

# main experiment: one run = training data x configuration x seed
uv run python scripts/04_finetune_encoder.py --train_data pubmed_semmed --model_type B-ENT --pretrain base --seed 22
#   --train_data {pubmed, pubmed_semmed}
#   --model_type {R,B}-{CLS,ENT,HYB}  --pretrain {base, cpt}
#   --seed {22, 24, 42, 57, 75, 11, 33, 66, 88, 99}

# amount of training data (R-ENT + cpt; PubMed {50,100,200,450} x SemMed {0,200,400,800,1200}, and PubMed 0 x SemMed 450)
uv run python scripts/04_finetune_encoder.py --model_type R-ENT --pretrain cpt --n_pubmed 450 --n_semmed 200 --seed 22

# alternative splits (split seeds 24 and 42)
uv run python scripts/04_finetune_encoder.py --split_seed 24 --train_data pubmed --model_type R-ENT --pretrain base --seed 22
```

### 3. LLMs

All LLMs receive the same QA4RE prompt (`src/ccbert/llm/prompt.py`; Supplementary S1).

```bash
# open LLMs, no thinking (greedy, one run)                          [--extra llm]
uv run --extra llm python scripts/05_llm_zeroshot.py --model google/gemma-4-31B-it
# open LLMs with thinking (10 generation seeds)                     [--extra llm]
uv run --extra llm python scripts/05_llm_zeroshot.py --model google/gemma-4-31B-it --thinking

# LoRA fine-tuning of gemma-4-31B (lr 5e-5, max length 2048, 10 seeds)   [--extra lora]
uv run --extra lora python scripts/06_llm_lora.py --train_data pubmed_semmed --seed 22

# OpenAI API (10 runs, --rep 0-9; needs OPENAI_API_KEY)              [--extra api]
uv run --extra api python scripts/07_llm_api.py --condition gpt-5 --eval_set pubmed --rep 0
```

The docstring of each script lists the models, conditions and seeds of the paper.

### 4. Analysis

| Script | Paper |
|---|---|
| `15_analyze_encoders.py` | Fig. 5 / encoder table (12 configurations × training data, Δ with Holm-adjusted Welch tests), ANOVA |
| `16_compare_systems.py` | Fig. 4, Table 2, comparison of all systems, TPR/TNR, bootstrap comparisons, SemMed test |
| `17_analyze_resplit.py` | Robustness across the three splits |
| `18_analyze_datasize.py` | Fig. 6 (SemMed added to PubMed 450) and all data-size conditions |
| `19_semmed_negatives.py` | Difficulty of SemMed negatives |
| `20_dataset_stats.py` | Dataset statistics, relation types, sentence length, frequent cells, dataset-construction figure |
| `21_error_analysis.py` | Error analysis of the best system of each type |
| `22_paper_extras.py` | Table 1, QA4RE prompt, LoRA learning curves, ANOVA table, key comparisons, numbers quoted in the text |

```bash
uv run python scripts/15_analyze_encoders.py
uv run python scripts/16_compare_systems.py
uv run python scripts/17_analyze_resplit.py
uv run python scripts/18_analyze_datasize.py
uv run python scripts/19_semmed_negatives.py extract      # once (SemMedDB tables in data/, see --semmed_dir)
uv run python scripts/19_semmed_negatives.py analyze
uv run python scripts/20_dataset_stats.py
uv run python scripts/21_error_analysis.py
uv run python scripts/22_paper_extras.py                  # after 15, 16 and 20
```

The analyses read the outputs of steps 1–3 at their default locations (`data/splits/`, `outputs/encoder/`,
`outputs/llm_zeroshot/`, `outputs/llm_lora/`, `outputs/llm_api/`) and write to `outputs/analysis/`. The zero-shot
LLMs and the API were run once on all 800 PubMed sentences; the test set of each split is cut out by id.

### 5. Cell–cell communication (CCC)

The LoRA-tuned gemma-4-31B of step 3 (PubMed + SemMed, 10 seeds) reads PubMed sentences about a tissue, and the
resulting literature network (cell-type pairs with positive sentences) is compared with the CCC network that
LIANA infers from scRNA-seq of the same tissue; the literature network is then used as a reference to score CCC
inference methods. Five mouse datasets: CCl4-injured liver (GSE212039), normal liver (Liver Cell Atlas,
GSE192742), normal brain at 3 months (Tabula Muris Senis, FACS), brain 8 hours after an LPS injection (motor cortex,
GSE211099) and brain 24 hours after middle cerebral artery occlusion (MCAO; GSE174574). For the LPS and MCAO datasets
the literature is the brain abstracts that mention LPS or stroke (MCAO). Cell-type pairs are undirected on both sides:
the LoRA model does not predict a direction, so method scores sum both directions.
For the CCl4 data, doublets are removed with scrublet (per sample, top-N cells by doublet score with N from
the expected 10x multiplet rate of 0.8% per 1,000 cells); the two atlases and the LPS data use their authors'
quality-controlled annotation. For the MCAO data, the 3 MCAO and 3 sham mice are clustered together and the Leiden
clusters are annotated from marker genes (`MCAO_CLUSTERS` in `src/ccbert/ccc/scrna.py`); only the MCAO cells are used.
The mice of a group are pooled.

The code is the package `src/ccbert/ccc/` and `scripts/08`–`14`. Apart from the LLM step, it runs in its own
environment `ccc/` (LIANA 1.10 and anndata 0.12 need pandas < 3, while the main lock pins pandas 3.0); the
original CellChat runs in an R environment made by `scripts/ccc/setup_cellchat_env.sh` (micromamba, R 4.5,
CellChat at a pinned commit; created in `envs/cellchat`).

The literature side is the released pool of PubMed cell pairs (every 2025-baseline sentence with two cells linked
to the Cell Ontology, one row per pair). `01 --ccc` fetches the title and abstract of all ~940,000 abstracts of the
pool (a few hours with `NCBI_API_KEY`, resumable; or from the baseline files with `--pubmed_baseline_dir`), checks
every sentence against its hash and writes
`data/cell_pairs/cell_pairs.csv` (`pmid`, `sent_id`, `ID_A`, `ID_B`, `Selected_Term_A`, `Selected_Term_B`,
`replaced_sentence` with `[CELL0]`/`[CELL1]`), `data/cell_pairs/abstracts.csv.gz` and the continued-pretraining
corpus `data/cpt/cpt_corpus.csv` (the same rows in the boundary format). Step 2 selects the abstracts of
each dataset by words in the title + abstract among the pool abstracts (an abstract outside the pool has no cell
pair). With E-utilities, a PubMed record revised since the 2025 baseline fails the hash check; `--allow_mismatch`
leaves such rows out and lists them (rebuilding from E-utilities in December 2026 recovered 99.7% of the rows, and
no cell-type pair crossed a positive threshold). The public scRNA-seq is downloaded by the scripts to
`data/raw/ccc/`.

```bash
uv sync --project ccc

# 0. cell-pair pool from the release (main environment)
uv run python scripts/01_reconstruct_dataset.py --ccc

# 1. scRNA-seq, cell-type annotation and the LIANA reference network
uv run --project ccc python scripts/08_ccc_scrna.py --dataset ccl4    # and liver, brain, brain_lps, brain_mcao
# 2. literature cell pairs mapped to the cell types (Cell Ontology release 2026-11-13)
uv run --project ccc python scripts/09_ccc_cell_pairs.py --dataset ccl4
# 3. relation of every cell pair by the 10 LoRA models (main environment, one GPU)   [--extra llm]
uv run --extra llm python scripts/10_ccc_llm_predict.py --dataset ccl4
# 4. literature network vs. LIANA
uv run --project ccc python scripts/11_ccc_literature_network.py --dataset ccl4
# 5. CCC methods: LIANA+ (7 methods, each with its own resource) and the original CellChat in R
uv run --project ccc python scripts/12_ccc_methods.py --dataset ccl4
bash scripts/ccc/setup_cellchat_env.sh
uv run --project ccc python scripts/13_ccc_cellchat_r.py --dataset ccl4    # ccl4, liver, brain (optional for the others)
# 6. scoring of the methods against the literature networks (after steps 1-5 for all five datasets)
uv run --project ccc python scripts/14_ccc_scoring.py
```

Outputs go to `outputs/ccc/{dataset}/` (`scrna/`, `literature/`, `llm/`, `methods/`, `cellchat_r/`) and
`outputs/ccc/scoring/` (precision@10/20, AUPRC and its ratio to random, early precision ratio, AUROC; figures; for
every dataset and method a network figure with the literature edges in red, the method's top pairs in blue and the
edges in both in purple). Each script's docstring (`--help`) lists its settings and outputs.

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
