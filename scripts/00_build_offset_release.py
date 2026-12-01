"""Build the offset-only release of the corpus (authors only; users start from 01_reconstruct_dataset.py).

Inputs are the in-house annotation files and the SemMedDB sentences of the annotated predications:

    --pubmed_csv        pmid, sent_id, ID_A, ID_B, Selected_Term_A, Selected_Term_B, Sentence, label, vitro, relationship
    --semmed_csv        pred_id, sub_name, obj_name, predicate, ann_other_cleaned, label, vitro, relationship, not_cell
    --semmed_sentences  pred_id, sentence_id, pmid, sentence   (SemMedDB PREDICATION -> SENTENCE)

The rows used in the paper are selected as in the original experiments (PubMed: first 400 rows per label after
removing unlabeled rows and duplicated sentence/cell pairs; SemMed: first 750 rows per label among cell-cell
rows after removing unlabeled rows and duplicated predications) and written in their original order.

Outputs: <out_dir>/pubmed_offsets.csv, <out_dir>/semmed_offsets.csv
"""

import argparse
from pathlib import Path

import pandas as pd

from ccbert.data import offsets
from ccbert.data.sources import fetch_pubmed_sections

PUBMED_PER_LABEL = 400
SEMMED_PER_LABEL = 750


def select_pubmed(path):
    df = pd.read_csv(path)
    df = df.dropna(subset=["label"]).drop_duplicates(subset=["sent_id", "ID_A", "ID_B"])
    df["label"] = df["label"].astype(int)
    used = pd.concat([df[df.label == 0].head(PUBMED_PER_LABEL), df[df.label == 1].head(PUBMED_PER_LABEL)]).sort_index()
    used = used.rename(columns={"ID_A": "cell_a_id", "ID_B": "cell_b_id", "Selected_Term_A": "cell_a",
                                "Selected_Term_B": "cell_b", "Sentence": "sentence"})
    used["pmid"], used["sent_id"] = used["pmid"].astype(int), used["sent_id"].astype(int)
    return used[offsets.PUBMED_COLUMNS].reset_index(drop=True)


def select_semmed(path, sentences_path):
    df = pd.read_csv(path)
    df = df[df["not_cell"].astype(str).str.strip().str.upper() == "FALSE"].dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    df = df.drop_duplicates(subset=["pred_id"])
    used = pd.concat([df[df.label == 0].head(SEMMED_PER_LABEL), df[df.label == 1].head(SEMMED_PER_LABEL)]).sort_index()
    used["pred_id"] = used["pred_id"].astype(int)
    src = pd.read_csv(sentences_path)
    if src["pred_id"].duplicated().any():
        raise ValueError("A predication maps to more than one SemMedDB sentence")
    used = used.merge(src[["pred_id", "sentence_id", "pmid"]], on="pred_id", how="left", validate="one_to_one")
    if used["sentence_id"].isna().any():
        raise ValueError(f"{used['sentence_id'].isna().sum()} predications have no SemMedDB sentence")
    used = used.rename(columns={"sub_name": "subject", "obj_name": "object", "ann_other_cleaned": "sentence"})
    used["sentence_id"], used["pmid"] = used["sentence_id"].astype(int), used["pmid"].astype(int)
    source = dict(zip(src["sentence_id"].astype(int), src["sentence"]))
    return used[offsets.SEMMED_COLUMNS].reset_index(drop=True), source


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pubmed_csv", type=Path, required=True)
    p.add_argument("--semmed_csv", type=Path, required=True)
    p.add_argument("--semmed_sentences", type=Path, required=True)
    p.add_argument("--abstract_cache", type=Path, default=Path("data/cache/pubmed_abstracts.json"))
    p.add_argument("--out_dir", type=Path, default=Path("data/release"))
    args = p.parse_args()

    pubmed = select_pubmed(args.pubmed_csv)
    semmed, source = select_semmed(args.semmed_csv, args.semmed_sentences)
    if pubmed["label"].value_counts().to_dict() != {0: PUBMED_PER_LABEL, 1: PUBMED_PER_LABEL}:
        raise ValueError(f"Unexpected PubMed labels: {pubmed['label'].value_counts().to_dict()}")
    if semmed["label"].value_counts().to_dict() != {0: SEMMED_PER_LABEL, 1: SEMMED_PER_LABEL}:
        raise ValueError(f"Unexpected SemMed labels: {semmed['label'].value_counts().to_dict()}")

    sections = fetch_pubmed_sections(pubmed["pmid"], args.abstract_cache)
    abstracts = {pmid: offsets.abstract_text(s) for pmid, s in sections.items()}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    offsets.pubmed_offsets(pubmed, abstracts).to_csv(args.out_dir / "pubmed_offsets.csv", index=False)
    offsets.semmed_offsets(semmed, source).to_csv(args.out_dir / "semmed_offsets.csv", index=False)
    print(f"Wrote {len(pubmed)} PubMed and {len(semmed)} SemMed rows to {args.out_dir}")


if __name__ == "__main__":
    main()
