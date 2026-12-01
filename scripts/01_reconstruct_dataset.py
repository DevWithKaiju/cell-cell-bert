"""Rebuild the annotated corpus from the offset-only release.

    uv run python scripts/01_reconstruct_dataset.py \
        --semmed_sentence_csv /path/to/semmedVER43_R_SENTENCE.csv

PubMed sentences are cut from the abstracts fetched with NCBI E-utilities (set NCBI_API_KEY to go faster);
SemMed sentences are read from your copy of the SemMedDB SENTENCE table (requires a UMLS license).
Every sentence is checked against the released SHA-256; rows that do not match are listed and the script stops.

Inputs:  data/release/{pubmed,semmed}_offsets.csv
Outputs: data/corpus/pubmed.csv (800 rows), data/corpus/semmed.csv (1,500 rows)
"""

import argparse
from pathlib import Path

import pandas as pd

from ccbert.data import offsets
from ccbert.data.sources import fetch_pubmed_sections, read_semmed_sentences


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--release_dir", type=Path, default=Path("data/release"))
    p.add_argument("--semmed_sentence_csv", type=Path, required=True, help="SemMedDB SENTENCE table (CSV)")
    p.add_argument("--semmed_id_col", type=int, default=0, help="Column of SENTENCE_ID (0-based)")
    p.add_argument("--semmed_text_col", type=int, default=5, help="Column of SENTENCE (0-based)")
    p.add_argument("--semmed_has_header", action="store_true")
    p.add_argument("--abstract_cache", type=Path, default=Path("data/cache/pubmed_abstracts.json"))
    p.add_argument("--out_dir", type=Path, default=Path("data/corpus"))
    args = p.parse_args()

    pub_off = pd.read_csv(args.release_dir / "pubmed_offsets.csv")
    sem_off = pd.read_csv(args.release_dir / "semmed_offsets.csv")

    sections = fetch_pubmed_sections(pub_off["pmid"], args.abstract_cache)
    abstracts = {pmid: offsets.abstract_text(s) for pmid, s in sections.items()}
    pubmed = offsets.reconstruct_pubmed(pub_off, abstracts)

    source = read_semmed_sentences(args.semmed_sentence_csv, sem_off["sentence_id"], args.semmed_id_col,
                                   args.semmed_text_col, args.semmed_has_header)
    semmed = offsets.reconstruct_semmed(sem_off, source)

    bad = pd.concat([offsets.check_hashes(pubmed, "PubMed").assign(source="pubmed"),
                     offsets.check_hashes(semmed, "SemMed").assign(source="semmed")])
    if len(bad):
        args.out_dir.mkdir(parents=True, exist_ok=True)
        bad.to_csv(args.out_dir / "mismatched_rows.csv", index=False)
        raise SystemExit(f"{len(bad)} sentences differ from the release (see {args.out_dir / 'mismatched_rows.csv'}). "
                         "A PubMed record may have been revised, or the SemMedDB version/columns differ.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pubmed.drop(columns="sha256").to_csv(args.out_dir / "pubmed.csv", index=False)
    semmed.drop(columns="sha256").to_csv(args.out_dir / "semmed.csv", index=False)
    print(f"Wrote {args.out_dir / 'pubmed.csv'} ({len(pubmed)} rows) and {args.out_dir / 'semmed.csv'} ({len(semmed)} rows)")


if __name__ == "__main__":
    main()
