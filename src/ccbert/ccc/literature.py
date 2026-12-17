"""Literature side of the CCC comparison: abstract selection, cell pairs and their mapping to the scRNA-seq cell types.

Input: every PubMed sentence with two or more cell mentions linked to the Cell Ontology, one row per cell pair
(``pmid``, ``sent_id``, ``ID_A``, ``ID_B``, ``Selected_Term_A/B``, ``replaced_sentence`` with ``[CELL0]`` / ``[CELL1]``),
and the title + abstract of every abstract of this pool: ``data/cell_pairs/cell_pairs.csv`` and
``data/cell_pairs/abstracts.csv.gz``, rebuilt from the Hugging Face release by
``scripts/01_reconstruct_dataset.py --ccc``.

The abstracts are selected among the abstracts of the pool only. This gives the same cell pairs as searching all of
PubMed, because an abstract outside the pool has no cell pair.

Abstracts are selected by words in the title + abstract (case-insensitive unless noted):
    ccl4   "CCl4" / "CCl(4)" / "CCl 4" (case-sensitive) or "carbon tetrachloride"; and a liver word; and a mouse word
    liver  a liver word (liver / hepat* / Kupffer) and a mouse word (mouse / mice / murine)
    brain  a brain word (brain / cerebr* / hippocamp* / cortex / cortical / striat* / cerebell* / microglia* /
           astrocyt*) and a mouse word
    brain_lps   the brain selection and "lipopolysaccharide" (or the abbreviation "LPS", case-sensitive)
    brain_mcao  the brain selection and "middle cerebral artery occlusion" / "ischemic stroke" / "ischaemic stroke"
                (or the abbreviation "MCAO", case-sensitive)
Each mention is mapped to the most specific cell type of the dataset among its Cell Ontology ancestors (is_a); a few
mentions are mapped by hand (``MANUAL``). Pairs whose two cells map to the same type, or a cell to no type, are dropped.
For ``brain_lps`` and ``brain_mcao`` the mentions are mapped to a wider set of cell types (``scrna.MAP_TYPES``) and
only the pairs between cell types of the dataset are kept.

@Author: Mei Yoshikawa
"""

import re
import urllib.request
from collections import defaultdict
from pathlib import Path

import pandas as pd

KEYS = ["pmid", "sent_id", "ID_A", "ID_B"]
# Cell Ontology release used in the paper
CL_OBO_URL = "http://purl.obolibrary.org/obo/cl/releases/2026-11-13/cl-basic.obo"

I = re.IGNORECASE
PATTERNS = {
    "ccl4": [re.compile(r"\bCCl\s?\(?4\)?"), re.compile(r"\bcarbon\s+tetrachloride\b", I)],
    "liver": [re.compile(r"\b(liver|hepat\w*|kupffer)", I)],
    "brain": [re.compile(r"\b(brain|cerebr\w*|hippocamp\w*|cortex|cortical|striat\w*|cerebell\w*|microglia\w*|"
                         r"astrocyt\w*)", I)],
    "mouse": [re.compile(r"\b(mouse|mice|murine)\b", I)],
    "lps": [re.compile(r"\blipopolysaccharide\b", I), re.compile(r"\bLPS\b")],
    "stroke": [re.compile(r"\b(middle cerebral artery occlusion|ischemic stroke|ischaemic stroke)\b", I),
               re.compile(r"\bMCAO\b")],
}
SUBSETS = {"ccl4": ["ccl4", "liver", "mouse"], "liver": ["liver", "mouse"], "brain": ["brain", "mouse"],
           "brain_lps": ["brain", "mouse", "lps"], "brain_mcao": ["brain", "mouse", "stroke"]}
# Mentions mapped by hand: in the liver, "endothelial cell" is the sinusoidal endothelium; in the brain, "pericyte"
# is the brain pericyte
MANUAL = {"ccl4": {"CL:0000115": "CL:1000398"}, "liver": {"CL:0000115": "CL:1000398"},
          "brain": {"CL:0000669": "CL:2000043"}, "brain_lps": {"CL:0000669": "CL:2000043"},
          "brain_mcao": {"CL:0000669": "CL:2000043"}}


def _flags_of(text: str) -> dict:
    return {k: any(p.search(text) for p in ps) for k, ps in PATTERNS.items()}


def read_pairs(cell_pairs_dir: Path, pmids: set | None = None) -> pd.DataFrame:
    """Rows of the rebuilt ``cell_pairs.csv`` (all, or those of ``pmids``)."""
    df = pd.read_csv(cell_pairs_dir / "cell_pairs.csv")
    if pmids is not None:
        df = df[df["pmid"].astype(int).isin(pmids)].reset_index(drop=True)
    if df.duplicated(KEYS).any():
        raise ValueError("Duplicated (pmid, sent_id, ID_A, ID_B) rows")
    if not (df["replaced_sentence"].str.contains(r"\[CELL0\]")
            & df["replaced_sentence"].str.contains(r"\[CELL1\]")).all():
        raise ValueError("Some sentences lack [CELL0] or [CELL1]")
    return df


def abstract_flags(cell_pairs_dir: Path) -> pd.DataFrame:
    """Word flags (one column per key of ``PATTERNS``) of every pool abstract, from the rebuilt ``abstracts.csv.gz``."""
    ab = pd.read_csv(cell_pairs_dir / "abstracts.csv.gz", keep_default_na=False)
    rows = [dict(pmid=int(p), **_flags_of(f"{t} {a}")) for p, t, a in zip(ab["pmid"], ab["title"], ab["abstract"])]
    return pd.DataFrame(rows).sort_values("pmid").reset_index(drop=True)


def select_pmids(flags: pd.DataFrame, dataset: str) -> set:
    m = flags[SUBSETS[dataset]].all(axis=1)
    return set(flags.loc[m, "pmid"].astype(int))


# ---------------------------------------------------------------- Cell Ontology
def load_isa(path: Path) -> dict:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(CL_OBO_URL, str(path) + ".part")
        Path(str(path) + ".part").replace(path)
    parents, cur = defaultdict(set), None
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line.startswith("["):
            cur = None
        elif line.startswith("id: CL:"):
            cur = line[4:]
        elif cur and line.startswith("is_a: CL:"):
            parents[cur].add(line.split()[1])
    if len(parents) < 2000:
        raise ValueError(f"Unexpected Cell Ontology: {len(parents)} terms")
    return parents


def ancestors(cl: str, parents: dict) -> set:
    seen, stack = set(), [cl]
    while stack:
        for p in parents.get(stack.pop(), ()):
            if p not in seen:
                seen.add(p)
                stack.append(p)
    return seen


def build_map(ids, targets, parents, manual: dict) -> dict:
    """CL ID -> CL ID of the dataset cell type (None if no ancestor is a dataset cell type)."""
    out = {}
    for cl in ids:
        if cl in manual:
            out[cl] = manual[cl]
            continue
        anc = ancestors(cl, parents) | {cl}
        hits = [t for t in targets if t in anc]
        # the most specific cell type: not an ancestor of another hit
        hits = [t for t in hits if not any(t in ancestors(h, parents) for h in hits if h != t)]
        if len(hits) > 1:
            raise ValueError(f"{cl} maps to several cell types: {hits}")
        out[cl] = hits[0] if hits else None
    return out


def cell_pairs(df: pd.DataFrame, ref: pd.DataFrame, parents: dict, manual: dict, map_types: dict | None = None):
    """Cell pairs between two different cell types of the dataset, and the mention -> cell type table.

    ``map_types`` (cell type -> Cell Ontology ID): the cell types the mentions are mapped to, if wider than the cell
    types of the reference; the pairs are kept only between cell types of the reference."""
    ref_types = set(ref["a"]) | set(ref["b"])
    if map_types is None:
        name_of = dict(zip(ref["cl_a"], ref["a"])) | dict(zip(ref["cl_b"], ref["b"]))
    else:
        name_of = {cl: name for name, cl in map_types.items()}
        if len(name_of) != len(map_types) or not ref_types <= set(map_types):
            raise ValueError("map_types must list each cell type of the reference once")
    ids = sorted(set(df["ID_A"]) | set(df["ID_B"]))
    cmap = build_map(ids, sorted(name_of), parents, manual)
    terms = pd.concat([df[["ID_A", "Selected_Term_A"]].set_axis(["id", "term"], axis=1),
                       df[["ID_B", "Selected_Term_B"]].set_axis(["id", "term"], axis=1)])
    cm = terms.groupby("id").agg(n=("term", "size"), term=("term", lambda s: s.str.lower().mode()[0])).reset_index()
    cm["cell_type"] = cm["id"].map(lambda c: name_of.get(cmap[c]) if cmap[c] else "(excluded)")
    df = df.copy()
    df["type_A"] = df["ID_A"].map(lambda c: name_of[cmap[c]] if cmap[c] else None)
    df["type_B"] = df["ID_B"].map(lambda c: name_of[cmap[c]] if cmap[c] else None)
    use = df.dropna(subset=["type_A", "type_B"])
    use = use[(use["type_A"] != use["type_B"]) & use["type_A"].isin(ref_types) & use["type_B"].isin(ref_types)]
    return use.reset_index(drop=True), cm.sort_values("n", ascending=False)
