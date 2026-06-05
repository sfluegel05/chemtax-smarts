#!/usr/bin/env python3
"""Convert the local ChEBI dataset into the parquet schema chemtax-smarts reads.

The chemtax-smarts loader expects, per split, a parquet file with columns:

    cid       : int64
    smiles    : string
    chebi_ids : list<uint16>   (the label head is named "chebi")

plus a ``vocabulary.json`` of the form ``{"chebi": ["<class id>", ...]}`` whose
list order is the canonical label order (a label's id is its index here).

Inputs (in ``--data-dir``, default ``data/chebi``):

    classes.txt          one ChEBI class id per line; line order is label order
    splits_chebi248.csv  id,split  (split in {train, validation, test})
    data.pkl             pandas DataFrame with columns:
                           chebi_id : str   (joins to the CSV id)
                           mol      : rdkit.Chem.rdchem.Mol
                           <class id> : bool  (one column per class in classes.txt)

Outputs (written into the same directory):

    vocabulary.json, train.parquet, validation.parquet, test.parquet

Run once before invoking the pipeline:

    python scripts/convert_chebi.py
    cargo run --release -- --dataset chebi --data-dir data/chebi \
        --output-dir artifacts-chebi
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem

# Match the loader: head name, the per-row label column, and the split files.
HEAD_NAME = "chebi"
LABEL_COLUMN = f"{HEAD_NAME}_ids"
SPLIT_FILES = {"train": "train.parquet", "validation": "validation.parquet", "test": "test.parquet"}

# The parquet schema the Rust loader downcasts to. chebi_ids MUST be uint16:
# pandas/pyarrow would otherwise infer int64 and `as UInt16Array` would reject it.
PARQUET_SCHEMA = pa.schema(
    [
        pa.field("cid", pa.int64(), nullable=False),
        pa.field("smiles", pa.string(), nullable=False),
        pa.field(LABEL_COLUMN, pa.list_(pa.field("item", pa.uint16(), nullable=True)), nullable=False),
    ]
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/chebi"),
        help="Directory holding classes.txt, splits_chebi248.csv, data.pkl (default: data/chebi).",
    )
    return parser.parse_args()


def load_labels(classes_path: Path) -> list[str]:
    """Ordered ChEBI class ids; their position is the label id used downstream."""
    labels = [line.strip() for line in classes_path.read_text().splitlines() if line.strip()]
    if len(set(labels)) != len(labels):
        sys.exit(f"{classes_path}: contains duplicate class ids")
    if len(labels) > 65_535:
        sys.exit(f"{classes_path}: {len(labels)} labels exceed the uint16 id range")
    return labels


def load_split_map(splits_path: Path) -> dict[str, str]:
    """Map molecule id (as str) -> split name, validating the split values."""
    splits = pd.read_csv(splits_path)
    unknown = set(splits["split"].unique()) - SPLIT_FILES.keys()
    if unknown:
        sys.exit(f"{splits_path}: unexpected split value(s) {sorted(unknown)}; expected {sorted(SPLIT_FILES)}")
    return {str(row_id): split for row_id, split in zip(splits["id"], splits["split"])}


# Non-tetrahedral chirality classes RDKit emits for octahedral / trigonal-
# bipyramidal / square-planar centres (e.g. [V@OH], [Fe@TB2], [Pt@SP1]). The
# permutation number is optional, so it is not required by the pattern.
_EXOTIC_CHIRALITY = re.compile(r"@(?:OH|TB|SP)")


def unsupported_reason(smiles: str) -> str | None:
    """Why the Rust `smiles-parser` would reject this SMILES, or None if it is fine.

    ChEBI mixes in structures outside the conservative organic SMILES subset the
    pipeline parses: attachment-point wildcards, organometallic dative/hydrogen
    bonds, very large boron clusters (3-digit ring closures), and non-tetrahedral
    metal chirality. None are usable for substructure-SMARTS classification, so
    such rows are dropped here rather than aborting the run mid-sweep. The checks
    run on the canonical SMILES string the parser actually consumes; the
    examples/validate_smiles.rs helper re-checks the output against the real
    parser.
    """
    if "*" in smiles:
        return "wildcard"
    if "->" in smiles or "<-" in smiles:
        return "dative_bond"
    if "~" in smiles:
        return "hydrogen_bond"
    if "%(" in smiles:
        return "three_digit_ring"
    if _EXOTIC_CHIRALITY.search(smiles):
        return "exotic_chirality"
    return None


def build_rows(
    frame: pd.DataFrame,
    labels: list[str],
    split_map: dict[str, str],
) -> tuple[dict[str, dict[str, list]], dict[str, int]]:
    """Group converted rows by split. Returns (per-split columns, skip counts)."""
    missing_cols = [label for label in labels if label not in frame.columns]
    if missing_cols:
        sys.exit(f"data frame is missing {len(missing_cols)} label column(s), e.g. {missing_cols[:5]}")

    # Positional access to the boolean label matrix is far faster than per-cell lookups.
    label_matrix = frame[labels].to_numpy(dtype=bool)
    mols = frame["mol"].tolist()
    chebi_ids = frame["chebi_id"].astype(str).tolist()

    columns = {split: {"cid": [], "smiles": [], LABEL_COLUMN: []} for split in SPLIT_FILES}
    skipped: dict[str, int] = {"no_split": 0, "bad_id": 0, "no_mol": 0, "bad_smiles": 0}
    for position, chebi_id in enumerate(chebi_ids):
        split = split_map.get(chebi_id)
        if split is None:
            skipped["no_split"] += 1
            continue
        try:
            cid = int(chebi_id)
        except ValueError:
            skipped["bad_id"] += 1
            continue
        mol = mols[position]
        if mol is None:
            skipped["no_mol"] += 1
            continue
        try:
            smiles = Chem.MolToSmiles(mol)  # isomeric (stereo preserved) by default
        except Exception:  # noqa: BLE001 - any RDKit failure means we drop the row
            smiles = None
        if not smiles:
            skipped["bad_smiles"] += 1
            continue
        reason = unsupported_reason(smiles)
        if reason is not None:
            skipped[reason] = skipped.get(reason, 0) + 1
            continue
        positive_ids = [index for index, present in enumerate(label_matrix[position]) if present]
        bucket = columns[split]
        bucket["cid"].append(cid)
        bucket["smiles"].append(smiles)
        bucket[LABEL_COLUMN].append(positive_ids)
    return columns, skipped


def write_outputs(data_dir: Path, labels: list[str], columns: dict[str, dict[str, list]]) -> None:
    vocabulary_path = data_dir / "vocabulary.json"
    vocabulary_path.write_text(json.dumps({HEAD_NAME: labels}))
    print(f"wrote {vocabulary_path} ({len(labels)} labels)")

    for split, file_name in SPLIT_FILES.items():
        bucket = columns[split]
        table = pa.table(
            {
                "cid": pa.array(bucket["cid"], type=pa.int64()),
                "smiles": pa.array(bucket["smiles"], type=pa.string()),
                LABEL_COLUMN: pa.array(bucket[LABEL_COLUMN], type=PARQUET_SCHEMA.field(LABEL_COLUMN).type),
            },
            schema=PARQUET_SCHEMA,
        )
        out_path = data_dir / file_name
        pq.write_table(table, out_path, compression="zstd")
        print(f"wrote {out_path} ({table.num_rows} rows)")


def main() -> None:
    args = parse_args()
    data_dir: Path = args.data_dir
    labels = load_labels(data_dir / "classes.txt")
    split_map = load_split_map(data_dir / "splits_chebi248.csv")
    print(f"loading {data_dir / 'data.pkl'} ...")
    frame = pd.read_pickle(data_dir / "data.pkl")
    columns, skipped = build_rows(frame, labels, split_map)
    write_outputs(data_dir, labels, columns)
    total_skipped = sum(skipped.values())
    if total_skipped:
        breakdown = ", ".join(f"{reason}={count}" for reason, count in skipped.items() if count)
        print(f"skipped {total_skipped} row(s): {breakdown}")


if __name__ == "__main__":
    main()
