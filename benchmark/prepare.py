"""Build the paper's independent function-classification splits from the native releases."""
import argparse
from collections import Counter
from pathlib import Path
import random

import ijson

from benchmark.data import DATA, DATASETS, PREPARED, prepared_root
from vendor.rgcl.artifacts import write_json, write_jsonl
from vendor.rgcl.config import SPLITS
from vendor.rgcl.data import modified_lines, prepare, split_rgcl_groups


def megavul_members(records):
    rows, repairs = [], {}
    for i, record in enumerate(records, 1):
        label = record["is_vul"]
        if type(label) is not bool:
            raise ValueError(f"MegaVul row {i} has a non-boolean native label")
        code = record["func_before"] if label else record["func"]
        if not isinstance(code, str) or not code.strip():
            raise ValueError(f"MegaVul row {i} has empty source")
        key = f"megavul:{i}"
        rows.append(dict(sample_key=key, pair_key=key, target=int(label), func=code,
                         project=record["repo_name"], commit_id=record["commit_hash"],
                         cves=[record["cve_id"]] if record["cve_id"] else [],
                         file_name=record["file_path"], func_name=record["func_name"], source_row=i,
                         normal_kind="vulnerable" if label else "ordinary", repair_key=None))
        after = record["func"]
        if label and isinstance(after, str) and after.strip() and after != code:
            repairs[key] = after
    return rows, repairs


def balanced_members(rows, seed=42):
    selected = set()
    for split in SPLITS:
        positive = [i for i,r in enumerate(rows) if r["split"] == split and r["target"] == 1]
        negative = [i for i,r in enumerate(rows) if r["split"] == split and r["target"] == 0]
        if not positive or len(negative) < len(positive):
            raise ValueError(f"{split}: insufficient native examples for balanced sampling")
        selected.update(positive)
        selected.update(random.Random(seed).sample(negative, len(positive)))
    return [r for i,r in enumerate(rows) if i in selected]


def prepare_megavul(raw, destination):
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"Refusing to overwrite the prepared split at {destination}")
    with Path(raw).open("rb") as stream:
        rows, repairs = megavul_members(ijson.items(stream, "item"))
    native_counts = Counter(r["target"] for r in rows)
    grouping = split_rgcl_groups(rows, repairs)
    rows = balanced_members(rows)
    sizes = tuple(sum(r["split"] == split for r in rows) for split in SPLITS)
    if sizes != DATASETS["megavul"]:
        raise ValueError(f"MegaVul membership {sizes} differs from the benchmark release")
    for split in SPLITS:
        members = [r for r in rows if r["split"] == split]
        write_jsonl(destination / f"{split}.jsonl", members)
        annotated = []
        for row in members:
            after = repairs.get(row["sample_key"])
            annotated.append(dict(row, diff_reliable=after is not None,
                                  lines_ground_truth=modified_lines(row["func"], after) if after is not None else []))
        write_jsonl(destination / f"{split}.lines.jsonl", annotated)
    write_json(destination / "statistics.json", dict(native_class_counts=native_counts, split_protocol=grouping,
               split_sizes=dict(zip(SPLITS, sizes, strict=True)), classification_positive_weight=1.,
               negative_sampling="All positives and equal native negatives sampled within each split, seed 42"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    args = parser.parse_args()
    if args.dataset == "megavul":
        prepare_megavul(DATA / "megavul/megavul.json", PREPARED / args.dataset)
    else:
        prepare(DATA, prepared_root(args.dataset), args.dataset)
