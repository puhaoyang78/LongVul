"""Dataset membership, pretrained resources and shared source tokenization."""
import os
from pathlib import Path

from vendor.rgcl.data import load_rows, prime_source_rows
from vendor.rgcl.config import DATASETS as RGCL_DATASETS, SEEDS, SPLITS
from vendor.rgcl.artifacts import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("LONGVUL_DATA", ROOT.parents[1] / "data"))
RESOURCE = Path(os.environ.get("LONGVUL_RESOURCES", ROOT.parents[2] / "resource"))
BASE = RESOURCE / "codebert-base"
UPSTREAM = ROOT / "vendor"
BASELINE_WEIGHTS = ROOT / "checkpoints/main_experiments/upstream"
RGCL = Path(os.environ.get("RGCL_ROOT", ROOT.parent / "RGCL"))
DATASETS = {**RGCL_DATASETS, "megavul": (28760, 3596, 3594)}
PREPARED = ROOT / "checkpoints/datasets"
UNIX_BASE = BASE.with_name("unixcoder-base-nine")


def prepared_root(dataset):
    return PREPARED if dataset == "megavul" else RGCL / "data/prepared"


GROUPS = {
    "overall": (0, float("inf")), "long": (511, float("inf")), "short": (0, 510),
    "511-1020": (511, 1020), "1021-2040": (1021, 2040), "2041+": (2041, float("inf")),
}

def seed_path(path, seed):
    return path if seed == SEEDS[0] else path / f"seed{seed}"


def dataset_rows(dataset, split, *, with_diff=False):
    if dataset == "megavul":
        name = f"{split}.lines.jsonl" if with_diff else f"{split}.jsonl"
        rows = read_jsonl(PREPARED / dataset / name)
        if (len(rows) != DATASETS[dataset][SPLITS.index(split)] or
                len({r["sample_key"] for r in rows}) != len(rows)):
            raise ValueError(f"{dataset}/{split}: incomplete or duplicate membership")
        return [dict(row, idx=i) for i, row in enumerate(rows)]
    if dataset == "primevul_paired" and not with_diff:
        return prime_source_rows(DATA, split)
    rows = load_rows(DATA,prepared_root(dataset),dataset,split,with_diff=with_diff)
    if dataset=="primevul_paired":
        for i in range(0,len(rows),2):
            vulnerable,repaired = rows[i:i+2]
            if vulnerable["target"]!=1 or repaired["target"]!=0 or vulnerable["pair_key"]!=repaired["pair_key"]:
                raise ValueError("PrimeVul pair order differs from the prepared release")
            vulnerable.update(diff_reliable=True,repair_key=repaired["sample_key"])
            repaired.update(diff_reliable=True,repair_key=vulnerable["sample_key"])
    return [dict(row,idx=i) for i,row in enumerate(rows)]


def benchmark_path(tree, dataset, method, seed):
    return ROOT/tree/"main_experiments"/dataset/method/f"seed{seed}"




def tokenized_batches(rows, tokenizer):
    for start in range(0, len(rows), 32):
        batch = rows[start:start+32]
        texts = [row["func"] for row in batch]
        encoding = tokenizer(texts, add_special_tokens=False, return_offsets_mapping=True,
                             return_attention_mask=False, verbose=False)
        yield batch, texts, encoding
