"""Prepare the paper splits and load aligned classification and repair records."""

from collections import Counter, defaultdict
from difflib import Differ
import math
from pathlib import Path
import random

import ijson

from .artifacts import read_json, read_jsonl, write_json, write_jsonl
from .config import DATASETS, SPLITS

SECVUL_FILE = Path("SecVulEval/data/train-00000-of-00001.parquet")


def modified_lines(source, counterpart):
    """Return direct edits on one side of bidirectional edit extraction."""
    position, result = 0, []
    for line in Differ().compare(source.splitlines(keepends=True), counterpart.splitlines(keepends=True)):
        if line.startswith("- ") and line[2:].strip():
            result.append(position)
        if line.startswith(("- ", "  ")):
            position += 1
    return result


def prime_file(root, split):
    return Path(root) / "PrimeVul_original" / f"primevul_{split}_paired.jsonl"


def read_secvuleval(root, columns=None):
    import pyarrow.parquet as pq

    return pq.read_table(Path(root) / SECVUL_FILE, columns=columns).to_pylist()


def prime_source_rows(root, split):
    raw = read_jsonl(prime_file(root, split))
    count = DATASETS["primevul_paired"][SPLITS.index(split)]
    if len(raw) != count or [row["target"] for row in raw] != [1, 0] * (count // 2):
        raise ValueError(f"{split}: use the original PrimeVul paired release")
    prefix = f"primevul_paired:{split}:"
    for i, row in enumerate(raw):
        if not isinstance(row["func"], str) or not row["func"].strip():
            raise ValueError(f"{split}:{i + 1}: empty function")
        row.update(sample_key=prefix + str(i + 1), pair_key=prefix + str(i // 2), source_row=i + 1)
    return raw


def prepare_primevul(root):
    splits = {}
    for split in SPLITS:
        raw = prime_source_rows(root, split)
        out = []
        for i, row in enumerate(raw):
            index = {k: row.get(k) for k in
                     ("sample_key", "pair_key", "target", "idx", "source_row", "project", "commit_id")}
            index["lines_ground_truth"] = modified_lines(row["func"], raw[i ^ 1]["func"])
            out.append(index)
        splits[split] = out
    return splits


def secvuleval_members(root):
    native = read_secvuleval(root, ["idx", "fixed_func_idx", "is_vulnerable", "project_url",
        "filepath", "func_name", "commit_id", "func_body", "cve_list"])
    by_id = {r["idx"]: r for r in native}
    if len(by_id) != len(native):
        raise ValueError("SecVulEval idx must be unique")
    reliable, reverse = {}, defaultdict(list)
    for row in native:
        if type(row["is_vulnerable"]) is not bool:
            raise ValueError("SecVulEval requires native boolean labels")
        if not row["is_vulnerable"]:
            continue
        fixed = row["fixed_func_idx"]
        other = by_id.get(int(fixed)) if fixed is not None and math.isfinite(fixed) and fixed == int(fixed) else None
        if (other is not None and not other["is_vulnerable"]
            and all(row[k] == other[k] for k in ("project_url", "filepath", "func_name", "commit_id"))
            and row["func_body"] != other["func_body"]):
            reliable[row["idx"]] = other["idx"]
            reverse[other["idx"]].append(row["idx"])
    rows, counterparts = [], {}
    for row in native:
        idx = row["idx"]
        target = int(row["is_vulnerable"])
        partner = reliable.get(idx)
        if partner is None and idx in reverse:
            candidates = reverse[idx]
            if len(candidates) == 1 or len({
                tuple(modified_lines(row["func_body"], by_id[i]["func_body"])) for i in candidates
            }) == 1:
                partner = candidates[0]
        key = f"secvuleval:{idx}"
        code = row["func_body"]
        if not isinstance(code, str) or not code.strip():
            raise ValueError(f"{key}: empty function")
        if not row["filepath"].endswith((".c", ".h", ".C", ".cc", ".cpp", ".cxx",
                                          ".hh", ".hpp", ".hxx", ".c++")):
            raise ValueError(f"{key}: unexpected language")
        rows.append(dict(sample_key=key, pair_key=key, target=target, func=code,
            project=row["project_url"], commit_id=row["commit_id"],
            cves=sorted(set(row["cve_list"] or [])), file_name=row["filepath"],
            func_name=row["func_name"], source_row=idx,
            normal_kind="vulnerable" if target else "repaired" if idx in reverse else "ordinary",
            repair_key=None if partner is None else f"secvuleval:{partner}"))
        if partner is not None:
            counterparts[key] = by_id[partner]["func_body"]
    return rows, counterparts


def split_rgcl_groups(rows, counterparts, seed=42):
    """80/10/10 class targets; connected CVE/commit/repair/duplicate groups."""
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    import hashlib
    index, keys, duplicate_codes = {}, {r["sample_key"]: i for i, r in enumerate(rows)}, Counter()
    for i, r in enumerate(rows):
        values = [("cve", c.upper()) for c in r["cves"] if c]
        if r["commit_id"]:
            values.append(("commit", r["commit_id"]))
        for code in (r["func"], counterparts.get(r["sample_key"])):
            if code is not None:
                digest = hashlib.sha256(" ".join(code.split()).encode()).digest()
                values.append(("code", digest))
        duplicate_codes[hashlib.sha256(" ".join(r["func"].split()).encode()).digest()] += 1
        for value in values:
            if value in index:
                union(i, index[value])
            else:
                index[value] = i
        if r["repair_key"] in keys:
            union(i, keys[r["repair_key"]])
    groups = {}
    for i in range(len(rows)):
        groups.setdefault(find(i), []).append(i)
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda k: -len(groups[k]))
    total = Counter(r["target"] for r in rows)
    targets = {s: {y: total[y] * fraction for y in (0, 1)} for s, fraction in zip(SPLITS, (.8, .1, .1))}
    counts = {s: Counter() for s in SPLITS}
    for key in order:
        labels = Counter(rows[i]["target"] for i in groups[key])
        cost = lambda s: sum(((counts[s][y] + labels[y] - targets[s][y]) ** 2 -
                              (counts[s][y] - targets[s][y]) ** 2) / max(1, targets[s][y]) for y in (0, 1))
        split = min(SPLITS, key=cost)
        counts[split].update(labels)
        for i in groups[key]:
            rows[i].update(split=split, group_key=f"group:{key}")
    if any(not counts[s][0] or not counts[s][1] for s in SPLITS):
        raise ValueError("connected groups cannot provide both labels in every split")
    # Recheck every grouping key; no CVE, commit, counterpart or duplicate may cross.
    for i, r in enumerate(rows):
        assert rows[find(i)]["split"] == r["split"]
        if r["repair_key"] in keys:
            assert r["split"] == rows[keys[r["repair_key"]]]["split"]
    return dict(seed=seed, target_ratios=[.8, .1, .1], groups=len(groups),
        largest_groups=sorted((len(g) for g in groups.values()), reverse=True)[:10],
        grouping="transitive union of CVE, fix commit, repair link and whitespace-normalized source (including counterparts)",
        cross_split_group_overlap=0, members_removed=0,
        duplicate_code_groups=sum(n > 1 for n in duplicate_codes.values()))



def prepare_secvuleval(root):
    rows, counterparts = secvuleval_members(root)
    split_rgcl_groups(rows, counterparts, seed=42)
    splits = {split: [] for split in SPLITS}
    for row in rows:
        other = counterparts.get(row["sample_key"])
        index = {key: value for key, value in row.items() if key != "func"}
        index.update(diff_reliable=other is not None,
                     lines_ground_truth=modified_lines(row["func"], other) if other is not None else [])
        splits[index["split"]].append(index)
    return splits


def prepare(data_dir, prepared_dir, dataset):
    splits = prepare_primevul(data_dir) if dataset == "primevul_paired" else prepare_secvuleval(data_dir)
    expected = DATASETS[dataset]
    if tuple(len(rows) for rows in splits.values()) != expected:
        raise ValueError(f"{dataset}: split sizes differ from the paper's release {expected}")
    dest = Path(prepared_dir) / dataset
    if any((dest / f"{split}{suffix}.jsonl").exists()
           for split in SPLITS for suffix in ("", ".edits")):
        raise FileExistsError(f"{dest}: choose a new prepared directory")
    counts = {split: dict(Counter(r["target"] for r in rows)) for split, rows in splits.items()}
    edit_fields = {"lines_ground_truth", "diff_reliable"}
    for split, rows in splits.items():
        # Inference reads membership only. Training and post-hoc analyses join edits by key.
        write_jsonl(dest / f"{split}.jsonl",
                    [{k: v for k, v in row.items() if k not in edit_fields} for row in rows])
        write_jsonl(dest / f"{split}.edits.jsonl",
                    [{k: v for k, v in row.items() if k in edit_fields | {"sample_key"}} for row in rows])
    result = dict(dataset=dataset, counts=counts,
                  classification_positive_weight=counts["train"][0] / counts["train"][1])
    write_json(dest / "statistics.json", result)
    return result


def load_rows(data_dir, prepared_dir, dataset, split, *, with_diff=False):
    """Resolve prepared indices against the original release without storing source copies."""
    rows = read_jsonl(Path(prepared_dir) / dataset / f"{split}.jsonl")
    if len(rows) != DATASETS[dataset][SPLITS.index(split)] or len({r["sample_key"] for r in rows}) != len(rows):
        raise ValueError(f"{dataset}/{split}: incomplete or duplicate membership")
    if dataset == "primevul_paired":
        raw = read_jsonl(prime_file(data_dir, split))
        if len(raw) != len(rows):
            raise ValueError("Wrong PrimeVul release")
        for row, source in zip(rows, raw):
            if (row["idx"], row["target"]) != (source["idx"], source["target"]):
                raise ValueError(f"{row['sample_key']}: original member differs")
            row["func"] = source["func"]
    elif dataset == "secvuleval":
        raw = {r["idx"]: r for r in read_secvuleval(data_dir, ["idx", "is_vulnerable", "commit_id", "func_body"])}
        for row in rows:
            source = raw[row["source_row"]]
            if row["target"] != int(source["is_vulnerable"]) or row["commit_id"] != source["commit_id"]:
                raise ValueError(f"{row['sample_key']}: original member differs")
            row["func"] = source["func_body"]
    if with_diff:
        edits = read_jsonl(Path(prepared_dir) / dataset / f"{split}.edits.jsonl")
        for row, annotation in zip(rows, edits, strict=True):
            if annotation["sample_key"] != row["sample_key"]:
                raise ValueError(f"{dataset}/{split}: edit annotations differ from membership")
            row.update(annotation)
    return rows


def class_weight(prepared_dir, dataset):
    return read_json(Path(prepared_dir) / dataset / "statistics.json")["classification_positive_weight"]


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


def prepare_dataset(data_dir, dataset):
    if dataset == "megavul":
        prepare_megavul(data_dir / "megavul/megavul.json", data_dir / "prepared" / dataset)
    else:
        return prepare(data_dir, data_dir / "prepared", dataset)


def dataset_rows(data_dir, dataset, split, *, with_diff=False):
    prepared = data_dir / "prepared"
    if dataset == "megavul":
        name = f"{split}.lines.jsonl" if with_diff else f"{split}.jsonl"
        rows = read_jsonl(prepared / dataset / name)
        if (len(rows) != DATASETS[dataset][SPLITS.index(split)] or
                len({r["sample_key"] for r in rows}) != len(rows)):
            raise ValueError(f"{dataset}/{split}: incomplete or duplicate membership")
        return rows
    if dataset == "primevul_paired" and not with_diff:
        return prime_source_rows(data_dir, split)
    rows = load_rows(data_dir, prepared, dataset, split, with_diff=with_diff)
    if dataset == "primevul_paired":
        for i in range(0, len(rows), 2):
            vulnerable, repaired = rows[i:i+2]
            if (vulnerable["target"] != 1 or repaired["target"] != 0 or
                    vulnerable["pair_key"] != repaired["pair_key"]):
                raise ValueError("PrimeVul pair order differs from the prepared release")
            vulnerable.update(diff_reliable=True, repair_key=repaired["sample_key"])
            repaired.update(diff_reliable=True, repair_key=vulnerable["sample_key"])
    return rows
