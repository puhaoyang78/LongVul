"""Fixed RGCL membership and CodeBERT length strata for the main experiments."""
import argparse
import csv
import gzip
from statistics import mean, stdev

import numpy as np

from benchmark.data import (BASE, DATASETS, GROUPS, ROOT, SEEDS, benchmark_path,
                           dataset_rows, seed_path)
from vendor.rgcl.artifacts import read_json, write_json
from vendor.rgcl.config import SPLITS
from vendor.rgcl.metrics import metrics, paired_metrics
from transformers import AutoTokenizer

RESULTS = ROOT/"results"/"main_experiments"
BASELINES = ("sea","modernbert","leancode","stagedvulbert","vulnscout","xlnetvd")
METHODS = ("repair_guided_attention", *BASELINES)
REUSE_PRIME = ("sea","stagedvulbert","vulnscout")
FIELDS = ("mcc","f1","precision","recall","auc","auprc","p_c","pair_ranking_accuracy")


def profile(dataset):
    tokenizer = AutoTokenizer.from_pretrained(BASE,local_files_only=True,use_fast=True)
    output, members = {}, {}
    for split in SPLITS:
        rows = dataset_rows(dataset,split,with_diff=True)
        lengths = []
        for i in range(0,len(rows),48):
            lengths.extend(tokenizer([r["func"] for r in rows[i:i+48]],add_special_tokens=False,
                           return_attention_mask=False,return_length=True,verbose=False)["length"])
        members[split] = [dict(sample_key=r["sample_key"],target=r["target"],codebert_bpe=n)
                          for r,n in zip(rows,lengths,strict=True)]
        valid_pairs = reliable_pairs(rows)
        stats = {}
        for name,(lo,hi) in GROUPS.items():
            subset = [r for r,n in zip(rows,lengths,strict=True) if lo<=n<=hi]
            stats[name] = counts(subset)
            stats[name]["reliable_pairs"] = sum(lo<=max(lengths[a],lengths[b])<=hi for a,b in valid_pairs)
        output[split] = dict(groups=stats,max_codebert_bpe=max(lengths),
                             quantiles_codebert_bpe=dict(zip(("p25","p50","p75","p90","p95","p99"),
                             np.quantile(lengths,[.25,.5,.75,.9,.95,.99]).tolist(),strict=True)))
    write_json(RESULTS/dataset/"membership_lengths.json",members)
    write_json(RESULTS/dataset/"profile.json",output)
    return output


def counts(rows):
    pos = sum(r["target"] for r in rows)
    supervised = sum(r.get("diff_reliable",False) for r in rows)
    return dict(samples=len(rows),positive=pos,negative=len(rows)-pos,repair_annotated=supervised,
                positive_fraction=pos/len(rows) if rows else None,
                repair_fraction=supervised/len(rows) if rows else None)


def reliable_pairs(rows):
    by_key = {r["sample_key"]:i for i,r in enumerate(rows)}
    pairs = []
    for i,row in enumerate(rows):
        if row["target"]!=1 or not row.get("diff_reliable",False):
            continue
        if row.get("repair_key") is None and row["sample_key"].startswith("megavul:"):
            # MegaVul's after-version is annotation material, not a classification member.
            continue
        mate = by_key.get(row.get("repair_key"))
        if mate is None or rows[mate]["target"]!=0:
            raise ValueError(f"{row['sample_key']}: missing or invalid reliable counterpart")
        pairs.append((i,mate))
    return pairs


def outcomes(rows, lengths, scores):
    pairs = reliable_pairs(rows)
    output = {}
    for name,(lo,hi) in GROUPS.items():
        members = [i for i,n in enumerate(lengths) if lo<=n<=hi]
        cohort = [(a,b) for a,b in pairs if lo<=max(lengths[a],lengths[b])<=hi]
        flat = [i for pair in cohort for i in pair]
        pair_rows = [dict(rows[i],pair_key=str(j//2)) for j,i in enumerate(flat)]
        result = (metrics([rows[i]["target"] for i in members],[scores[i] for i in members])
                  if members else dict.fromkeys(FIELDS))
        paired = (paired_metrics(pair_rows,[scores[i] for i in flat]) if cohort else
                  dict(p_c=None,pair_ranking_accuracy=None,pairs=0))
        output[name] = dict(result,pairs=paired,**counts([rows[i] for i in members]))
    return output


def read_scores(path, rows):
    with gzip.open(path,"rt") as stream:
        saved = list(csv.DictReader(stream))
    for row,record in zip(rows,saved,strict=True):
        if row["sample_key"]!=record["sample_key"] or row["target"]!=int(record["target"]):
            raise ValueError(f"{path}: sample identity or label differs from RGCL")
        if int(record["prediction"])!=int(float(record["probability"])>.5):
            raise ValueError(f"{path}: classification threshold differs")
    return saved


def write_scores(path, records):
    with gzip.open(path,"wt",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def area(dataset,method,seed):
    if dataset=="primevul_paired" and method in REUSE_PRIME:
        return seed_path(ROOT/"results"/method,seed)
    return benchmark_path("results",dataset,method,seed)


def run_cost(method,result,saved,root):
    test = result["split"]["test"]
    train = result["training_seconds"]
    train_peak = result["peak_train_allocated_bytes"]
    preparation = result.get("preparation_seconds",{}).get("test",0.)
    if method=="vulnscout":
        features = result["feature_extraction"]
        train += sum(r["seconds"] for r in features.values())
        train_peak = max(train_peak,*(r["peak_allocated_bytes"] for r in features.values()))
    if method=="leancode":
        teacher = read_json(root/"teacher"/"epochs.json")
        train_peak = max(train_peak,*(r["peak_allocated_bytes"] for r in teacher))
    positions = sum(int(r["encoded_positions"]) for r in saved) if "encoded_positions" in saved[0] else None
    coverage = result.get("coverage",{}).get("test",{}) or test.get("coverage",{})
    windows = coverage.get("plm_windows")
    if method == "repair_guided_attention":
        windows = sum(int(r["windows"]) for r in saved)
        coverage = dict(plm_windows=windows,source_bpe=sum(int(r["source_bpe"]) for r in saved))
    if method=="sea":
        from vendor.window_inputs import SEA_LENGTH, SEA_STEP, SEA_WIDTH
        from two_stage_utils import sliding_window
        positions = 0
        for row in saved:
            n = int(row["original_bpe"])
            pieces = [len(piece)+2 for _,piece in sliding_window(range(n),SEA_WIDTH,SEA_STEP)]
            positions += 2*(min(n,SEA_LENGTH-2)+2)+(sum(pieces) if len(pieces)>1 else 0)
    if method=="vulnscout":
        from vendor.window_inputs import SCOUT_OVERLAP
        positions = sum(int(r["original_bpe"])+(int(r["plm_windows"])-1)*SCOUT_OVERLAP+2*int(r["plm_windows"])
                        for r in saved)
    if method=="stagedvulbert":
        windows = sum(int(r["segments"]) for r in saved)
        positions = sum(int(r["covered_bpe"])+int(r["segments"]) for r in saved)
    return dict(training_seconds=train,test_seconds=test["inference_seconds"]+preparation,
                train_peak_bytes=train_peak,test_peak_bytes=test["peak_allocated_bytes"],
                encoded_positions=positions,encoding_windows=windows,
                coverage=coverage)


def aggregate(values):
    if any(x is None for x in values):
        return dict(values=values,mean=None,sample_std=None)
    return dict(values=values,mean=mean(values),sample_std=stdev(values) if len(values)>1 else None)


def write_tables(datasets, directory):
    effect, length, costs = [], [], []
    for dataset,methods in datasets.items():
        for method,record in methods.items():
            first = next(iter(record["seeds"].values()))["groups"]
            for group,values in record["groups"].items():
                cohort = first[group]
                row = dict(dataset=dataset,method=method,group=group,samples=cohort["samples"],
                           positive=cohort["positive"],negative=cohort["negative"],
                           reliable_pairs=cohort["pairs"]["pairs"])
                row.update({f"{key}_{stat}":values[key][stat] for key in FIELDS for stat in ("mean","sample_std")})
                (effect if group=="overall" else length).append(row)
            costs.append(dict(dataset=dataset,method=method,**{f"{key}_{stat}":value[stat]
                         for key,value in record["cost"].items() for stat in ("mean","sample_std")}))
    for name,rows in (("rq1",effect),("rq2",length),("cost",costs)):
        with (directory/f"{name}.csv").open("w",newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def summarize(dataset, methods, seeds):
    directory = RESULTS / dataset / "comparison"
    directory.mkdir(parents=True, exist_ok=True)
    output = {}
    rows = dataset_rows(dataset,"test",with_diff=True)
    valid = dataset_rows(dataset,"valid")
    key_rows = read_json(RESULTS/dataset/"membership_lengths.json")["test"]
    for row,member in zip(rows,key_rows,strict=True):
        if (row["sample_key"],row["target"])!=(member["sample_key"],member["target"]):
            raise ValueError(f"{dataset}: independently recorded CodeBERT members differ")
    lengths = [r["codebert_bpe"] for r in key_rows]
    output[dataset] = {}
    for method in methods:
        runs = {}
        for seed in seeds:
            root = area(dataset,method,seed)
            if not (root/"metrics.json").exists():
                raise FileNotFoundError(f"Missing requested run: {root}")
            result = read_json(root/"metrics.json")
            history = read_json(root/"epochs.json")
            selected = max(history,key=lambda r:r["validation"]["mcc"])
            if result["selected_epoch"]!=selected["epoch"]:
                raise ValueError(f"{root}: checkpoint was not selected by Valid MCC")
            valid_scores = read_scores(root/"valid.csv.gz",valid)
            valid_mcc = metrics([r["target"] for r in valid],[float(r["probability"]) for r in valid_scores])["mcc"]
            if valid_mcc!=selected["validation"]["mcc"]:
                raise ValueError(f"{root}: saved Valid scores do not reproduce selected MCC")
            saved = read_scores(root/"test.csv.gz",rows)
            groups = outcomes(rows,lengths,[float(r["probability"]) for r in saved])
            runs[str(seed)] = dict(groups=groups,cost=run_cost(method,result,saved,root),
                                   path=str(root.relative_to(ROOT)))
        if runs:
            selected = list(runs.values())
            across = {g:{f:aggregate([r["groups"][g]["pairs"][f] if f in ("p_c","pair_ranking_accuracy")
                          else r["groups"][g][f] for r in selected])
                          for f in FIELDS} for g in GROUPS}
            costs = {k:aggregate([r["cost"][k] for r in selected]) for k in selected[0]["cost"] if k!="coverage"}
            output[dataset][method] = dict(seeds=runs,groups=across,cost=costs)
    write_json(directory / "summary.json", output)
    write_tables(output, directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("profile", "summarize"))
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    if args.stage == "profile":
        print(profile(args.dataset)["test"]["groups"])
    else:
        summarize(args.dataset, args.methods, args.seeds)
