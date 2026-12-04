"""Fixed RGCL membership and CodeBERT length strata for the main experiments."""
import argparse
import csv
import gzip
from collections import Counter
from itertools import accumulate
from statistics import mean, stdev

import numpy as np
from scipy.stats import spearmanr

from benchmark.data import (BASE, DATASETS, GROUPS, ROOT, SEEDS, UNIX_BASE, benchmark_path,
                           dataset_rows, seed_path, tokenized_batches)
from diagnostics.motivation import length, line_spans, visibility
from vendor.LongVul.model import ABLATIONS, ABLATION_DATASETS, METHOD
from vendor.rgcl.artifacts import read_json, write_json
from vendor.rgcl.config import SPLITS
from vendor.rgcl.metrics import metrics, paired_metrics
from transformers import AutoTokenizer

RESULTS = ROOT/"results"/"main_experiments"
BASELINES = ("sea","modernbert","leancode","stagedvulbert","vulnscout","xlnetvd")
METHODS = (METHOD, *BASELINES)
ABLATION_METHODS = (METHOD, *(f"{METHOD}_{ablation}" for ablation in ABLATIONS))
REUSE_PRIME = ("sea","stagedvulbert","vulnscout")
FIELDS = ("mcc","f1","precision","recall","auc","auprc","p_c","pair_ranking_accuracy")
REPAIR_GROUPS = {"complete": "Fully Retained", "partial": "Partially Retained", "omitted": "Fully Truncated"}
REPAIR_METRICS = (*FIELDS[:4], "fnr", *FIELDS[4:6])
CONFUSION = ("tp", "tn", "fp", "fn")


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


def pair_outcomes(rows, scores, pairs):
    if not pairs:
        return dict(p_c=None, pair_ranking_accuracy=None, pairs=0)
    flat = [i for pair in pairs for i in pair]
    paired = [dict(rows[i], pair_key=str(j//2)) for j,i in enumerate(flat)]
    return paired_metrics(paired, [scores[i] for i in flat])


def outcomes(rows, lengths, scores):
    pairs = reliable_pairs(rows)
    output = {}
    for name,(lo,hi) in GROUPS.items():
        members = [i for i,n in enumerate(lengths) if lo<=n<=hi]
        cohort = [(a,b) for a,b in pairs if lo<=max(lengths[a],lengths[b])<=hi]
        result = (metrics([rows[i]["target"] for i in members],[scores[i] for i in members])
                  if members else dict.fromkeys(FIELDS))
        output[name] = dict(result,pairs=pair_outcomes(rows,scores,cohort),**counts([rows[i] for i in members]))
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
    if method in ABLATION_METHODS:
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
    rows, lengths = test_members(dataset)
    valid = dataset_rows(dataset,"valid")
    output[dataset] = {}
    for method in methods:
        runs = {}
        for seed in seeds:
            root = area(dataset,method,seed)
            if not (root/"metrics.json").exists():
                raise FileNotFoundError(f"Missing requested run: {root}")
            result = read_json(root/"metrics.json")
            check_selection(root, result, valid)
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


def test_members(dataset):
    rows = dataset_rows(dataset, "test", with_diff=True)
    members = read_json(RESULTS/dataset/"membership_lengths.json")["test"]
    for row, member in zip(rows, members, strict=True):
        if (row["sample_key"], row["target"]) != (member["sample_key"], member["target"]):
            raise ValueError(f"{dataset}: independently recorded CodeBERT members differ")
    return rows, [r["codebert_bpe"] for r in members]


def check_selection(root, result, valid):
    selected = max(read_json(root/"epochs.json"), key=lambda r:r["validation"]["mcc"])
    if result["selected_epoch"] != selected["epoch"]:
        raise ValueError(f"{root}: checkpoint was not selected by Valid MCC")
    scores = read_scores(root/"valid.csv.gz", valid)
    mcc = metrics([r["target"] for r in valid], [float(r["probability"]) for r in scores])["mcc"]
    if mcc != selected["validation"]["mcc"]:
        raise ValueError(f"{root}: saved Valid scores do not reproduce selected MCC")


def repair_visibility(row, offsets):
    """Union physical edit lines in body-BPE coordinates, preserving the prefix boundary."""
    group, reason, total, retained = "", "", 0, 0
    changed = row["lines_ground_truth"] if row["diff_reliable"] else []
    if not row["diff_reliable"]:
        reason = "no_reliable_diff"
    elif not changed:
        reason = "no_modified_lines_on_this_side"
    elif offsets:
        line_ends = list(accumulate(map(len, row["func"].splitlines(keepends=True)), initial=0))
        if not (0 <= min(changed) and max(changed) < len(line_ends)-1):
            raise ValueError(f"{row['sample_key']}: repair line outside source")
        starts, ends = zip(*offsets)
        spans = line_spans(changed, line_ends, starts, ends)
        total = length(spans)
        mode, retained = visibility(spans)
        if mode:
            group = REPAIR_GROUPS[mode]
    if not group and not reason:
        reason = "no_mappable_repair_bpe"
    return dict(sample_key=row["sample_key"], target=row["target"], codebert_bpe=len(offsets),
                repair_bpe=total, retained_repair_bpe=retained, repair_retention=retained/total if total else None,
                repair_truncation=1-retained/total if total else None, truncation_group=group,
                exclusion_reason=reason)


def repair_scores(rows, scores, indices, positive, negative):
    if not indices:
        return dict.fromkeys(REPAIR_METRICS) | dict.fromkeys(CONFUSION, 0)
    result = metrics([rows[i]["target"] for i in indices], [scores[i] for i in indices])
    if not (positive and negative):
        result.update(mcc=None, auc=None, auprc=None)
    if not positive:
        result.update(recall=None, f1=None)
    result["fnr"] = result["fn"] / positive if positive else None
    return {key: result[key] for key in (*REPAIR_METRICS, *CONFUSION)}


def differences(reference, comparison, fields, prefix):
    return {prefix+field: reference[field]-comparison[field]
            if reference[field] is not None and comparison[field] is not None else None for field in fields}


def repair_tables(dataset, rows, members, predictions):
    paired = reliable_pairs(rows)
    functions, pairs, exclusions = [], [], []
    reasons = sorted({r["exclusion_reason"] for r in members if r["exclusion_reason"]})
    for scope, minimum in (("all", 0), ("long", GROUPS["long"][0])):
        eligible = [i for i, row in enumerate(members) if row["codebert_bpe"] >= minimum]
        for target in (0, 1):
            subset = [members[i] for i in eligible if members[i]["target"] == target]
            status = Counter(row["exclusion_reason"] for row in subset)
            exclusions.append(dict(dataset=dataset, reference="codebert", scope=scope, target=target, total=len(subset),
                                   included=status[""], **{reason:status[reason] for reason in reasons}))
        for group in REPAIR_GROUPS.values():
            indices = [i for i in eligible if members[i]["truncation_group"] == group]
            pair_set = [(a,b) for a,b in paired if members[a]["codebert_bpe"] >= minimum
                        and members[a]["truncation_group"] == group]
            selected = [members[i] for i in indices]
            positive = sum(row["target"] for row in selected)
            negative = len(indices)-positive
            repair = sum(row["repair_bpe"] for row in selected)
            retained = sum(row["retained_repair_bpe"] for row in selected)
            metadata = dict(dataset=dataset, reference="codebert", scope=scope, truncation_group=group, samples=len(indices),
                            positive=positive, negative=negative,
                            mean_function_bpe=mean(row["codebert_bpe"] for row in selected) if selected else None,
                            repair_bpe=repair, retained_repair_bpe=retained,
                            mean_repair_retention=mean(r["retained_repair_bpe"]/r["repair_bpe"] for r in selected)
                            if selected else None, pooled_repair_retention=retained/repair if repair else None)
            values = {method:repair_scores(rows, scores, indices, positive, negative)
                      for method,scores in predictions.items()}
            pair_values = {method:pair_outcomes(rows,scores,pair_set) for method,scores in predictions.items()}
            pair_fields = ("p_c", "pair_ranking_accuracy")
            for method in predictions:
                value, pair = values[method], pair_values[method]
                functions.append(dict(method=method, **metadata, **value, **differences(
                    values[METHOD], value, REPAIR_METRICS, "longvul_minus_method_")))
                pairs.append(dict(dataset=dataset, reference="codebert", method=method, scope=scope, vulnerable_truncation_group=group,
                                  pairs=pair["pairs"], **{key:pair[key] for key in pair_fields}, **differences(
                                      pair_values[METHOD], pair, pair_fields, "longvul_minus_method_")))
    return functions, pairs, exclusions


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows({k:"N/A" if v is None else v for k,v in row.items()} for row in rows)


def test_predictions(dataset, rows, methods):
    return {method:[float(r["probability"]) for r in read_scores(area(dataset, method, 42)/"test.csv.gz", rows)]
            for method in methods}


def summarize_repair_truncation(dataset, methods):
    rows, lengths = test_members(dataset)
    # Preserve the source character spans for standalone whitespace BPE.
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True, use_fast=True, trim_offsets=False)
    members = [repair_visibility(row, offsets) for batch, _, encoded in tokenized_batches(rows, tokenizer)
               for row, offsets in zip(batch, encoded["offset_mapping"], strict=True)]
    if [r["codebert_bpe"] for r in members] != lengths:
        raise ValueError("Repair mapping must reproduce the published CodeBERT body lengths")
    predictions = test_predictions(dataset, rows, methods)
    functions, pairs, exclusions = repair_tables(dataset, rows, members, predictions)
    directory = RESULTS / dataset / "comparison"
    directory.mkdir(parents=True, exist_ok=True)
    write_scores(directory/"rq2_repair_truncation_members.csv.gz", members)
    for suffix, table in (("", functions), ("_pairs", pairs), ("_exclusions", exclusions)):
        write_csv(directory/f"rq2_repair_truncation{suffix}.csv", table)


def summarize_tokenizer_sensitivity(dataset, methods):
    rows, codebert = test_members(dataset)
    tokenizer = AutoTokenizer.from_pretrained(UNIX_BASE, local_files_only=True, use_fast=True, trim_offsets=False)
    unixcoder = [len(ids) for _, _, encoded in tokenized_batches(rows,tokenizer) for ids in encoded["input_ids"]]
    a, b = np.array(codebert), np.array(unixcoder)
    if (a == 0).any():
        raise ValueError("Relative length difference requires nonempty CodeBERT tokenization")
    predictions = test_predictions(dataset, rows, methods)
    labels = np.array([r["target"] for r in rows])
    directory = RESULTS / dataset / "comparison"
    directory.mkdir(parents=True, exist_ok=True)
    bins = ("short", "511-1020", "1021-2040", "2041+")
    write_scores(directory/"rq2_tokenizer_members.csv.gz", [
        dict(sample_key=row["sample_key"], target=row["target"], codebert_bpe=c, unixcoder_bpe=u,
             codebert_group=next(g for g in bins if GROUPS[g][0]<=c<=GROUPS[g][1]),
             unixcoder_group=next(g for g in bins if GROUPS[g][0]<=u<=GROUPS[g][1]))
        for row,c,u in zip(rows,codebert,unixcoder,strict=True)])

    summary = dict(pearson=float(np.corrcoef(a,b)[0,1]), spearman=float(spearmanr(a,b).statistic),
                   codebert_median=float(np.median(a)), unixcoder_median=float(np.median(b)),
                   mean_absolute_relative_difference=float(np.mean(np.abs(a-b)/a)), groups={})
    output = []
    for group in ("long", "2041+"):
        lo, hi = GROUPS[group]
        masks = {"codebert": (a>=lo)&(a<=hi), "unixcoder": (b>=lo)&(b<=hi)}
        inter, union = int((masks["codebert"]&masks["unixcoder"]).sum()), int((masks["codebert"]|masks["unixcoder"]).sum())
        summary["groups"][group] = dict(intersection=inter, union=union, jaccard=inter/union if union else None)
        by_reference = {}
        for name, mask in masks.items():
            included = np.flatnonzero(mask)
            positives, n = int(labels[mask].sum()), len(included)
            summary["groups"][group][name] = dict(samples=n, positive=positives, negative=n-positives)
            by_reference[name] = {m:repair_scores(rows,s,included.tolist(),positives,n-positives)
                                  for m,s in predictions.items()}

        for method in methods:
            record = dict(dataset=dataset, group=group, method=method)
            for name, cohort in by_reference.items():
                m = cohort[method]
                record.update({name+"_"+k:m[k] for k in ("mcc", "recall", "fnr", *CONFUSION)})
                record[name+"_mcc_rank"] = (1+sum(s["mcc"]>m["mcc"] for s in cohort.values())
                                           if m["mcc"] is not None else None)
            output.append(record)
    write_csv(directory/"rq2_mcc_sensitivity.csv", output)
    write_json(directory/"rq2_tokenizer_overlap.json", summary)


def summarize_ablation(dataset):
    rows = dataset_rows(dataset, "test")
    valid = dataset_rows(dataset, "valid")
    directory = RESULTS / dataset / "comparison"
    lengths = None
    values = {}
    for method in ABLATION_METHODS:
        root = area(dataset, method, 42)
        result = read_json(root/"metrics.json")
        check_selection(root, result, valid)
        saved = read_scores(root/"test.csv.gz", rows)
        scores = [float(r["probability"]) for r in saved]
        original = [int(r["original_bpe"]) for r in saved]
        if lengths is None:
            lengths = original
        if lengths != original:
            raise ValueError(f"{root}: different untruncated UniXcoder lengths")
        record = dict(selected_epoch=result["selected_epoch"])
        for group in ("overall", "long", "2041+"):
            lo, hi = GROUPS[group]
            indices = [i for i,n in enumerate(lengths) if lo<=n<=hi]
            pos = sum(rows[i]["target"] for i in indices)
            stats = repair_scores(rows, scores, indices, pos, len(indices)-pos)
            record.update({f"{group}_samples":len(indices), f"{group}_positive":pos,
                           f"{group}_negative":len(indices)-pos, f"{group}_mcc":stats["mcc"]})
            if group == "overall":
                record.update(overall_f1=stats["f1"], overall_roc_auc=stats["auc"])
        values[method] = record
    fields = ("overall_mcc", "long_mcc", "2041+_mcc", "overall_f1", "overall_roc_auc")
    bce = values[f"{METHOD}_without_repair_guidance"]
    table = []
    for method,data in values.items():
        mean_deltas = (differences(bce,data,fields,"bce_attention_minus_mean_")
                       if method == f"{METHOD}_mean_pooling" else
                       dict.fromkeys("bce_attention_minus_mean_"+k for k in fields))
        table.append(dict(dataset=dataset, reference="unixcoder", method=method, seed=42, **data,
                          **differences(values[METHOD],data,fields,"longvul_minus_method_"), **mean_deltas))
    write_csv(directory/"rq3.csv", table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("profile", "summarize", "repair-truncation", "tokenizer-sensitivity", "ablation"))
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS)
    args = parser.parse_args()
    if args.stage == "profile":
        print(profile(args.dataset)["test"]["groups"])
    elif args.stage == "summarize":
        summarize(args.dataset, args.methods, args.seeds or SEEDS)
    elif args.seeds not in (None, [42]):
        parser.error("RQ2 supplements and ablation use Seed 42")
    elif args.stage == "tokenizer-sensitivity":
        summarize_tokenizer_sensitivity(args.dataset, args.methods)
    elif args.dataset not in ABLATION_DATASETS:
        parser.error("Repair truncation and ablation use PrimeVul or SecVulEval")
    elif args.stage == "repair-truncation":
        if METHOD not in args.methods:
            parser.error("Include LongVul to report the per-method differences")
        summarize_repair_truncation(args.dataset, args.methods)
    else:
        summarize_ablation(args.dataset)
