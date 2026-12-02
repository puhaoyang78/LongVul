"""Fixed RGCL membership and CodeBERT length strata for the main experiments."""
import argparse
import csv
import gzip
from statistics import mean, stdev

import numpy as np

from window_inputs import (BASE, DATASETS, GROUPS, ROOT, SEEDS, benchmark_path,
                           dataset_rows, seed_path)
from rgcl.artifacts import read_json, write_json
from rgcl.config import SPLITS
from rgcl.metrics import metrics, paired_metrics
from transformers import AutoTokenizer

RESULTS = ROOT/"results"/"main_experiments"
BASELINES = ("sea","modernbert","leancode","stagedvulbert","vulnscout","xlnetvd")
METHODS = ("longvul_repair_guided",*BASELINES)
HISTORICAL = ("longvul","oracle_fusion")
REUSE_PRIME = ("longvul","sea","stagedvulbert","vulnscout")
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


def evaluate_longvul(split,data,scores,root,name,scoring,packing,fine,elapsed):
    encoded = {k:v for k,v in split.encoding.items() if k!="per_function_padded_positions"}
    census = read_json(RESULTS/root.parent.parent.name/"membership_lengths.json")[name]
    records = []
    for row,member,source,example,score in zip(split.rows,census,split.sources,data.examples,scores,strict=True):
        if (row["sample_key"],row["target"])!=(member["sample_key"],member["target"]):
            raise ValueError("LongVul length reference differs from training membership")
        records.append(dict(member,probability=score,prediction=int(score>.5),
                            original_bpe=len(source.raw_ids),input_length=example["length"]))
    write_scores(root/f"{name}.csv.gz",records)
    groups = {"overall":metrics([r["target"] for r in records],scores)}
    cost = dict(source_seconds=split.source_seconds,global_encoding=encoded,index_scoring=scoring,
                retrieval_and_packing_seconds=packing,fine_encoding=fine,
                measured_end_to_end_seconds=elapsed,
                peak_inference_allocated_bytes=max(c["peak_allocated_bytes"] for c in (encoded,scoring,fine)),
                **{k:encoded[k]+fine[k] for k in ("unpadded_positions","padded_positions","windows","batch_calls")})
    return dict(unixcoder=dict(groups=groups),cost=cost)


def write_scores(path, records):
    with gzip.open(path,"wt",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def area(dataset,method,seed):
    if method=="oracle_fusion" and dataset=="primevul_paired":
        return ROOT/"results"/"matched_oracle_512"/f"seed{seed}"/method
    if dataset=="primevul_paired" and method in REUSE_PRIME:
        if method=="longvul":
            return ROOT/"results"/"relation_encoding_512"/f"seed{seed}"/"standard_fusion"
        return seed_path(ROOT/"results"/method,seed)
    return benchmark_path("results",dataset,method,seed)


def run_cost(method,result,saved,root):
    test = result["split"]["test"]
    if method in ("longvul","longvul_repair_guided","oracle_fusion"):
        cost = test["cost"]
        coarse_paths = [root/"coarse"/stage/"fit.json" for stage in ("global","block_index")]
        if "relation_encoding_512" in root.parts:
            coarse_paths = [root.parent/"coarse"/stage/"fit.json" for stage in ("global","block_index")]
        if method=="oracle_fusion":
            coarse_paths = [ROOT/"results"/"relation_encoding_512"/root.parent.name/"coarse"/stage/"fit.json"
                            for stage in ("global","block_index")]
        coarse = [read_json(p) for p in coarse_paths]
        return dict(training_seconds=result["train_seconds"]+sum(c["train_seconds"] for c in coarse),
                    test_seconds=cost["measured_end_to_end_seconds"],
                    train_peak_bytes=max(result["peak_train_allocated_bytes"],*(c["peak_train_allocated_bytes"] for c in coarse)),
                    test_peak_bytes=cost["peak_inference_allocated_bytes"],
                    encoded_positions=cost["unpadded_positions"],encoding_windows=cost["windows"])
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
    if method in ("full_function_longvul", "repair_region_ranking", "repair_guided_attention"):
        windows = sum(int(r["windows"]) for r in saved)
        coverage = dict(plm_windows=windows,source_bpe=sum(int(r["source_bpe"]) for r in saved))
    if method=="sea":
        from window_inputs import SEA_LENGTH, SEA_STEP, SEA_WIDTH
        from two_stage_utils import sliding_window
        positions = 0
        for row in saved:
            n = int(row["original_bpe"])
            pieces = [len(piece)+2 for _,piece in sliding_window(range(n),SEA_WIDTH,SEA_STEP)]
            positions += 2*(min(n,SEA_LENGTH-2)+2)+(sum(pieces) if len(pieces)>1 else 0)
    if method=="vulnscout":
        from window_inputs import SCOUT_OVERLAP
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


def summarize_repair_runs(runs):
    report = {}
    for phase in ("train_predicted","train_guided","test_predicted"):
        report[phase] = {}
        for group in GROUPS:
            rows = [run["repair"][phase][group] for run in runs]
            stats = {k:aggregate([r.get(k) for r in rows]) for k in ("retention","omission","block_recall","block_ap")}
            if phase!="train_guided":
                stats.update({k:aggregate([r[k]["mean"] for r in rows]) for k in
                              ("head_spearman","head_center_jaccard","repair_background_ratio")})
                stats["head_pairs"] = {pair:{metric:aggregate([r["head_pairs"][pair][metric]["mean"] for r in rows])
                    for metric in ("spearman","center_jaccard")} for pair in rows[0]["head_pairs"]}
            if phase=="test_predicted":
                stats["detection_by_visibility"] = {case:{k:aggregate(
                    [r["detection_by_visibility"][case].get(k) for r in rows])
                    for k in ("samples","positive","mcc","f1","precision","recall","auc","auprc")}
                    for case in ("complete","partial","omitted")}
            report[phase][group] = stats
    report["train_compute"] = {k:aggregate([r["repair"]["train_compute"][k] for r in runs]) for k in
        ("functions","dual_functions","predicted_positions","additional_repair_positions","total_encoder_views_per_epoch")}
    return report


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
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def summarize(*, full_function=False, region_ranking=False, repair_attention=False):
    datasets = ("primevul_paired","secvuleval") if full_function or region_ranking else tuple(DATASETS)
    seeds = (42,) if repair_attention else SEEDS
    methods = ("full_function_longvul",*BASELINES) if full_function else METHODS
    historical = (*HISTORICAL,"longvul_repair_guided") if full_function else HISTORICAL
    directory = RESULTS/"full_function" if full_function else RESULTS
    if region_ranking:
        methods = ("repair_region_ranking",)
        historical = ("full_function_longvul",)
        directory = RESULTS/"repair_region_ranking"
        directory.mkdir(exist_ok=True)
    if repair_attention:
        methods = ("repair_guided_attention",)
        historical = ("full_function_longvul", "repair_region_ranking", "longvul", *BASELINES)
        directory = RESULTS / "repair_guided_attention"
        directory.mkdir(exist_ok=True)
    output,missing = {}, []
    for dataset in datasets:
        rows = dataset_rows(dataset,"test",with_diff=True)
        valid = dataset_rows(dataset,"valid")
        key_rows = read_json(RESULTS/dataset/"membership_lengths.json")["test"]
        for row,member in zip(rows,key_rows,strict=True):
            if (row["sample_key"],row["target"])!=(member["sample_key"],member["target"]):
                raise ValueError(f"{dataset}: independently recorded CodeBERT members differ")
        lengths = [r["codebert_bpe"] for r in key_rows]
        output[dataset] = {}
        for method in (*methods,*historical):
            runs = {}
            for seed in seeds:
                root = area(dataset,method,seed)
                if not (root/"metrics.json").exists():
                    if method in methods:
                        missing.append(dict(dataset=dataset,method=method,seed=seed))
                    continue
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
                if method=="full_function_longvul":
                    runs[str(seed)]["mechanisms"] = result["split"]["test"]["mechanisms"]
                if method=="longvul_repair_guided":
                    train = read_json(root/"train_repair_diagnostics.json")
                    runs[str(seed)]["repair"] = dict(train_predicted=train["predicted"],train_guided=train["guided_when_distinct"],
                        test_predicted=result["split"]["test"]["repair_diagnostics"],train_compute=train["compute"])
            if runs:
                selected = list(runs.values())
                across = {g:{f:aggregate([r["groups"][g]["pairs"][f] if f in ("p_c","pair_ranking_accuracy")
                              else r["groups"][g][f] for r in selected])
                              for f in FIELDS} for g in GROUPS}
                costs = {k:aggregate([r["cost"][k] for r in selected]) for k in selected[0]["cost"] if k!="coverage"}
                output[dataset][method] = dict(seeds=runs,groups=across,cost=costs)
                if method=="longvul_repair_guided":
                    output[dataset][method]["repair"] = summarize_repair_runs(selected)
    total = len(datasets)*len(methods)*len(seeds)
    write_json(directory/"summary.json",dict(total=total,completed=total-len(missing),pending=missing,datasets=output))
    if not missing:
        write_tables(output,directory)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("profile","summarize","summarize-full-function","summarize-region-ranking","summarize-attention"))
    cli=parser.parse_args()
    if cli.stage=="profile":
        for name in DATASETS:
            print(name,profile(name)["test"]["groups"],flush=True)
    else:
        summarize(full_function=cli.stage=="summarize-full-function", region_ranking=cli.stage=="summarize-region-ranking",
                  repair_attention=cli.stage=="summarize-attention")
