"""PrimeVul Seed 42 context and repair-readout diagnostics."""
import argparse
from itertools import accumulate
from statistics import mean, median

import numpy as np
import torch
from torch.utils.data import DataLoader

from benchmark.data import GROUPS, UNIX_BASE, benchmark_path, dataset_rows, tokenized_batches
from benchmark.evaluation import (area, check_selection, read_scores, reliable_pairs, repair_scores, write_csv, write_scores)
from benchmark.training import load_tokenizer, to_gpu
from diagnostics.motivation import length, line_spans, quantile
from vendor.LongVul.model import BODY_LENGTH, METHOD, FullFunctionData, collate
from vendor.LongVul.train import make_model, masked_attention_logits, position_matched_background
from vendor.rgcl.artifacts import read_json, write_json
from vendor.rgcl.config import BATCH_SIZE

DATASET = "primevul_paired"
NO_CONTEXT = f"{METHOD}_without_context"
NO_GUIDANCE = f"{METHOD}_without_repair_guidance"
RELATION_GROUPS = ("No Cross-window Relations", "With Cross-window Relations")
SPARSITY_GROUPS = ("Sparse", "Non-sparse")


def relation_group(edges, parse_warning):
    if edges:
        return RELATION_GROUPS[1]
    return "Indeterminate" if parse_warning else RELATION_GROUPS[0]


def sparsity_group(repair_bpe, original_bpe):
    if not repair_bpe:
        return ""
    return "Sparse" if 20*repair_bpe <= original_bpe else "Non-sparse"


def observations(rows, predictions, diagnostics, tokenizer):
    result = []
    for batch, texts, encoding in tokenized_batches(rows, tokenizer):
        for row, code, offsets in zip(batch, texts, encoding["offset_mapping"], strict=True):
            i = len(result)
            original = len(offsets)
            if any((int(saved[i]["original_bpe"]),int(saved[i]["source_bpe"])) != (original,original)
                   for saved in predictions.values()):
                raise ValueError(f"{row['sample_key']}: mismatched or incomplete UniXcoder input")
            saved = diagnostics[i]
            if int(saved["original_bpe"]) != original or float(saved["probability"]) != float(predictions[METHOD][i]["probability"]):
                raise ValueError("Full-model mechanism record differs from the saved prediction")
            warning, edges = saved["parse_error"] == "True", int(saved["modeled_edges"])
            changed = row["lines_ground_truth"] if row["diff_reliable"] else []
            repair = 0
            if changed:
                ends = list(accumulate(map(len, code.splitlines(keepends=True)),initial=0))
                if min(changed)<0 or max(changed)>=len(ends)-1:
                    raise ValueError(f"{row['sample_key']}: repair line outside source")
                starts, stops = zip(*offsets)
                repair = length(line_spans(changed, ends, starts, stops))
            if repair != int(saved["repair_bpe"]):
                raise ValueError(f"{row['sample_key']}: recomputed repair BPE differs from the full-model diagnostic")
            reason = ("no_reliable_diff" if not row["diff_reliable"] else
                      "no_modified_lines_on_this_side" if not changed else "no_mappable_repair_bpe" if not repair else "")
            result.append(dict(sample_key=row["sample_key"], target=row["target"], original_bpe=original,
                               modeled_edges=edges, parse_warning=warning, relation_group=relation_group(edges,warning),
                               repair_bpe=repair, repair_ratio=repair/original if repair else None,
                               sparsity_group=sparsity_group(repair,original), repair_exclusion_reason=reason,
                               **{name+"_probability":float(p[i]["probability"]) for name,p in predictions.items()}))
    return result


def subgroup_results(members, key, groups, control):
    table = []
    predictions = {m:[r[m+"_probability"] for r in members] for m in (control,METHOD)}
    for scope in ("long", "511-1020", "1021-2040", "2041+"):
        lo,hi = GROUPS[scope]
        cohorts = {g:[i for i,r in enumerate(members) if r[key]==g and lo<=r["original_bpe"]<=hi] for g in groups}
        if scope != "long" and not all(cohorts.values()):
            continue
        for group, selected in cohorts.items():
            n = len(selected)
            pos = sum(members[i]["target"] for i in selected)
            lengths = [members[i]["original_bpe"] for i in selected]
            values = {m:repair_scores(members, scores, selected, pos, n-pos) for m,scores in predictions.items()}
            a,b = values[METHOD]["mcc"], values[control]["mcc"]
            delta = a-b if a is not None and b is not None else None
            spread = quantile(lengths)
            for method, result in values.items():
                table.append(dict(scope=scope, group=group, method=method, samples=n, positive=pos, negative=n-pos,
                                  positive_fraction=pos/n if n else None, bpe_mean=mean(lengths) if n else None,
                                  bpe_p25=spread.get("p25"), bpe_median=spread.get("p50"), bpe_p75=spread.get("p75"),
                                  parse_warnings=sum(members[i]["parse_warning"] for i in selected),
                                  **{k:result[k] for k in ("mcc","f1","auc","tp","tn","fp","fn")},
                                  longvul_minus_ablation_mcc=delta))
    return table


def readout_contribution(model, states, attention, logit, target, masks):
    torch.testing.assert_close(attention.sum(), attention.new_tensor(1.))
    logits, normalized = masked_attention_logits(model, states, masks)
    torch.testing.assert_close(normalized.sum(1), normalized.new_ones(2))
    if torch.count_nonzero(normalized[masks]):
        raise ValueError("A masked line received attention")
    masses = (attention * masks).sum(1)
    repair_mean, background_mean = (masses / masks.sum(1)).tolist()
    repair_drop, background_drop = ((2*target-1)*(logit-logits)).tolist()
    return dict(probability=logit.sigmoid().item(), original_margin=((2*target-1)*logit).item(),
                repair_attention_mass=masses[0].item(), repair_attention_mean=repair_mean,
                background_attention_mean=background_mean,
                attention_lift=repair_mean/background_mean if background_mean else None,
                repair_drop=repair_drop, background_drop=background_drop, contribution_gap=repair_drop-background_drop)


def verify_replay(model, inputs, method, result, rows):
    saved = np.array([r[method+"_probability"] for r in rows])
    actual = np.array(result["probability"].tolist())
    if not np.array_equal(actual>.5,saved>.5):
        raise ValueError(f"{method}: replay changed predictions at the fixed threshold")
    maximum_error = float(np.max(np.abs(actual-saved)))
    suspect = np.flatnonzero(~np.isclose(actual,saved,atol=1e-5,rtol=1e-5))
    if not len(suspect):
        return maximum_error, []
    # Floating-point index_add reductions can vary on an identical CUDA batch.
    with torch.autocast("cuda",dtype=torch.bfloat16):
        repeats = np.array([actual, *(model(inputs)["probability"].tolist() for _ in range(9))])
    events = []
    for j in suspect:
        lo,hi = float(repeats[:,j].min()), float(repeats[:,j].max())
        key = rows[j]["sample_key"]
        if (saved[j]<lo and not np.isclose(lo,saved[j],atol=1e-5,rtol=1e-5)) or (
                saved[j]>hi and not np.isclose(hi,saved[j],atol=1e-5,rtol=1e-5)):
            raise ValueError(f"{method}/{key}: saved {saved[j]} is outside the repeated replay range [{lo}, {hi}]")
        if (lo>.5)!=(hi>.5):
            raise ValueError(f"{method}/{key}: repeated replay changed the predicted class")
        events.append(dict(method=method,sample_key=key,saved=float(saved[j]),first_replay=float(actual[j]),
                           repeat_min=lo,repeat_max=hi))
    return maximum_error, events


@torch.inference_mode()
def replay_readout(data, annotations, members, smoke=False):
    models = {}
    for method, ablation in ((METHOD,None), (NO_GUIDANCE,"without_repair_guidance")):
        config = read_json(area(DATASET,method,42)/"config.json")
        model = make_model(config["positive_class_weight"],ablation).eval()
        weights = benchmark_path("checkpoints",DATASET,method,42)/"best.pt"
        model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True),strict=True)
        models[method] = model
    maximum_error = dict.fromkeys(models,0.)
    rng = np.random.default_rng(42)
    records, matching, numerical_events = [], [], []
    for start,batch in enumerate(DataLoader(data,batch_size=BATCH_SIZE,collate_fn=collate)):
        inputs = to_gpu(batch)
        if "repair" in inputs or "labels" in inputs:
            raise ValueError("Autonomous inference must use only source features")
        with torch.autocast("cuda",dtype=torch.bfloat16):
            reports = {method:model(inputs,details=True) for method,model in models.items()}
        for method, report in reports.items():
            lo = start*BATCH_SIZE
            error, events = verify_replay(models[method],inputs,method,report,members[lo:lo+len(batch["counts"])])
            maximum_error[method] = max(maximum_error[method],error)
            numerical_events.extend(events)
        for j in range(len(batch["counts"])):
            i = start*BATCH_SIZE+j
            source, annotation, row = data.features[i], annotations[i], members[i]
            identity = row["sample_key"],row["target"],row["original_bpe"]
            if ((source["sample_key"],source["target"],source["original_bpe"]) != identity or
                (annotation["sample_key"],annotation["target"]) != identity[:2] or
                len(source["edges"]) != row["modeled_edges"] or bool(source["parse_error"]) != row["parse_warning"]):
                raise ValueError("Replayed source structure differs from the aligned census")
            if row["original_bpe"] <= BODY_LENGTH:
                continue
            repair = np.isin(source["line_numbers"],annotation["lines_ground_truth"])
            usable = row["repair_bpe"] > 0 and repair.any()
            background = position_matched_background(repair,rng) if usable else None
            reason = (row["repair_exclusion_reason"] if not row["repair_bpe"] else "no_effective_repair_lines"
                      if not repair.any() else "insufficient_background_lines" if background is None else "")
            common = dict(sample_key=row["sample_key"], target=row["target"], original_bpe=row["original_bpe"],
                          effective_lines=len(repair), repair_lines=source["line_numbers"][repair].tolist() if usable else [],
                          background_lines=source["line_numbers"][background].tolist() if background is not None else [],
                          exclusion_reason=reason)
            matching.append(common)
            if background is None:
                continue
            masks = torch.from_numpy(np.stack((repair,np.isin(np.arange(len(repair)),background)))).cuda()
            if masks[0].sum() != masks[1].sum() or (masks[0]&masks[1]).any() or masks[0].all():
                raise ValueError("Background matching must be disjoint and preserve line counts")
            for method, report in reports.items():
                evidence = readout_contribution(models[method],report["line_states"][j],report["attention"][j][0],
                                                report["logits"][j],row["target"],masks)
                records.append(dict(common, method=method, repair_line_fraction=float(repair.mean()), **evidence))
        if smoke and records:
            break
    return records, matching, maximum_error, numerical_events


def attention_summary(records, matching, annotations):
    fields = ("repair_line_fraction","repair_attention_mass","repair_attention_mean","background_attention_mean",
              "attention_lift","repair_drop","background_drop","contribution_gap")
    output = []
    pairs = [(annotations[a]["sample_key"],annotations[b]["sample_key"]) for a,b in reliable_pairs(annotations)]
    for method in (NO_GUIDANCE,METHOD):
        cohort = [r for r in records if r["method"]==method]
        entry = dict(method=method, samples=len(cohort), positive=sum(r["target"] for r in cohort),
                     negative=sum(not r["target"] for r in cohort),
                     excluded=sum(bool(r["exclusion_reason"]) for r in matching),
                     insufficient_background=sum(r["exclusion_reason"]=="insufficient_background_lines" for r in matching),
                     positive_gap_fraction=mean(r["contribution_gap"]>0 for r in cohort))
        for name in fields:
            values = [r[name] for r in cohort if r[name] is not None]
            entry.update({name+"_mean":mean(values) if values else None,
                          name+"_median":median(values) if values else None})
        by_key = {r["sample_key"]:r for r in cohort}
        matched_pairs = [(by_key[a],by_key[b]) for a,b in pairs if a in by_key and b in by_key]
        entry["pairs_with_both_sides_matched"] = len(matched_pairs)
        for key in ("repair_drop","background_drop","contribution_gap"):
            entry["pair_"+key+"_median"] = (median(a[key]+b[key] for a,b in matched_pairs)
                                                if matched_pairs else None)
        output.append(entry)
    return output


def run(smoke):
    rows = dataset_rows(DATASET,"test")
    valid = dataset_rows(DATASET,"valid")
    predictions = {}
    for method in (METHOD,NO_CONTEXT,NO_GUIDANCE):
        root = area(DATASET,method,42)
        check_selection(root,read_json(root/"metrics.json"),valid)
        predictions[method] = read_scores(root/"test.csv.gz",rows)
    prior = read_scores(area(DATASET,METHOD,42)/"test_mechanisms.csv.gz",rows)
    # All group labels are derived after the original Test predictions exist.
    annotations = dataset_rows(DATASET,"test",with_diff=True)
    tokenizer = load_tokenizer("unixcoder",UNIX_BASE)
    members = observations(annotations,predictions,prior,tokenizer)
    data = FullFunctionData(DATASET,"test",tokenizer)
    attention, matching, error, numerical_events = replay_readout(data,annotations,members,smoke)
    assert attention, "No matched repair/background lines were measured"
    print("Matched functions",len(attention)//2,"probability replay max abs error",error,
          "numerical repeat checks",len(numerical_events),flush=True)
    if smoke:
        return
    directory = area(DATASET,METHOD,42).parents[1]/"comparison"
    relation = subgroup_results(members,"relation_group",RELATION_GROUPS,NO_CONTEXT)
    sparsity = subgroup_results(members,"sparsity_group",SPARSITY_GROUPS,NO_GUIDANCE)
    long_members = [row for row in members if row["original_bpe"]>BODY_LENGTH]
    write_scores(directory/"rq4_rq5_members.csv.gz",long_members)
    write_scores(directory/"rq5_attention_members.csv.gz",attention)
    write_scores(directory/"rq5_matching.csv.gz",matching)
    write_csv(directory/"rq4.csv",relation)
    write_csv(directory/"rq5_sparsity.csv",sparsity)
    write_csv(directory/"rq5_attention.csv",attention_summary(attention,matching,annotations))
    exclusions = {reason:sum(r["exclusion_reason"]==reason for r in matching)
                  for reason in sorted({r["exclusion_reason"] for r in matching if r["exclusion_reason"]})}
    write_json(directory/"rq4_rq5_validation.json",dict(
        test_functions=len(members), long_functions=len(long_members), matched_functions=len(attention)//2,
        indeterminate_relations=sum(r["relation_group"]=="Indeterminate" for r in long_members),
        largest_replay_probability_error=error, numerical_repeat_checks=numerical_events,
        matching_seed=42, matching_exclusions=exclusions))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    if torch.cuda.device_count()!=1 or "4090" not in torch.cuda.get_device_name():
        parser.error("Select one RTX 4090")
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    run(args.smoke)
