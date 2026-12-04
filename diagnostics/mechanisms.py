"""PrimeVul Seed 42 context and repair-readout diagnostics."""
import argparse
import csv
import gzip
from ast import literal_eval
from collections import Counter
from itertools import accumulate
from math import log, log1p
from statistics import mean, median

import numpy as np
import torch
from torch.utils.data import DataLoader

from benchmark.data import GROUPS, UNIX_BASE, benchmark_path, dataset_rows, tokenized_batches
from benchmark.evaluation import (area, check_selection, pair_outcomes, read_scores, reliable_pairs, repair_scores,
                                  write_csv, write_scores)
from benchmark.training import load_tokenizer, to_gpu
from diagnostics.motivation import length, line_spans, quantile
from diagnostics.probe_utility import NO_GATE, summarize_training_probes
from vendor.LongVul.model import BODY_LENGTH, METHOD, FullFunctionData, collate
from vendor.LongVul.train import make_model, masked_attention_logits, position_matched_background
from vendor.rgcl.artifacts import read_json, write_json
from vendor.rgcl.config import BATCH_SIZE

DATASET = "primevul_paired"
NO_CONTEXT = f"{METHOD}_without_context"
NO_GUIDANCE = f"{METHOD}_without_repair_guidance"
RELATION_GROUPS = ("No Cross-window Relations", "With Cross-window Relations")
SPARSITY_GROUPS = ("Sparse", "Non-sparse")
REPAIR_RELATIONS = ("Repair-related Relations", "Other Relations")
ATTENTION_MODELS = {NO_GUIDANCE:"without_repair_guidance", NO_GATE:"without_utility_gating", METHOD:None}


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


def subgroup_results(members, key, groups, control, pairs=()):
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
            selected_set = set(selected)
            pair_list = [(a,b) for a,b in pairs if a in selected_set]
            for method, result in values.items():
                pair_stats = {}
                if pairs:
                    paired = pair_outcomes(members,predictions[method],pair_list)
                    margins = [score_logit(predictions[method][a])-score_logit(predictions[method][b])
                               for a,b in pair_list]
                    pair_stats = dict(pairs=paired["pairs"],p_c=paired["p_c"],
                                      pair_ranking_accuracy=paired["pair_ranking_accuracy"],
                                      pair_logit_margin_mean=mean(margins) if margins else None,
                                      pair_logit_margin_median=median(margins) if margins else None)
                table.append(dict(scope=scope, group=group, method=method, samples=n, positive=pos, negative=n-pos,
                                  positive_fraction=pos/n if n else None, bpe_mean=mean(lengths) if n else None,
                                  bpe_p25=spread.get("p25"), bpe_median=spread.get("p50"), bpe_p75=spread.get("p75"),
                                  parse_warnings=sum(members[i]["parse_warning"] for i in selected),
                                  **{k:result[k] for k in ("mcc","f1","auc","tp","tn","fp","fn")},
                                  longvul_minus_ablation_mcc=delta, **pair_stats))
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


def load_models(variants):
    models = {}
    for method, ablation in variants.items():
        config = read_json(area(DATASET,method,42)/"config.json")
        model = make_model(config["positive_class_weight"],ablation).eval()
        weights = benchmark_path("checkpoints",DATASET,method,42)/"best.pt"
        model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True),strict=True)
        models[method] = model
    return models


def check_source_structure(source, annotation, row):
    identity = row["sample_key"],row["target"],row["original_bpe"]
    if ((source["sample_key"],source["target"],source["original_bpe"]) != identity or
        (annotation["sample_key"],annotation["target"]) != identity[:2] or
        len(source["edges"]) != row["modeled_edges"] or bool(source["parse_error"]) != row["parse_warning"]):
        raise ValueError("Replayed source structure differs from the aligned census")


@torch.inference_mode()
def replay_readout(data, annotations, members, smoke=False):
    models = load_models({METHOD:None, NO_GUIDANCE:"without_repair_guidance"})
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
            check_source_structure(source,annotation,row)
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


def diagnostic_inputs(methods):
    rows = dataset_rows(DATASET,"test")
    valid = dataset_rows(DATASET,"valid")
    predictions = {}
    for method in methods:
        root = area(DATASET,method,42)
        check_selection(root,read_json(root/"metrics.json"),valid)
        predictions[method] = read_scores(root/"test.csv.gz",rows)
    prior = read_scores(area(DATASET,METHOD,42)/"test_mechanisms.csv.gz",rows)
    # All group labels are derived after the original Test predictions exist.
    annotations = dataset_rows(DATASET,"test",with_diff=True)
    tokenizer = load_tokenizer("unixcoder",UNIX_BASE)
    members = observations(annotations,predictions,prior,tokenizer)
    data = FullFunctionData(DATASET,"test",tokenizer)
    return data, annotations, members


def run(smoke):
    data, annotations, members = diagnostic_inputs((METHOD,NO_CONTEXT,NO_GUIDANCE))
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


def score_logit(p):
    return log(p)-log1p(-p)


def repair_relation_edges(source, changed):
    """Label actual edges by destination or source-span overlap in effective-line coordinates."""
    targets, span_ids = source["edges"].numpy().T
    starts, stops = source["spans"].numpy()[span_ids].T
    repaired = np.isin(source["line_numbers"],changed)
    prefix = np.r_[0, np.cumsum(repaired)]
    return repaired[targets] | (prefix[stops] > prefix[starts])


def edge_attributes(source):
    targets, span_ids = source["edges"].numpy().T
    starts, stops = source["spans"].numpy()[span_ids].T
    lines = source["line_numbers"]
    distance = np.maximum(0,np.maximum(lines[starts]-lines[targets],lines[targets]-lines[stops-1]))
    degree = np.bincount(targets)[targets]
    return np.column_stack((stops-starts,distance,degree))


def match_edges(related, attributes, rng):
    """Match every minority edge greedily to a distinct opposite edge."""
    left, right = (rng.permutation(np.flatnonzero(mask)) for mask in (related,~related))
    if not len(left) or not len(right):
        return left[:0], right[:0]
    values = np.log1p(attributes)
    scale = values.std(axis=0)
    values /= np.where(scale>0,scale,1)
    minority, available = (left,right) if len(left)<=len(right) else (right,left)
    candidates = values[available]
    used = np.zeros(len(available),dtype=bool)
    matched = []
    for edge in minority:
        distance = np.square(candidates-values[edge]).sum(axis=1)
        distance[used] = np.inf
        j = int(distance.argmin())
        matched.append(available[j])
        used[j] = True
    matched = np.asarray(matched,dtype=int)
    return (minority,matched) if len(left)<=len(right) else (matched,minority)


def repair_attention_ranking(repair, background):
    sorted_background = np.sort(background)
    lower = np.searchsorted(sorted_background,repair,side="left")
    upper = np.searchsorted(sorted_background,repair,side="right")
    return float((lower+upper).sum()/(2*len(repair)*len(background)))


def read_attention_archive(directory):
    with gzip.open(directory/"rq5_matching.csv.gz","rt") as stream:
        matching = {r["sample_key"]:r for r in csv.DictReader(stream)}
    with gzip.open(directory/"rq5_attention_members.csv.gz","rt") as stream:
        prior = {(r["sample_key"],r["method"]):r for r in csv.DictReader(stream)}
    if len(prior) != 2*sum(not r["exclusion_reason"] for r in matching.values()):
        raise ValueError("Archived line matching and attention cohorts differ")
    return matching, prior


ATTENTION_FIELDS = ("repair_line_fraction","repair_attention_mass","repair_attention_mean",
                    "background_attention_mean","attention_lift","repair_attention_ranking")


def attention_ranking_rows(source, annotation, matched, prior, reports, j):
    repair_lines = literal_eval(matched["repair_lines"])
    background_lines = literal_eval(matched["background_lines"])
    lines = source["line_numbers"]
    repair, background = (np.isin(lines, selected) for selected in (repair_lines,background_lines))
    if (int(matched["target"])!=annotation["target"] or int(matched["original_bpe"])!=source["original_bpe"] or
        int(matched["effective_lines"])!=len(lines) or not len(repair_lines)==len(background_lines)==repair.sum()==background.sum() or
        (repair&background).any() or not np.array_equal(repair,np.isin(lines,annotation["lines_ground_truth"]))):
        raise ValueError("Archived matching differs from the source lines")
    result = []
    for method, report in reports.items():
        weights = report["attention"][j][0].cpu().numpy()
        repair_weights, background_weights = weights[repair], weights[background]
        if not np.isclose(weights.sum(),1.,atol=1e-6) or (weights<0).any():
            raise ValueError("Invalid line attention weights")
        ranking = repair_attention_ranking(repair_weights,background_weights)
        saved = prior.get((source["sample_key"],method))
        if saved is not None:
            if any(saved[k]!=matched[k] for k in ("repair_lines","background_lines","target")):
                raise ValueError("Archived attention and line masks differ")
            values = {k:float(saved[k]) if saved[k] else None for k in ATTENTION_FIELDS[:-1]}
        else:
            a,b = float(repair_weights.mean()),float(background_weights.mean())
            values = dict(repair_line_fraction=float(repair.mean()),repair_attention_mass=float(repair_weights.sum()),
                          repair_attention_mean=a,background_attention_mean=b,attention_lift=a/b if b else None)
        result.append(dict(sample_key=source["sample_key"],target=annotation["target"],original_bpe=source["original_bpe"],
                           method=method,repair_lines=repair_lines,background_lines=background_lines,
                           **values,repair_attention_ranking=ranking))
    return result


@torch.inference_mode()
def replay_repair_relations(data, annotations, members, matching, prior, smoke):
    models = load_models(ATTENTION_MODELS)
    full = models[METHOD]
    maximum_error = dict.fromkeys(models,0.)
    rng = np.random.default_rng(42)
    records, attention, interventions, numerical_events = [], [], [], []
    for batch_no,batch in enumerate(DataLoader(data,batch_size=BATCH_SIZE,collate_fn=collate)):
        inputs = to_gpu(batch)
        if "repair" in inputs or "labels" in inputs:
            raise ValueError("Autonomous inference must use only source features")
        counts = inputs["counts"].tolist()
        with torch.autocast("cuda",dtype=torch.bfloat16):
            encoded = full.encode_lines(inputs)
            reports = {METHOD:full.attention_readout(full.context(encoded,inputs["spans"],inputs["edges"]),counts,inputs,True)}
            reports.update({method:model(inputs,details=True) for method,model in models.items() if method != METHOD})
        batch_start = batch_no*BATCH_SIZE
        cohort = members[batch_start:batch_start+len(counts)]
        for method, report in reports.items():
            error, events = verify_replay(models[method],inputs,method,report,cohort)
            maximum_error[method] = max(maximum_error[method],error)
            numerical_events.extend(events)

        repair_removals, background_removals, selected = [], [], []
        edge_start = 0
        for j,row in enumerate(cohort):
            source, annotation = data.features[batch_start+j], annotations[batch_start+j]
            check_source_structure(source,annotation,row)
            n_edges = len(source["edges"])
            offset, edge_start = edge_start, edge_start+n_edges
            if row["original_bpe"]<=BODY_LENGTH:
                continue
            key = row["sample_key"]
            matched = matching[key]
            if not matched["exclusion_reason"]:
                attention.extend(attention_ranking_rows(source,annotation,matched,prior,reports,j))
            reason = row["repair_exclusion_reason"]
            if not reason and not n_edges:
                reason = "parse_warning_without_modeled_edges" if row["parse_warning"] else "no_modeled_edges"
            related = repair_relation_edges(source,annotation["lines_ground_truth"]) if not reason else np.zeros(n_edges,dtype=bool)
            n_related = int(related.sum())
            group = REPAIR_RELATIONS[int(not n_related)] if not reason else ""
            record = dict(row,repair_relation_group=group,exclusion_reason=reason,
                          repair_related_edges=n_related if not reason else None,
                          background_edges=n_edges-n_related if not reason else None)
            records.append(record)
            if reason or not 0<n_related<n_edges:
                record["intervention_exclusion"] = reason or ("no_background_edges" if n_related else "no_repair_related_edges")
                continue
            record["intervention_exclusion"] = ""
            attributes = edge_attributes(source)
            a,b = match_edges(related,attributes,rng)
            if not len(a)==len(b)==min(n_related,n_edges-n_related) or not related[a].all() or related[b].any():
                raise ValueError("Unbalanced edge intervention")
            repair_removals.extend(a+offset)
            background_removals.extend(b+offset)
            selected.append((j,dict(sample_key=key,target=row["target"],original_bpe=row["original_bpe"],
                                    removed_edges=len(a),repair_edge_ids=a.tolist(),background_edge_ids=b.tolist(),
                                    **{f"{which}_{field}":float(attributes[indices,k].mean())
                                       for which,indices in (("repair",a),("background",b))
                                       for k,field in enumerate(("source_lines","distance_lines","target_degree"))})))

        if selected:
            if edge_start != len(inputs["edges"]) or len(repair_removals)!=len(background_removals):
                raise ValueError("Batched edge counts differ")
            remove = []
            with torch.autocast("cuda",dtype=torch.bfloat16):
                for side in (repair_removals,background_removals):
                    keep = torch.ones(len(inputs["edges"]),dtype=torch.bool,device=encoded.device)
                    keep[side] = False
                    fused = full.context(encoded,inputs["spans"],inputs["edges"][keep])
                    report = full.attention_readout(fused,counts,inputs)
                    remove.append((report["logits"].tolist(),report["probability"].tolist()))
            for j,record in selected:
                orig = reports[METHOD]["logits"][j].item()
                a,b = (logits[j] for logits,_ in remove)
                sign = 2*record["target"]-1
                repair_drop, background_drop = sign*(orig-a),sign*(orig-b)
                interventions.append(dict(record,original_logit=orig,repair_removed_logit=a,background_removed_logit=b,
                                          original_probability=reports[METHOD]["probability"][j].item(),
                                          repair_removed_probability=remove[0][1][j],background_removed_probability=remove[1][1][j],
                                          repair_edge_drop=repair_drop,background_edge_drop=background_drop,
                                          edge_contribution_gap=repair_drop-background_drop))
        if smoke and interventions and attention:
            break
    return records, interventions, attention, maximum_error, numerical_events


def summarize_interventions(records):
    summary = []
    indices = list(range(len(records)))
    pos = sum(r["target"] for r in records)
    for setting in ("original","repair_removed","background_removed"):
        scores = [row[setting+"_probability"] for row in records]
        summary.append(dict(setting=setting,samples=len(records),positive=pos,negative=len(records)-pos,
                            **repair_scores(records,scores,indices,pos,len(records)-pos)))
    return dict(scores=summary, removed_edges=sum(r["removed_edges"] for r in records),
                **{k:dict(mean=mean(r[k] for r in records),median=median(r[k] for r in records))
                   for k in ("repair_edge_drop","background_edge_drop","edge_contribution_gap",
                             "repair_source_lines","background_source_lines","repair_distance_lines",
                             "background_distance_lines","repair_target_degree","background_target_degree")},
                positive_gap_fraction=mean(r["edge_contribution_gap"]>0 for r in records))


def run_updated(smoke):
    data, annotations, members = diagnostic_inputs((METHOD,NO_CONTEXT,NO_GUIDANCE,NO_GATE))
    directory = area(DATASET,METHOD,42).parents[1]/"comparison"
    matching,prior = read_attention_archive(directory)
    records,interventions,attention,error,events = replay_repair_relations(data,annotations,members,matching,prior,smoke)
    if not (interventions and attention):
        raise ValueError("Missing matched edge or attention examples")
    print("Matched edge functions",len(interventions),"attention functions",len(attention)//3,
          "probability replay max abs error",error,"numerical repeat checks",len(events),flush=True)
    if smoke:
        return
    if set(matching)!={r["sample_key"] for r in records} or len(attention)!=3*sum(not r["exclusion_reason"] for r in matching.values()):
        raise ValueError("Three-model comparison does not reproduce the archived line matching cohort")
    by_key = {r["sample_key"]:r for r in records}
    # Keep short or otherwise excluded repair counterparts available for pair metrics.
    groups = [by_key.get(r["sample_key"],dict(r,repair_relation_group="")) for r in members]
    pairs = reliable_pairs(annotations)
    rows = subgroup_results(groups,"repair_relation_group",REPAIR_RELATIONS,NO_CONTEXT,pairs)
    pair_rows = []
    for a,b in pairs:
        vulnerable,repair = groups[a],groups[b]
        if not vulnerable["repair_relation_group"]:
            continue
        for method in (NO_CONTEXT,METHOD):
            x,y = (r[method+"_probability"] for r in (vulnerable,repair))
            pair_rows.append(dict(method=method,group=vulnerable["repair_relation_group"],
                                  vulnerable_key=vulnerable["sample_key"],repair_key=repair["sample_key"],
                                  vulnerable_bpe=vulnerable["original_bpe"],repair_original_bpe=repair["original_bpe"],
                                  correctly_classified_pair=int(x>.5 and y<=.5),ranked_correctly=int(x>y),
                                  logit_margin=score_logit(x)-score_logit(y)))
    write_csv(directory/"rq4_repair_relations.csv",rows)
    write_scores(directory/"rq4_repair_relations_members.csv.gz",records)
    write_scores(directory/"rq4_repair_relation_pairs.csv.gz",pair_rows)
    write_scores(directory/"rq4_edge_intervention_members.csv.gz",interventions)
    write_json(directory/"rq4_edge_intervention.json",summarize_interventions(interventions))
    write_json(directory/"rq4_rq5_utility_validation.json",dict(
        test_functions=len(members),long_functions=len(records),largest_replay_probability_error=error,
        numerical_repeat_checks=events, matching_seed=42,
        relation_exclusions=dict(Counter(r["exclusion_reason"] for r in records if r["exclusion_reason"])),
        intervention_exclusions=dict(Counter(r["intervention_exclusion"] for r in records if r["intervention_exclusion"]))))
    write_scores(directory/"rq5_utility_attention_members.csv.gz",attention)
    table = []
    for method in ATTENTION_MODELS:
        cohort = [r for r in attention if r["method"]==method]
        stats = dict(method=method,samples=len(cohort))
        for field in ATTENTION_FIELDS:
            values = [r[field] for r in cohort if r[field] is not None]
            stats.update({field+"_mean":mean(values) if values else None,field+"_median":median(values) if values else None})
        table.append(stats)
    write_csv(directory/"rq5_utility_attention.csv",table)
    summarize_training_probes(directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--original",action="store_true",help="Reproduce the earlier line-removal and sparsity analysis")
    args = parser.parse_args()
    if torch.cuda.device_count()!=1 or "4090" not in torch.cuda.get_device_name():
        parser.error("Select one RTX 4090")
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    (run if args.original else run_updated)(args.smoke)
