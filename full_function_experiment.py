"""Train and evaluate full-function LongVul on the fixed function splits."""
import argparse
from functools import partial
from itertools import combinations
import math
import platform
from time import perf_counter

import numpy as np
from scipy.stats import rankdata
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import RobertaModel, set_seed

from full_function import (METHODS, PROBE_MASS, QUERY_COUNT, REGIONAL_RANKING, REPAIR_ATTENTION, RELATION_TYPES, RANK_WEIGHT,
                           TOP_LINES, TOP_WEIGHT, WINDOW_BATCH, FullFunctionClassifier, FullFunctionData,
                           RepairPairBatches, collate, encode_source, pool_line_scores)
from context_selection import source_parser
from paired import AdamW, UNIX_BASE, fit_classifier, load_tokenizer, to_gpu
from rq_evaluation import RESULTS, outcomes, reliable_pairs, write_scores
from window_inputs import DATASETS, GROUPS, ROOT, SEEDS, benchmark_path, dataset_rows
from rgcl.artifacts import read_json, write_json
from rgcl.config import ADAM_EPSILON, BACKBONES, BATCH_SIZE, EPOCHS, LEARNING_RATE, MAX_GRAD_NORM, WARMUP_FRACTION
from rgcl.data import class_weight
from rgcl.metrics import metrics

METHOD = "full_function_longvul"
PRIORITY_DATASETS = ("primevul_paired", "secvuleval")
PREPARED = ROOT.parent / "RGCL/data/prepared"


def make_model(method, positive_weight):
    encoder = RobertaModel.from_pretrained(UNIX_BASE, local_files_only=True, add_pooling_layer=False,
                                          attn_implementation="sdpa")
    return FullFunctionClassifier(encoder, method, positive_weight).cuda()


def batch_collator(model):
    return partial(collate, context=model.context is not None, repair_guidance=model.repair_guidance,
                   regional_ranking=model.regional_ranking)


@torch.inference_mode()
def infer(model, data, *, details):
    dataloader = DataLoader(data, batch_size=BATCH_SIZE, collate_fn=batch_collator(model))
    model.eval()
    scores, attention, representations = [], [], []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for batch in dataloader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = model(to_gpu(batch), details=details)
        scores.extend(result["probability"].tolist())
        if details and model.regional_ranking:
            attention.extend(s.cpu().numpy() for s in result["line_scores"])
        elif details:
            attention.extend(p.float().cpu().numpy() for p in result["attention"])
            representations.extend(p.float().cpu().numpy() for p in result["representations"])
    return scores, attention, representations, perf_counter() - start, torch.cuda.max_memory_allocated()


def prediction_rows(data, census, scores):
    for f, member, score in zip(data.features, census, scores, strict=True):
        if (f["sample_key"], f["target"]) != (member["sample_key"], member["target"]):
            raise ValueError("Full-function membership differs from the fixed split")
        yield dict(member, probability=score, prediction=int(score > .5), original_bpe=f["original_bpe"],
                   windows=len(f["lengths"]), encoded_positions=int(f["lengths"].sum()),
                   source_bpe=int(f["lengths"].sum())-2*len(f["lengths"]))


def inspect_predictions(data, annotations, predictions, attention, representations, *, use_context):
    for feature, annotation, row, weights, vectors in zip(data.features, annotations, predictions, attention,
                                                          representations, strict=True):
        if (feature["sample_key"], feature["target"]) != (annotation["sample_key"], annotation["target"]):
            raise ValueError("Repair diagnostic annotations differ from the fixed split")
        repair = np.isin(feature["line_numbers"], annotation["lines_ground_truth"]) if annotation["diff_reliable"] else None
        # Each source token is encoded once even if its offsets overlap physical lines.
        edit_bpe = (torch.unique(feature["positions"][torch.from_numpy(repair)[feature["line_ids"]]]).numel()
                    if repair is not None else 0)
        ranks = rankdata(weights, axis=-1)
        centered = ranks - ranks.mean(1, keepdims=True)
        normalized = np.linalg.norm(centered, axis=1)
        vector_norm = np.linalg.norm(vectors, axis=1)
        head_pairs = list(combinations(range(len(weights)), 2))
        corr = [float(centered[i] @ centered[j] / (normalized[i]*normalized[j]))
                if normalized[i] and normalized[j] else None for i,j in head_pairs]
        similarity = [float(vectors[i] @ vectors[j] / (vector_norm[i]*vector_norm[j]))
                      if vector_norm[i] and vector_norm[j] else None for i,j in head_pairs]
        yield dict(row, repair_bpe=edit_bpe, encoded_repair_bpe=edit_bpe, reliable=annotation["diff_reliable"],
                   repair_weight=weights[:, repair].sum(1).tolist() if edit_bpe else None,
                   repair_line_fraction=float(repair.mean()) if edit_bpe else None,
                   query_head_rank_correlation=corr, query_representation_cosine=similarity,
                   distinct_top_lines=len(set(weights.argmax(axis=1))), relations=feature["relations"],
                   max_relation_distance=feature["max_relation_distance"], parse_error=feature["parse_error"],
                   modeled_edges=len(feature["edges"]) if use_context else 0)


def mechanism_groups(rows, query_count=QUERY_COUNT):
    def numeric_mean(values):
        values = [x for x in values if x is not None]
        return float(np.mean(values)) if values else None

    def classify(records):
        return (metrics([x["target"] for x in records], [x["probability"] for x in records])
                if records else dict(samples=0, mcc=None, f1=None, auc=None, auprc=None))

    grouped = {}
    for group, (lo, hi) in GROUPS.items():
        entries = [r for r in rows if lo <= r["codebert_bpe"] <= hi]
        repairs = [r for r in entries if r["repair_bpe"]]
        exact = [r for r in repairs if r["encoded_repair_bpe"] == r["repair_bpe"]]
        partial = [r for r in repairs if 0 < r["encoded_repair_bpe"] < r["repair_bpe"]]
        omitted = [r for r in repairs if not r["encoded_repair_bpe"]]
        cross, no_cross = [], []
        for row in entries:
            (cross if any(row["relations"][k][2] for k in RELATION_TYPES) else no_cross).append(row)
        grouped[group] = dict(
            source_bpe=sum(r["original_bpe"] for r in entries), encoded_bpe=sum(r["source_bpe"] for r in entries),
            repair_bpe=sum(r["repair_bpe"] for r in repairs), encoded_repair_bpe=sum(r["encoded_repair_bpe"] for r in repairs),
            visibility=dict(complete=classify(exact), partial=classify(partial), omitted=classify(omitted)),
            relation_functions=len(cross), parser_warning_functions=sum(r["parse_error"] for r in entries),
            modeled_edges=sum(r["modeled_edges"] for r in entries),
            relations={kind: {name:sum(r["relations"][kind][idx] for r in entries)
                              for idx, name in enumerate(("all", "cross_window", "mapped_cross_window"))}
                       for kind in RELATION_TYPES},
            distance_groups=dict(no_cross_window_relation=classify(no_cross),
                                 cross_window_gap_under_510=classify([r for r in cross if r["max_relation_distance"] < 510]),
                                 cross_window_gap_at_least_510=classify([r for r in cross if r["max_relation_distance"] >= 510])),
            mean_repair_line_fraction=numeric_mean(r["repair_line_fraction"] for r in repairs),
            mean_repair_attention_by_query=[numeric_mean(r["repair_weight"][i] for r in repairs) for i in range(query_count)],
            mean_repair_attention_lift_by_query=[numeric_mean(r["repair_weight"][i]/r["repair_line_fraction"] for r in repairs)
                                                for i in range(query_count)],
            mean_query_rank_correlation=[numeric_mean(r["query_head_rank_correlation"][i] for r in entries)
                                         for i in range(math.comb(query_count, 2))],
            mean_query_representation_cosine=[numeric_mean(r["query_representation_cosine"][i] for r in entries)
                                              for i in range(math.comb(query_count, 2))],
            mean_distinct_top_lines=numeric_mean(r["distinct_top_lines"] for r in entries))
    return grouped


def region_diagnostics(data, annotations, records, line_scores):
    diagnostics, edits, masks = [], [], []
    for feature, row, record, scores in zip(data.features, annotations, records, line_scores, strict=True):
        if (row["sample_key"], row["target"]) != (record["sample_key"], record["target"]):
            raise ValueError("Repair diagnostic membership differs from predictions")
        mask = torch.from_numpy(np.isin(feature["line_numbers"], row["lines_ground_truth"]
                                         if row["diff_reliable"] else []))
        scores = torch.from_numpy(scores)
        k = min(len(scores), TOP_LINES)
        top = scores.topk(k).indices
        actual = len(torch.unique(feature["positions"][mask[feature["line_ids"]]]))
        background = scores[~mask]
        diagnostics.append(dict(record, repair_bpe=actual, repair_lines=int(mask.sum()),
                                valid_lines=len(scores), top_lines=feature["line_numbers"][top.numpy()].tolist(),
                                top_repair_lines=int(mask[top].sum()), logit=pool_line_scores(scores).item(),
                                logit_without_repair=pool_line_scores(background).item() if len(background) else None))
        edits.append(scores[mask])
        masks.append(mask)
    pairs = []
    for v, f in reliable_pairs(annotations):
        a, b = diagnostics[v], diagnostics[f]
        k = min(TOP_LINES, len(edits[v]), len(edits[f]))
        eligible = k and not masks[v].all() and not masks[f].all()
        pairs.append(dict(vulnerable=a["sample_key"], repaired=b["sample_key"], codebert_bpe=max(
            a["codebert_bpe"], b["codebert_bpe"]), edit_fraction=max(x["repair_bpe"]/x["original_bpe"] for x in (a,b)),
            both_sides_modified=bool(k), function_margin=a["logit"]-b["logit"],
            region_margin=(pool_line_scores(edits[v],k)-pool_line_scores(edits[f],k)).item() if eligible else None,
            both_correct=a["prediction"]==1 and b["prediction"]==0))
    return diagnostics, pairs


def position_matched_background(mask, rng):
    """Match repair line counts by position decile, filling shortage from the nearest decile."""
    wanted = np.flatnonzero(mask)
    available = np.flatnonzero(~mask)
    if len(available) < len(wanted):
        return None
    bins = np.minimum(9, np.arange(len(mask)) * 10 // len(mask))
    buckets = [list(rng.permutation(available[bins[available] == b])) for b in range(10)]
    needs = np.bincount(bins[wanted], minlength=10)
    take, extra = [], []
    for b, count in enumerate(needs):
        direct = min(count, len(buckets[b]))
        take.extend(buckets[b].pop() for _ in range(direct))
        extra.extend([b] * (count-direct))
    for b in extra:
        nearest = min((j for j in range(10) if buckets[j]), key=lambda j:abs(b-j))
        take.append(buckets[nearest].pop())
    return np.asarray(take, dtype=int)


@torch.inference_mode()
def validate_attention(model, loader, *, annotations, census):
    """Record fixed-mask diagnostics after each autonomous validation prediction."""
    model.eval()
    rng = np.random.default_rng(42)
    scores, logits, removal, mass = [], [], [], []
    for batch in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            report = model(to_gpu(batch), details=True)
        start = len(scores)
        scores.extend(report["probability"].tolist())
        logits.extend(report["logits"].tolist())
        for j, (h, a) in enumerate(zip(report["line_states"], report["attention"], strict=True), start):
            src, row = loader.dataset.features[j], annotations[j]
            if (src["sample_key"], src["target"]) != (row["sample_key"], row["target"]) or (
                    src["sample_key"], src["target"]) != (census[j]["sample_key"], census[j]["target"]):
                raise ValueError("Validation annotations and predictions refer to different members")
            mask = np.isin(src["line_numbers"], row["lines_ground_truth"]) if row["diff_reliable"] else None
            control = position_matched_background(mask, rng) if mask is not None and mask.any() else None
            if control is None:
                removal.append((np.nan, np.nan))
                mass.append((np.nan, np.nan))
                continue
            masks = torch.stack([torch.as_tensor(mask, device=h.device),
                                 torch.as_tensor(np.isin(np.arange(len(h)), control), device=h.device)])
            mass.append((a * masks).sum(1).tolist())
            u = model.importance(h).T.expand(2, -1)
            remaining = u.masked_fill(masks, -torch.inf).softmax(1) @ h
            removal.append(model.head(remaining).flatten().tolist())
    lengths = np.array([r["codebert_bpe"] for r in census])
    groups = outcomes(annotations, lengths, scores)
    pairs = np.asarray(reliable_pairs(annotations), dtype=int).reshape(-1, 2)
    removal, mass, logits = np.asarray(removal), np.asarray(mass), np.asarray(logits)
    for group, (lo, hi) in GROUPS.items():
        included = (lengths >= lo) & (lengths <= hi) & np.isfinite(mass[:,0])
        pair_len = lengths[pairs].max(axis=1)
        v, f = pairs[(pair_len >= lo) & (pair_len <= hi) & np.isfinite(removal[pairs,0]).all(axis=1)].T
        change = (logits[v] - logits[f])[:,None] - (removal[v] - removal[f])
        groups[group].update(matched_functions=int(included.sum()), matched_pairs=len(v),
                mean_attention_repair_background=mass[included].mean(0).tolist() if included.any() else None,
                median_margin_change_repair_background=np.median(change,axis=0).tolist() if len(v) else None)
    return scores, groups


def run(dataset, method, seed):
    output, weights = (benchmark_path(tree, dataset, method, seed) for tree in ("results", "checkpoints"))
    if (output / "metrics.json").exists():
        return
    set_seed(seed)
    tokenizer = load_tokenizer("unixcoder", UNIX_BASE)
    train, valid = (FullFunctionData(dataset, name, tokenizer) for name in ("train", "valid"))
    positive_weight = class_weight(PREPARED, dataset)
    model = make_model(method, positive_weight)
    config = dict(dataset=dataset, method=method, seed=seed, epochs=EPOCHS, effective_batch_size=BATCH_SIZE,
                  learning_rate=LEARNING_RATE, warmup=WARMUP_FRACTION, positive_class_weight=positive_weight,
                  optimizer="AdamW, epsilon before bias correction", adam_epsilon=ADAM_EPSILON,
                  max_gradient_norm=MAX_GRAD_NORM,
                  threshold=.5, selection="full Valid MCC, earliest tie", window_positions=512,
                  window_batch_size=WINDOW_BATCH, context=model.context is not None, query_heads=QUERY_COUNT,
                  repair_training=model.repair_guidance, precision="BF16 autocast, FP32 optimizer and reductions",
                  attention="SDPA", activation_checkpointing=True, backbone_revision=BACKBONES["unixcoder"][1],
                  torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), host=platform.node())
    output.mkdir(parents=True, exist_ok=True)
    sampler = None
    validation_readout = None
    if model.repair_attention:
        config.update(query_heads=1, probe_mass=PROBE_MASS, probe_dropout=False,
                      auxiliary_weight="positive change in correct-class probability, detached",
                      auxiliary_gradient="importance layer only", reduction="all functions in the batch",
                      readout_precision="FP32", batching="independent shuffled functions")
        validation_readout = partial(validate_attention, annotations=dataset_rows(dataset, "valid", with_diff=True),
                                    census=read_json(RESULTS / dataset / "membership_lengths.json")["valid"])
    if model.regional_ranking:
        sampler = RepairPairBatches(train.features, BATCH_SIZE)
        config.update(query_heads=0, top_lines=TOP_LINES, top_weight=TOP_WEIGHT, region_loss_weight=RANK_WEIGHT,
                      eligible_train_pairs=len(sampler.pairs), pair_batching="eligible pairs and shuffled singletons",
                      gradient_measurement="first eligible Train batch each epoch, scoring-head parameter L2 norms")
    print(dataset, method, seed, "prepared", len(train), len(valid), flush=True)
    selected, history = fit_classifier(model, train, valid, weights, output, config, bf16=True,
                                       collator=batch_collator(model), batch_sampler=sampler,
                                       validation_readout=validation_readout,
                                       before_epoch=(lambda m, epoch: setattr(m, "measure_loss_gradients", True))
                                       if model.regional_ranking else None)
    census = read_json(RESULTS / dataset / "membership_lengths.json")
    splits = {}
    for data in (valid, FullFunctionData(dataset, "test", tokenizer)):
        name = data.split
        scores, attention, representations, seconds, peak = infer(model, data, details=name == "test" or model.regional_ranking)
        records = list(prediction_rows(data, census[name], scores))
        write_scores(output/f"{name}.csv.gz", records)
        # Repair annotations become available only after prediction files exist.
        annotations = dataset_rows(dataset, name, with_diff=True)
        groups = outcomes(annotations, [r["codebert_bpe"] for r in records], scores)
        result = dict(groups=groups, unixcoder_groups=outcomes(annotations, [r["original_bpe"] for r in records], scores),
                      inference_seconds=seconds, peak_allocated_bytes=peak)
        if model.regional_ranking:
            inspected, pairs = region_diagnostics(data, annotations, records, attention)
            write_scores(output/f"{name}_mechanisms.csv.gz", inspected)
            write_scores(output/f"{name}_pairs.csv.gz", pairs)
        elif name == "test":
            inspected = list(inspect_predictions(data, annotations, records, attention, representations,
                                                 use_context=model.context is not None))
            write_scores(output/"test_mechanisms.csv.gz", inspected)
            result["mechanisms"] = mechanism_groups(inspected, config["query_heads"])
        splits[name] = result
    guided = [f for f in train.features if f["repair"].any() and not f["repair"].all()] if model.repair_guidance else []
    preparation = {data.split:data.preparation_seconds for data in (train, valid, data)}
    write_json(output/"metrics.json", dict(selected_epoch=selected["epoch"],
               training_seconds=sum(e["training_seconds"] for e in history), preparation_seconds=preparation,
               peak_train_allocated_bytes=max(e["peak_allocated_bytes"] for e in history),
               train_windows_per_epoch=sum(len(f["lengths"]) for f in train.features),
               train_source_bpe_per_epoch=sum(f["original_bpe"] for f in train.features),
               train_guided_functions=2*len(sampler.pairs) if sampler is not None else len(guided),
               train_functions=len(train), split=splits))
    print(dataset, method, seed, "complete", splits["test"]["groups"]["overall"]["mcc"], flush=True)


def smoke(method=METHOD):
    set_seed(42)
    tokenizer = load_tokenizer("unixcoder", UNIX_BASE)
    model = make_model(method, class_weight(PREPARED, "secvuleval")).train()
    model.window_gradients = []
    opt = AdamW(model.parameters(), lr=LEARNING_RATE, eps=ADAM_EPSILON)
    parser = source_parser()
    report = {}
    for dataset in PRIORITY_DATASETS:
        model.positive_weight = class_weight(PREPARED, dataset)
        census = read_json(RESULTS/dataset/"membership_lengths.json")["train"]
        key = max(census, key=lambda r: r["codebert_bpe"])["sample_key"]
        rows = dataset_rows(dataset, "train", with_diff=True)
        by_key = {r["sample_key"]: r for r in rows}
        keys = [key]
        if model.regional_ranking or model.repair_attention:
            for v, f in reliable_pairs(rows):
                if all(0 < len(r["lines_ground_truth"]) < len(r["func"].splitlines()) for r in (rows[v], rows[f])):
                    keys.extend(k for k in (rows[v]["sample_key"], rows[f]["sample_key"]) if k not in keys)
                    break
        features = []
        for member in keys:
            row = by_key[member]
            code = row["func"]
            encoded = tokenizer(code, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
            feature = encode_source(code, encoded["input_ids"], encoded["offset_mapping"], tokenizer, parser)
            feature.update(target=row["target"], sample_key=member, repair_key=row.get("repair_key"),
                           repair=torch.tensor(np.isin(feature["line_numbers"], row["lines_ground_truth"]))
                           if row["diff_reliable"] else torch.zeros(len(feature["mass"]),dtype=torch.bool))
            features.append(feature)
        batch = batch_collator(model)(features)
        encoder_parameter = model.encoder.encoder.layer[0].attention.self.query.weight
        context_parameter = model.context.value.weight if model.context is not None else None
        prior = encoder_parameter.detach().clone()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        model.measure_loss_gradients = model.regional_ranking
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = model(to_gpu(batch, labels=True), details=True)
        result["loss"].backward()
        seen = torch.cat(model.window_gradients)
        norm = encoder_parameter.grad.norm().item()
        if model.repair_attention:
            head_norm = model.importance.weight.grad.norm().item()
        else:
            head_norm = model.head[-1].weight.grad.norm().item() if model.regional_ranking else model.queries.grad.norm().item()
        context_norm = (context_parameter.grad.norm().item() if context_parameter is not None
                        and context_parameter.grad is not None else 0)
        tokens = sum(f["original_bpe"] for f in features)
        if (len(seen) != len(batch["lengths"]) or not (seen > 0).all() or not norm > 0 or
                not math.isfinite(norm) or not head_norm > 0 or int(batch["lengths"].max()) > 512 or not math.isclose(
                    batch["mass"].sum().item(), tokens, rel_tol=1e-6)):
            raise ValueError("Full encoding or gradient coverage failed on the real long function")
        if len(batch.get("edges", [])) and not context_norm > 0:
            raise ValueError("Sparse context did not receive gradients")
        torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM, error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        model.window_gradients.clear()
        if torch.equal(prior,encoder_parameter.detach()):
            raise ValueError("The first UniXcoder layer did not update")
        report[dataset] = dict(sample_keys=keys, original_bpe=tokens, windows=len(seen),
                               windows_with_nonzero_gradient=int((seen > 0).sum()), covered_bpe=int(batch["lengths"].sum())-2*len(seen),
                               cross_window_edges=len(batch.get("edges", [])), encoder_gradient_norm=norm,
                               readout_gradient_norm=head_norm, relation_gradient_norm=context_norm,
                               seconds=perf_counter()-start, peak_allocated_bytes=torch.cuda.max_memory_allocated())
        if model.regional_ranking:
            components = {k:v.item() for k,v in result["loss_components"].items()}
            if not all(components[k] > 0 for k in ("bce_head_grad_norm","weighted_rank_head_grad_norm")):
                raise ValueError("Both objectives must reach the line scoring head")
            report[dataset].update(components)
        elif model.repair_attention:
            report[dataset].update({k:v.item() for k,v in result["loss_components"].items()})
        else:
            report[dataset].update(sample_key=key, query_gradient_norm=head_norm,
                                   guided_functions=result["guided_functions"])
        print(dataset, report[dataset], flush=True)
    write_json(RESULTS/("full_function_smoke.json" if method==METHOD else f"{method}_smoke.json"), report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=(*DATASETS, "smoke"))
    parser.add_argument("--method", choices=METHODS, default=METHOD)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    cli = parser.parse_args()
    if torch.cuda.device_count() != 1 or "4090" not in torch.cuda.get_device_name():
        raise ValueError("Select one RTX 4090")
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    smoke(cli.method) if cli.dataset == "smoke" else run(cli.dataset, cli.method, cli.seed)
