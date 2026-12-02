"""Fixed-checkpoint line readout diagnostics on the original Train and Valid splits."""
import argparse
import csv
import gzip
import json
import math

import numpy as np
import torch
from scipy.stats import rankdata, spearmanr
from scipy.special import expit

from full_function import FullFunctionData, REGIONAL_RANKING, REPAIR_ATTENTION
from full_function_experiment import PREPARED, infer, make_model, position_matched_background
from paired import UNIX_BASE, load_tokenizer
from rq_evaluation import RESULTS, reliable_pairs
from window_inputs import DATASETS, GROUPS, benchmark_path, dataset_rows
from rgcl.artifacts import read_json, write_json
from rgcl.data import class_weight
from rgcl.metrics import metrics


def extract(dataset, seed, directory, splits):
    weights = benchmark_path("checkpoints", dataset, REGIONAL_RANKING, seed)
    results = benchmark_path("results", dataset, REGIONAL_RANKING, seed)
    if not (results / "metrics.json").is_file():
        raise ValueError("A completed run with validation-selected weights is required")
    model = make_model(REGIONAL_RANKING, class_weight(PREPARED, dataset))
    model.load_state_dict(torch.load(weights / "best.pt", map_location="cpu", weights_only=True), strict=True)
    tokenizer = load_tokenizer("unixcoder", UNIX_BASE)
    for split in splits:
        data = FullFunctionData(dataset, split, tokenizer)
        for feature in data.features:
            feature.pop("repair", None)
            feature.pop("repair_key", None)
        probabilities, scores, _, seconds, peak = infer(model, data, details=True)
        keys = [r["sample_key"] for r in data.features]
        if split == "valid":
            with gzip.open(results/"valid.csv.gz", "rt") as stream:
                saved = list(csv.DictReader(stream))
            if keys != [r["sample_key"] for r in saved]:
                raise ValueError("Valid identities differ from the saved predictions")
            archived = np.asarray([float(r["probability"]) for r in saved])
            check = dict(max_absolute_error=float(np.max(np.abs(probabilities-archived))),
                         over_1e_6=int((np.abs(probabilities-archived)>1e-6).sum()),
                         changed_decisions=int(np.sum((np.asarray(probabilities)>.5)!=(archived>.5))))
            if check["over_1e_6"]:
                # Repeat identical inputs and weights to measure CUDA scatter reduction variability.
                repeat, _, _, _, _ = infer(model, data, details=False)
                check["repeat_max_absolute_error"]=float(np.max(np.abs(np.asarray(repeat)-probabilities)))
                check["repeat_over_1e_6"]=int((np.abs(np.asarray(repeat)-probabilities)>1e-6).sum())
            write_json(directory/"valid_replay.json", check)
            np.testing.assert_array_equal(np.asarray(probabilities)>.5, archived>.5)
        ends = np.cumsum([len(s) for s in scores])
        np.savez_compressed(directory/f"{split}.npz", keys=keys, ends=ends, scores=np.concatenate(scores),
                            lines=np.concatenate([f["line_numbers"] for f in data.features]),
                            probabilities=probabilities)
        print(dataset, seed, split, len(keys), "functions", seconds, "inference seconds", peak, "peak bytes", flush=True)
        del data


def top_mean(x):
    k = min(len(x), 4)
    return np.partition(x, -k)[-k:].mean()


def pool(x):
    return .75 * top_mean(x) + .25 * x.mean()


def quartiles(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    return dict(n=len(a), q25_q50_q75=np.quantile(a,[.25,.5,.75]).tolist() if len(a) else [])


def inspect(dataset,seed,split,directory):
    rows = dataset_rows(dataset,split,with_diff=True)
    pairs = reliable_pairs(rows)
    members = read_json(RESULTS/dataset/"membership_lengths.json")[split]
    with gzip.open(RESULTS.parent/"motivation"/f"{dataset}_{split}.jsonl.gz","rt") as stream:
        edits = {r["sample_key"]:r for r in map(json.loads,stream)}
    rng = np.random.default_rng(42)
    data = np.load(directory/f"{split}.npz")
    cases, facts, values = {}, [], []
    for i,(row,member,key) in enumerate(zip(rows,members,data["keys"].tolist(),strict=True)):
        if row["sample_key"] != key or member["sample_key"] != key or row["target"] != member["target"]:
            raise ValueError("Source, scores and membership differ")
    # Decompress each array once.
    line_sets = np.split(data["lines"], data["ends"][:-1])
    score_sets = np.split(data["scores"].astype(float), data["ends"][:-1])
    for row,lines,scores in zip(rows,line_sets,score_sets,strict=True):
        key = row["sample_key"]
        mask = np.isin(lines,row["lines_ground_truth"]) if row["diff_reliable"] else np.zeros(len(lines),bool)
        e, bg = scores[mask], scores[~mask]
        n, k = len(scores), min(len(scores),4)
        ranks = (rankdata(scores)-.5)/n
        high = torch.from_numpy(scores).topk(k).indices.numpy()
        source = row["func"].splitlines()
        punctuation = np.array([bool(source[j].strip()) and
                                all(c in "{}; \t" for c in source[j].strip()) for j in lines])
        # Leave at least one line for scoring; singleton functions have an identity intervention.
        drop = min(k,n-1)
        removal = high[:drop]
        random = rng.choice(n,drop,replace=False)
        soft = np.exp(scores-scores.max())
        views = dict(original=pool(scores),top=top_mean(scores),mean=scores.mean(),
                     soft=(scores @ soft)/soft.sum(),without_high=pool(np.delete(scores,removal)),
                     without_random=pool(np.delete(scores,random)),without_edits=pool(bg) if len(bg) else np.nan,
                     without_matched=np.nan)
        # Nested random subsets hold the function and encoded states fixed while changing
        # how many candidate lines enter the readout. Repeat to average sampling noise.
        if n >= 128:
            nested=np.array([[pool(scores[idx[:32]]), pool(scores[idx])] for idx in
                              (rng.choice(n,128,replace=False) for _ in range(16))])
            views["subset32"],views["subset128"]=nested.mean(0)
        else:
            views.update(subset32=np.nan,subset128=np.nan)
        eligible = bool(len(e) and len(bg))
        if eligible:
            match = position_matched_background(mask,rng)
            if match is not None:
                views["without_matched"] = pool(np.delete(scores,match))
        facts.append(dict(edit_fraction=edits[key]["edit_bpe"]/edits[key]["bpe"],eligible=eligible,
                top_punctuation=int(punctuation[high].sum()), top_count=k,
                expected_top_punctuation=k*punctuation.mean(),
                n=n,edit_n=len(e),edit_score=e.mean() if eligible else np.nan,
                bg_score=bg.mean() if eligible else np.nan, bg_top=top_mean(bg) if eligible else np.nan,
                edit_best=e.max() if eligible else np.nan,edit_percentile=ranks[mask].mean() if eligible else np.nan,
                best_percentile=ranks[mask].max() if eligible else np.nan,
                best_rank=1+int(np.sum(scores>e.max())) if eligible else np.nan,
                top_hit=bool(mask[high].any()),random_hit=1-math.comb(len(bg),k)/math.comb(n,k)))
        values.append(views)
        if split=="valid" and key in {f"primevul_paired:valid:{i}" for i in (385,386,463,464)}:
            cases[key]=[dict(line=int(lines[j])+1,score=float(scores[j]),percentile=float(ranks[j]),
                             edit=bool(mask[j]),top=bool(j in high)) for j in range(n)]
    y = np.array([r["target"] for r in rows])
    length = np.array([r["codebert_bpe"] for r in members])
    logits = {key:np.array([x[key] for x in values]) for key in values[0]}
    np.testing.assert_allclose(expit(logits["original"]), data["probabilities"], atol=2e-6,rtol=0)
    attr = {k:np.array([x[k] for x in facts]) for k in facts[0]}
    v,f = np.array(pairs).T
    output = {}
    old = benchmark_path("results",dataset,"full_function_longvul",seed)/"valid.csv.gz"
    old_negative = None
    if split=="valid" and old.is_file():
        with gzip.open(old,"rt") as stream:
            saved=list(csv.DictReader(stream))
        if [r["sample_key"] for r in saved] != [r["sample_key"] for r in rows]:
            raise ValueError("Historical Valid membership differs")
        old_negative=np.array([int(r["prediction"])==0 for r in saved])
    for group,(lo,hi) in GROUPS.items():
        inside = (length>=lo)&(length<=hi)
        pair_len = np.maximum(length[v],length[f])
        cohort = (pair_len>=lo)&(pair_len<=hi)
        paired_edits=cohort & attr["eligible"][v] & attr["eligible"][f]
        strata,interventions={},{}
        for target in (0,1):
            ix=inside & (y==target) & attr["eligible"]
            strata[str(target)]={k:quartiles(attr[k][ix]) for k in
                  ("edit_percentile","best_percentile","best_rank","edit_score","bg_score","edit_best","bg_top")}
            strata[str(target)].update(functions=int(ix.sum()),top_hits=int(attr["top_hit"][ix].sum()),
                                        expected_random_hits=float(attr["random_hit"][ix].sum()),
                                        edit_minus_bg=quartiles((attr["edit_score"]-attr["bg_score"])[ix]),
                                        edit_best_minus_bg_top=quartiles((attr["edit_best"]-attr["bg_top"])[ix]))
        for name,s in logits.items():
            eval_set=inside & np.isfinite(s)
            use=cohort & np.isfinite(s[v]) & np.isfinite(s[f])
            if not eval_set.any():
                continue
            stats=metrics(y[eval_set].tolist(),expit(s[eval_set]).tolist())
            interventions[name]=dict(n=int(eval_set.sum()),mcc=stats["mcc"],auc=stats["auc"],pr_auc=stats["auprc"],
                fp=stats["fp"],tp=stats["tp"],
                pair_count=int(use.sum()), ordered=int((s[v[use]]>s[f[use]]).sum()),
                both_correct=int(((s[v[use]]>0)&(s[f[use]]<=0)).sum()))
        subgroups = {}
        for label,use in (("two_sided",paired_edits),("small",paired_edits &
                       (np.maximum(attr["edit_fraction"][v],attr["edit_fraction"][f])<=.05))):
            margins={k:s[v[use]]-s[f[use]] for k,s in logits.items()}
            mass=logits["original"]-logits["without_edits"]
            local=np.array([.75*(np.sort(score_sets[a][np.isin(line_sets[a],rows[a]["lines_ground_truth"])])[-k:].mean()
                                -np.sort(score_sets[b][np.isin(line_sets[b],rows[b]["lines_ground_truth"])])[-k:].mean())
                                +.25*(attr["edit_score"][a]-attr["edit_score"][b])
                        for a,b in zip(v[use],f[use]) for k in [min(4,attr["edit_n"][a],attr["edit_n"][b])]])
            valid_match=np.isfinite(margins["without_matched"])
            subgroups[label]=dict(pairs=int(use.sum()), local_margin=quartiles(local),
                region_vs_function_spearman=float(spearmanr(local,margins["original"]).statistic) if len(local)>1 else None,
                top_contribution=quartiles(.75*margins["top"]),mean_contribution=quartiles(.25*margins["mean"]),
                function_margin=quartiles(margins["original"]),
                mean_top_contribution=float(np.mean(.75*margins["top"])) if use.any() else None,
                mean_mean_contribution=float(np.mean(.25*margins["mean"])) if use.any() else None,
                edit_removal_margin_change=quartiles((mass[v[use]]-mass[f[use]])[valid_match]),
                matched_removal_margin_change=quartiles((margins["original"]-margins["without_matched"])[valid_match]),
                region_removal_flips=int(((margins["original"][valid_match]>0)!=(margins["without_edits"][valid_match]>0)).sum()),
                matched_removal_flips=int(((margins["original"][valid_match]>0)!=(margins["without_matched"][valid_match]>0)).sum()),
                local_ordered=int((local>0).sum()),ordered=int((margins["original"]>0).sum()))
        fp = inside & (y==0) & (logits["original"]>0)
        fp_groups={}
        for label,ix in (("all",fp),("new_vs_previous",fp & old_negative if old_negative is not None else np.zeros(len(fp),bool))):
            fp_groups[label]=dict(n=int(ix.sum()),mean_alone_negative=int((logits["mean"][ix]<=0).sum()),
                after_high_removal_negative=int((logits["without_high"][ix]<=0).sum()),
                after_random_removal_negative=int((logits["without_random"][ix]<=0).sum()),
                top_contribution=quartiles(.75*logits["top"][ix]),mean_contribution=quartiles(.25*logits["mean"][ix]))
        subset=inside & np.isfinite(logits["subset32"]) & (y==0)
        output[group]=dict(ranks=strata,views=interventions,pairs=subgroups,false_positives=fp_groups,
            punctuation=dict(top=int(attr["top_punctuation"][inside].sum()),positions=int(attr["top_count"][inside].sum()),
                             expected_uniform=float(attr["expected_top_punctuation"][inside].sum())),
            negative_functions_with_128_lines=int(subset.sum()),subset_fpr={
                k:float((logits[k][subset]>0).mean()) if subset.any() else None
                for k in ("subset32","subset128","original")})
    write_json(directory/f"{split}_summary.json", output)
    if cases:
        write_json(directory/"valid_cases.json",cases)


def compare_historical_layouts(directory):
    """Use the same signed line scores for all archived PrimeVul source layouts."""
    from compaction import tokenized_batches
    from full_function import physical_lines

    dataset = "primevul_paired"
    layout_files = {
        "predicted": "relation_encoding_512/seed42/standard_fusion",
        "uniform": "coarse_to_fine_center_512/seed42/matched_uniform",
        "repair_oracle": "matched_oracle_512/seed42/oracle_fusion",
    }
    output = {}
    for split in ("train", "valid"):
        rows = dataset_rows(dataset, split, with_diff=True)
        membership = read_json(RESULTS / dataset / "membership_lengths.json")[split]
        cache = np.load(directory / f"{split}.npz")
        keys = [r["sample_key"] for r in rows]
        assert keys == cache["keys"].tolist() == [m["sample_key"] for m in membership]
        assert [r["target"] for r in rows] == [m["target"] for m in membership]
        line_numbers = np.split(cache["lines"], cache["ends"][:-1])
        scores = np.split(cache["scores"].astype(float), cache["ends"][:-1])
        length = np.array([m["codebert_bpe"] for m in membership])
        pairs = np.array(reliable_pairs(rows))
        with gzip.open(RESULTS.parent / "motivation" / f"{dataset}_{split}.jsonl.gz", "rt") as stream:
            edits = {r["sample_key"]: r for r in map(json.loads, stream)}
        density = np.array([np.isin(ln, row["lines_ground_truth"]).mean()
                            if row["diff_reliable"] else 0 for ln, row in zip(line_numbers, rows, strict=True)])
        small = np.array([edits[k]["edit_bpe"] / edits[k]["bpe"] <= .05 for k in keys])
        subset = pairs[(np.max(length[pairs], axis=1) >= 2041) & small[pairs].all(axis=1)
                       & ((density[pairs] > 0) & (density[pairs] < 1)).all(axis=1)]
        output[split] = {"small_ultralong_pairs": len(subset),
                         "edited_line_fraction": quartiles(density[subset.ravel()]),
                         "vulnerable_edited_line_fraction": quartiles(density[subset[:, 0]]),
                         "repaired_edited_line_fraction": quartiles(density[subset[:, 1]])}
        if split != "valid":
            continue
        # Privileged readout intervention on existing logits. Change only the
        # distribution of weight, keeping the selected mass and row count matched.
        rng = np.random.default_rng(42)
        region_views = {"uniform": [], "repair": [], "matched_background": []}
        for v, f in subset:
            for i in (v, f):
                s = scores[i]
                edit = np.isin(line_numbers[i], rows[i]["lines_ground_truth"])
                control = position_matched_background(edit, rng)
                assert control is not None
                region_views["uniform"].append(s.mean())
                for name, chosen in (("repair", edit), ("matched_background", np.isin(np.arange(len(s)), control))):
                    mass = max(.25, chosen.mean())
                    local = mass * s[chosen].mean() + (1 - mass) * s[~chosen].mean()
                    region_views[name].append(.5 * (s.mean() + local))
        y = [rows[i]["target"] for i in subset.ravel()]
        region_results = {}
        for name, s in region_views.items():
            s = np.array(s).reshape(-1, 2)
            m = metrics(y, expit(s.ravel()).tolist())
            region_results[name] = dict(pairs=len(s), ordered=int((s[:, 0] > s[:, 1]).sum()),
                                        margin=quartiles(s[:, 0] - s[:, 1]),
                                        mcc=m["mcc"], auc=m["auc"], fp=m["fp"], tp=m["tp"])
        output[split]["readout_mass_intervention"] = region_results
        historical = {}
        for name, path in layout_files.items():
            with gzip.open(RESULTS.parent / path / "valid.csv.gz", "rt") as stream:
                records = list(csv.DictReader(stream))
            historical[name] = {r["sample_key"]: r for r in records}
            assert len(records) == len(keys) and set(keys) == set(historical[name])
        tokenizer = load_tokenizer("unixcoder", UNIX_BASE)
        views = {name: [] for name in historical}
        native = {name: [] for name in historical}
        index = 0
        for batch, texts, encoded in tokenized_batches(rows, tokenizer):
            for row, text, ids, offsets in zip(batch, texts, encoded.input_ids, encoded.offset_mapping, strict=True):
                tokens, lines, weights, masses, _, _, ln, _ = physical_lines(text, offsets)
                np.testing.assert_array_equal(ln, line_numbers[index])
                for name, table in historical.items():
                    stored = table[row["sample_key"]]
                    assert (int(stored["target"]), int(stored["original_bpe"]), int(stored["codebert_bpe"])) == (
                        row["target"], len(ids), length[index])
                    selected = np.zeros(len(ids), dtype=bool)
                    for start, end in json.loads(stored["source_runs"]):
                        assert 0 <= start < end <= len(ids) and not selected[start:end].any()
                        selected[start:end] = True
                    proportion = np.bincount(lines, weights=weights * selected[tokens],
                                             minlength=len(ln)) / masses
                    assert 0 < proportion.sum() and proportion.max() < 1 + 1e-6
                    views[name].append(np.average(scores[index], weights=proportion))
                    native[name].append(float(stored["probability"]))
                index += 1
        assert index == len(rows)
        grouped = {}
        for group in ("overall", "long", "2041+"):
            lo, hi = GROUPS[group]
            members = (length >= lo) & (length <= hi)
            pair_lengths = length[pairs].max(axis=1)
            v, f = pairs[(pair_lengths >= lo) & (pair_lengths <= hi)].T
            target = np.array([row["target"] for row in rows])[members]
            report = {}
            for name in historical:
                for readout, values in (("fixed_line_mean", expit(views[name])),
                                        ("archived_trained_classifier", np.array(native[name]))):
                    m = metrics(target.tolist(), values[members].tolist())
                    report[f"{name}_{readout}"] = {
                        "auc": m["auc"], "mcc": m["mcc"], "fp": m["fp"], "tp": m["tp"],
                        "paired_ordered": int((values[v] > values[f]).sum())}
            grouped[group] = {"n": int(members.sum()), "pairs": len(v), "views": report}
        output[split]["historical_layouts"] = grouped
    write_json(directory / "historical_layout_comparison.json", output)


@torch.inference_mode()
def check_representation_pooling(dataset, seed, directory, *, source_layouts=False):
    """Hold the archived four-query representations and function classifier fixed."""
    from full_function import MATCH_WIDTH, query_weights
    from full_function_experiment import BATCH_SIZE, METHOD, batch_collator
    from paired import to_gpu
    from torch.utils.data import DataLoader

    weights = benchmark_path("checkpoints", dataset, METHOD, seed)
    model = make_model(METHOD, class_weight(PREPARED, dataset)).eval()
    model.load_state_dict(torch.load(weights / "best.pt", map_location="cpu", weights_only=True))
    data = FullFunctionData(dataset, "valid", load_tokenizer("unixcoder", UNIX_BASE))
    rows = dataset_rows(dataset, "valid", with_diff=True)
    with gzip.open(benchmark_path("results", dataset, METHOD, seed) / "valid.csv.gz", "rt") as stream:
        historical = list(csv.DictReader(stream))
    rng = np.random.default_rng(42)
    layouts = ("original", "repair", "matched_background")
    if source_layouts:
        layouts = ("original", "predicted", "uniform")
        source_tables = {}
        for name, path in (("predicted", f"relation_encoding_512/seed{seed}/standard_fusion"),
                           ("uniform", f"coarse_to_fine_center_512/seed{seed}/matched_uniform")):
            with gzip.open(RESULTS.parent / path / "valid.csv.gz", "rt") as stream:
                source_tables[name] = {r["sample_key"]: r for r in csv.DictReader(stream)}
            assert set(source_tables[name]) == {row["sample_key"] for row in historical}
    probabilities = {name + suffix: [] for name in layouts for suffix in ("", "_shared", "_shared_global")}
    changed, index = [], 0
    for batch in DataLoader(data, batch_size=BATCH_SIZE, collate_fn=batch_collator(model)):
        batch = to_gpu(batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lines = model.encode_lines(batch)
            lines = model.context(lines, batch["spans"], batch["edges"])
            counts = batch["counts"].tolist()
            keys = model.key(lines).split(counts)
            pooled = {name: [] for name in probabilities}
            for h, key in zip(lines.split(counts), keys, strict=True):
                src, annotated, archived = data.features[index], rows[index], historical[index]
                assert src["sample_key"] == annotated["sample_key"] == archived["sample_key"]
                assert src["target"] == annotated["target"] == int(archived["target"])
                p = query_weights((model.queries @ key.T) / math.sqrt(MATCH_WIDTH))
                attention = {name: p for name in layouts}
                if source_layouts:
                    token_positions, token_ids = torch.unique(src["positions"], return_inverse=True)
                    assert len(token_positions) == src["original_bpe"]
                    changed.append(True)
                    for name, table in source_tables.items():
                        record = table[src["sample_key"]]
                        assert int(record["target"]) == src["target"] and int(record["original_bpe"]) == len(token_positions)
                        selected = torch.zeros(len(token_positions), dtype=torch.bool)
                        for lo, hi in json.loads(record["source_runs"]):
                            assert 0 <= lo < hi <= len(selected) and not selected[lo:hi].any()
                            selected[lo:hi] = True
                        covered = torch.zeros_like(src["mass"]).index_add_(
                            0, src["line_ids"], src["membership"] * selected[token_ids])
                        visible = (covered / src["mass"]).to(p.device)
                        local = p * visible
                        attention[name] = .75 * p + .25 * local / local.sum(1, keepdim=True)
                        torch.testing.assert_close(attention[name].sum(1), torch.ones_like(p[:, 0]))
                else:
                    region = np.isin(src["line_numbers"], annotated["lines_ground_truth"])
                    control = position_matched_background(region, rng) if region.any() else None
                    changed.append(control is not None and annotated["diff_reliable"])
                if not source_layouts and changed[-1]:
                    edit = torch.as_tensor(region, device=p.device)
                    bg = torch.as_tensor(np.isin(np.arange(len(h)), control), device=p.device)
                    pr = p[:, edit].sum(1, keepdim=True)
                    pc = p[:, bg].sum(1, keepdim=True)
                    increment = torch.minimum((.25-pr).clamp_min(0), (1-pc).clamp_min(0))
                    for name, mask, mass in (("repair", edit, pr), ("matched_background", bg, pc)):
                        target = mass + increment
                        q = torch.where(mask, p * (target/mass), p * ((1-target)/(1-mass)))
                        torch.testing.assert_close(q.sum(1), torch.ones_like(q[:, 0]))
                        attention[name] = q
                global_mean = h.float().mean(0)
                for name, a in attention.items():
                    states = a @ h
                    pooled[name].append(states.flatten())
                    # Retain the entire original nonlinear head. Repeating the mean
                    # vector holds the input dimension fixed when all heads share it.
                    shared = states.float().mean(0)
                    pooled[name + "_shared"].append(shared.repeat(len(p)))
                    pooled[name + "_shared_global"].append(((shared + global_mean) * .5).repeat(len(p)))
                index += 1
            for name, embeddings in pooled.items():
                probabilities[name].extend(model.head(torch.stack(embeddings)).flatten().float().sigmoid().tolist())
    archived = np.array([float(r["probability"]) for r in historical])
    actual = np.array(probabilities["original"])
    np.testing.assert_array_equal(actual > .5, archived > .5)
    y = np.array([int(r["target"]) for r in historical])
    length = np.array([int(r["codebert_bpe"]) for r in historical])
    pairs = np.array(reliable_pairs(rows))
    if not source_layouts:
        with gzip.open(directory / "valid_readout_probabilities.csv.gz", "wt", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("sample_key", "target", "codebert_bpe", "eligible", *layouts))
            for i, record in enumerate(historical):
                writer.writerow((record["sample_key"], y[i], length[i], int(changed[i]),
                                 *(probabilities[name][i] for name in layouts)))
    output = {"replay_max_absolute_error": float(np.max(np.abs(actual - archived))),
              "replay_changed_decisions": int(np.sum((actual > .5) != (archived > .5)))}
    for name, (lo, hi) in GROUPS.items():
        members = (length >= lo) & (length <= hi)
        pair_lengths = length[pairs].max(axis=1)
        v, f = pairs[(pair_lengths >= lo) & (pair_lengths <= hi)].T
        views = {}
        for layout,p in probabilities.items():
            p = np.array(p)
            m = metrics(y[members].tolist(), p[members].tolist())
            views[layout] = {k:m[k] for k in ("mcc", "auc", "fp", "tp")}
            views[layout].update(ordered=int((p[v] > p[f]).sum()), pairs=len(v))
        output[name] = {"n": int(members.sum()), "eligible": int(np.asarray(changed)[members].sum()), "views": views}
    filename = "source_layout_intervention.json" if source_layouts else "representation_mass_intervention.json"
    write_json(directory / filename, output)


def compare_probe_support(dataset):
    """Compare support for repair emphasis between two fixed validation checkpoints."""
    folder = RESULTS / "line_readout" / dataset
    tables = []
    for seed in (42, 1234):
        with gzip.open(folder / f"seed{seed}" / "valid_readout_probabilities.csv.gz", "rt") as stream:
            tables.append(list(csv.DictReader(stream)))
    rows = dataset_rows(dataset, "valid", with_diff=True)
    for row, left, right in zip(rows, *tables, strict=True):
        assert left["sample_key"] == right["sample_key"] == row["sample_key"]
        assert int(left["target"]) == int(right["target"]) == row["target"]
        assert left["eligible"] == right["eligible"] and left["codebert_bpe"] == right["codebert_bpe"]
    y = np.array([row["target"] for row in rows])
    length = np.array([int(r["codebert_bpe"]) for r in tables[0]])
    eligible = np.array([r["eligible"] == "1" for r in tables[0]])
    p = {k:np.array([[float(r[k]) for r in table] for table in tables])
         for k in ("original", "repair", "matched_background")}
    pairs = reliable_pairs(rows)
    owners = np.arange(len(rows))
    for a, b in pairs:
        owners[b] = a
    result = {}
    for name in ("overall", "long", "2041+"):
        lo, hi = GROUPS[name]
        included = (length >= lo) & (length <= hi)
        active = included & eligible
        stats = {}
        for region in ("repair", "matched_background"):
            signed = (p[region] - p["original"])[:, active] * (2 * y[active] - 1)
            stats[region] = dict(mean_positive_gain=signed.clip(min=0).mean(axis=1).tolist(),
                                 fraction_benefiting=(signed > 0).mean(axis=1).tolist(),
                                 gain_spearman=float(spearmanr(*signed).statistic),
                                 cross_seed_positive_given_positive=[
                                     float((signed[1-i, signed[i] > 0] > 0).mean()) for i in (0,1)])
        # Jointly resample repair pairs; unpaired members form singleton clusters.
        _, cluster = np.unique(owners[included], return_inverse=True)
        n = int(cluster.max()) + 1
        sizes = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=2000)
        mcc = {}
        for k, prob in p.items():
            estimates = []
            for prediction in prob[:, included] > .5:
                cells = 2 * y[included] + prediction
                counts = np.stack([np.bincount(cluster[cells==c], minlength=n) for c in range(4)], axis=1)
                tn, fp, fn, tp = (sizes @ counts).astype(float).T
                den = np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
                estimates.append(np.divide(tp*tn-fp*fn, den, out=np.zeros_like(den), where=den>0))
            mcc[k] = np.array(estimates)
        result[name] = dict(samples=int(included.sum()), eligible=int(active.sum()), clusters=n, support=stats,
                repair_minus_original_mcc_ci=np.quantile(mcc["repair"] - mcc["original"], [.025,.975], axis=1).T.tolist(),
                repair_minus_background_mcc_ci=np.quantile(mcc["repair"] - mcc["matched_background"], [.025,.975], axis=1).T.tolist())
    write_json(folder / "valid_probe_support.json", result)


@torch.inference_mode()
def check_candidate_count(dataset, seed):
    """Change the number of available lines while holding all encoded states fixed."""
    from full_function_experiment import BATCH_SIZE, batch_collator
    from paired import to_gpu
    from torch.utils.data import DataLoader

    weights = benchmark_path("checkpoints", dataset, REPAIR_ATTENTION, seed)
    output = benchmark_path("results", dataset, REPAIR_ATTENTION, seed)
    with gzip.open(output / "valid.csv.gz", "rt") as stream:
        archived = list(csv.DictReader(stream))
    model = make_model(REPAIR_ATTENTION, class_weight(PREPARED,dataset)).eval()
    model.load_state_dict(torch.load(weights / "best.pt", weights_only=True, map_location="cpu"))
    data = FullFunctionData(dataset, "valid", load_tokenizer("unixcoder", UNIX_BASE))
    rng = np.random.default_rng(42)
    rows, original = [], []
    for batch in DataLoader(data, batch_size=BATCH_SIZE, collate_fn=batch_collator(model)):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = model(to_gpu(batch), details=True)
        start = len(original)
        original.extend(result["probability"].tolist())
        for i, h in enumerate(result["line_states"], start):
            row = archived[i]
            assert row["sample_key"] == data.features[i]["sample_key"] and int(row["target"]) == data.features[i]["target"]
            if len(h) < 128 or int(row["codebert_bpe"]) < 2041:
                continue
            idx = torch.as_tensor(np.stack([rng.choice(len(h), 128, replace=False) for _ in range(16)]), device=h.device)
            u = model.importance(h).flatten()
            probs = {}
            for size in (32,128):
                selected = idx[:, :size]
                z = torch.bmm(u[selected].softmax(1).unsqueeze(1), h[selected]).squeeze(1)
                probs[size] = model.head(z).mean().sigmoid().item()
            rows.append((int(row["target"]), probs[32], probs[128], original[i]))
    reference = np.array([float(r["probability"]) for r in archived])
    np.testing.assert_array_equal(np.array(original) > .5, reference > .5)
    y, *views = zip(*rows, strict=True)
    result = {name:metrics(y, p) for name,p in zip(("32", "128", "all"), views, strict=True)}
    result.update(eligible=len(rows), total_valid=len(archived), repeats=16, seed=42,
                  max_replay_probability_error=float(np.max(np.abs(reference-original))))
    write_json(output / "valid_candidate_count.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("seed", type=int)
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--historical-layouts", action="store_true")
    parser.add_argument("--representation-pooling", action="store_true")
    parser.add_argument("--source-layouts", action="store_true")
    parser.add_argument("--compare-support", action="store_true")
    parser.add_argument("--candidate-count", action="store_true")
    parser.add_argument("--splits", nargs="+", choices=("train","valid"), default=("valid","train"))
    args = parser.parse_args()
    folder = RESULTS/"line_readout"/args.dataset/f"seed{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    if args.candidate_count:
        check_candidate_count(args.dataset, args.seed)
    elif args.compare_support:
        compare_probe_support(args.dataset)
    elif args.source_layouts:
        if args.dataset != "primevul_paired":
            parser.error("Matched source layouts are available for PrimeVul")
        check_representation_pooling(args.dataset, args.seed, folder, source_layouts=True)
    elif args.representation_pooling:
        check_representation_pooling(args.dataset, args.seed, folder)
    elif args.historical_layouts:
        if (args.dataset, args.seed) != ("primevul_paired", 42):
            parser.error("The historical comparison uses the matched PrimeVul Seed 42 layouts")
        compare_historical_layouts(folder)
    elif args.analyze:
        for split in args.splits:
            inspect(args.dataset,args.seed,split,folder)
    else:
        extract(args.dataset, args.seed, folder,args.splits)
