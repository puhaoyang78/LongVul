"""Train the repair-guided LongVul on the fixed RGCL data releases."""
import argparse
from functools import partial
from itertools import combinations
from statistics import mean
from time import perf_counter

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score
import torch
from transformers import set_seed

import coarse_to_fine as pipeline
from coarse_encoding import QUERY_HEADS, CoarseClassifier, collate_blocks, repair_block_distribution, repair_block_mass
from coarse_retrieval import center_blocks
from compaction import BUDGET
from locator_quality import load_context_encoder
from matched_oracle_experiment import predicted_config
from paired import UNIX_BASE, load_tokenizer, to_gpu
from predicted_diff import load_sources
from repair_oracle import EDIT_TYPES, GAP_TYPES, line_edits, map_edits
from rq_evaluation import RESULTS
from window_inputs import DATASETS, GROUPS, SEEDS, benchmark_path, dataset_rows
from rgcl.artifacts import read_json, write_json
from rgcl.metrics import metrics

METHOD = "longvul_repair_guided"
CONTEXT_BUDGET = 96
HEAD_PAIRS = tuple(combinations(range(QUERY_HEADS),2))


def reliable_annotations(rows,sources,annotations):
    sources_by_key = {r["sample_key"]:(r["target"],s) for r,s in zip(rows,sources,strict=True)}
    results = []
    for row,native,src in zip(rows,annotations,sources,strict=True):
        if (row["sample_key"],row["target"])!=(native["sample_key"],native["target"]):
            raise ValueError("RGCL supervision order differs from input membership")
        if not native["diff_reliable"]:
            results.append({kind:[] for kind in (*EDIT_TYPES,*GAP_TYPES)})
            continue
        other_label,other = sources_by_key[native["repair_key"]]
        if other_label==row["target"]:
            raise ValueError("Invalid labels on a reliable repair link")
        side = 1-row["target"]
        before,after = (other,src) if side else (src,other)
        lines = [r.code.splitlines(keepends=True) for r in (before,after)]
        results.append(map_edits(lines[side],src.offsets,line_edits(*lines),side))
    return results


def attached_repair_views(data,repair_views,oracle_scores):
    actual = []
    for predicted,guided,rank in zip(data.examples,repair_views.examples,oracle_scores,strict=True):
        paired = rank.any() and not torch.equal(predicted["fixed"][0],guided["fixed"][0])
        if paired:
            predicted["repair_view"] = guided
        actual.append(guided if paired else predicted)
    return actual


def prepare_train(split,index,tokenizer,annotations):
    start = perf_counter()
    heads = []
    features,ranks,scoring = pipeline.score_coarse(index,split,"global",head_scores=heads)
    predicted,predicted_seconds = pipeline.fine_data(split,features,ranks,tokenizer,CONTEXT_BUDGET)
    oracle_scores = pipeline.oracle_block_scores(split,annotations)
    guided,_ = pipeline.fine_data(split,features,oracle_scores,tokenizer,CONTEXT_BUDGET)
    examples = attached_repair_views(predicted,guided,oracle_scores)
    seconds = perf_counter()-start
    extra = [r["repair_view"] for r in predicted.examples if "repair_view" in r]
    cost = dict(primary_seconds=predicted_seconds,functions=len(predicted),dual_functions=len(extra),
                scored_repair_functions=sum(bool(p.any()) for p in oracle_scores),
                predicted_positions=sum(r["length"] for r in predicted.examples),
                additional_repair_positions=sum(r["length"] for r in extra),
                total_encoder_views_per_epoch=len(predicted)+len(extra))
    return (predicted,ranks,scoring,seconds),examples,heads,cost


def measure(values):
    values = [v for v in values if v is not None]
    return dict(functions=len(values),mean=mean(values) if values else None)


def head_agreement(heads,ends,source):
    ranked = rankdata(heads,axis=1)
    agreements,overlaps = [],[]
    blocks = list(zip([0,*ends[:-1]],ends))
    picks = ([set(center_blocks(blocks,np.argsort(-head,kind="stable"),CONTEXT_BUDGET)[1]) for head in heads]
             if len(source.ids)>BUDGET else None)
    for a,b in HEAD_PAIRS:
        x,y = ranked[a],ranked[b]
        agreements.append(float(np.corrcoef(x,y)[0,1]) if x.std()>0 and y.std()>0 else None)
        if picks is not None:
            first,second = picks[a],picks[b]
            overlaps.append(len(first&second)/len(first|second))
        else:
            overlaps.append(None)
    return agreements,overlaps


def index_diagnostics(split,edits,reliable,ranks,heads):
    results = []
    for source,ends,edit,known,p,per_head in zip(split.sources,split.ends,edits,reliable,ranks,heads,strict=True):
        y = repair_block_mass(source,ends,edit,EDIT_TYPES).numpy()>0
        supervision = repair_block_mass(source,ends,edit,(*EDIT_TYPES,*GAP_TYPES)).numpy()>0
        ratio = float(p[supervision].mean()/max(1e-12,float(p[~supervision].mean()))) if (
            known and supervision.any() and not supervision.all()) else None
        corr,overlap = head_agreement(per_head,ends,source)
        results.append((known,p,y,corr,overlap,ratio))
    return results


def diagnostics(split,examples,edits,reliable,census,index_rows=None,scores=None):
    coverage = list(pipeline.retrieval_quality_rows(split,(r["layout"] for r in examples),edits))
    sizes = [r["codebert_bpe"] for r in census]
    result = {}
    for name,(lo,hi) in GROUPS.items():
        group = [i for i,n in enumerate(sizes) if lo<=n<=hi]
        stats = pipeline.retrieval_quality([coverage[i] for i in group])
        stats["reliable_annotations"] = sum(reliable[i] for i in group)
        if index_rows is not None:
            records = [index_rows[i] for i in group]
            labels = [r[2] for r in records if r[0]]
            if labels:
                labels = np.concatenate(labels)
                ranked = np.concatenate([r[1] for r in records if r[0]])
                stats["block_ap"] = (float(average_precision_score(labels,ranked))
                                     if 0<labels.sum()<len(labels) else None)
                stats["annotated_blocks"] = len(labels)
                stats["actual_edit_blocks"] = int(labels.sum())
            stats.update(head_spearman=measure(measure(r[3])["mean"] for r in records),
                         head_center_jaccard=measure(measure(r[4])["mean"] for r in records),
                         head_pairs={f"{a+1}-{b+1}":dict(spearman=measure(r[3][j] for r in records),
                                     center_jaccard=measure(r[4][j] for r in records))
                                     for j,(a,b) in enumerate(HEAD_PAIRS)},
                         repair_background_ratio=measure(r[5] for r in records))
        if scores is not None:
            cases = {"complete":[],"partial":[],"omitted":[]}
            for i in group:
                total,kept,*_ = coverage[i]
                if not reliable[i] or not total:
                    continue
                status = "complete" if kept==total else "partial" if kept else "omitted"
                cases[status].append(i)
            stats["detection_by_visibility"] = {status:dict(
                metrics([split.rows[i]["target"] for i in indices],[scores[i] for i in indices]),
                positive=sum(split.rows[i]["target"] for i in indices)) if indices else dict(samples=0,positive=0)
                for status,indices in cases.items()}
        result[name] = stats
    return result


def after_predictions(dataset,split,data,scores,ranks,heads):
    rows = dataset_rows(dataset,"test",with_diff=True)
    edits = reliable_annotations(split.rows,split.sources,rows)
    reliable = [r["diff_reliable"] for r in rows]
    census = read_json(RESULTS/dataset/"membership_lengths.json")["test"]
    index_rows = index_diagnostics(split,edits,reliable,ranks,heads)
    return diagnostics(split,data.examples,edits,reliable,census,index_rows,scores)


def experiment_config(dataset,seed,index_epoch):
    return dict(predicted_config(seed),dataset=dataset,method=METHOD,repair_weight=1.,
                index_objective="function BCE + relative repair margin",repair_margin=2.,
                task_conditioned_query=True,head_reduction="equal mean and normalized max",
                index_selected_epoch=index_epoch,indexer_checkpoint="coarse/block_index/best.pt",
                train_views="predicted and distinct repair-guided, equal BCE per function",
                eval_views="predicted only",
                split_functions=dict(zip(("train","valid","test"),DATASETS[dataset],strict=True)))


def run(dataset,seed):
    area,weights = [benchmark_path(tree,dataset,METHOD,seed) for tree in ("results","checkpoints")]
    if (area/"metrics.json").is_file():
        return
    tokenizer = load_tokenizer("unixcoder",UNIX_BASE)
    encoder = load_context_encoder().requires_grad_(False)
    splits = {name:pipeline.load_split(name,tokenizer,dataset=dataset,encoder=encoder) for name in ("train","valid")}
    train = splits["train"]
    annotation_rows = dataset_rows(dataset,"train",with_diff=True)
    annotations = reliable_annotations(train.rows,train.sources,annotation_rows)
    index_fit = pipeline.fit_repair_indexer(train,splits["valid"],seed,"block_index",area/"coarse",weights/"coarse",
                                          annotations=annotations,dataset=dataset,relative_repair=True)
    index = CoarseClassifier(768,"joint",relative_repair=True)
    index.load_state_dict(torch.load(weights/"coarse"/"block_index"/"best.pt",map_location="cpu",weights_only=True))
    index = index.cuda().eval().requires_grad_(False)
    config = experiment_config(dataset,seed,index_fit["selected_epoch"])
    main,alternate,heads,view_cost = prepare_train(train,index,tokenizer,annotations)
    validation = pipeline.prepare_fine_inputs(splits["valid"],index,tokenizer,config)
    reliable = [r["diff_reliable"] for r in annotation_rows]
    census = read_json(RESULTS/dataset/"membership_lengths.json")["train"]
    if any((a["sample_key"],a["target"])!=(b["sample_key"],b["target"]) for a,b in zip(census,train.rows,strict=True)):
        raise ValueError("Train length reference differs from input membership")
    index_rows = index_diagnostics(train,annotations,reliable,main[1],heads)
    write_json(area/"train_repair_diagnostics.json",dict(compute=view_cost,
        predicted=diagnostics(train,main[0].examples,annotations,reliable,census,index_rows),
        guided_when_distinct=diagnostics(train,alternate,annotations,reliable,census)))
    del alternate,heads,index_rows,annotation_rows,annotations
    return pipeline.fit_frozen_fine(tokenizer,index,config,area,weights,cached=splits,coarse_encoder=encoder,
                                    prepared={"train":main,"valid":validation},posthoc=partial(after_predictions,dataset))


def smoke():
    set_seed(42)
    dataset = "primevul_paired"
    tokenizer = load_tokenizer("unixcoder",UNIX_BASE)
    rows = dataset_rows(dataset,"train",with_diff=True)
    candidates = [i for i in range(0,len(rows),2) if min(len(r["func"]) for r in rows[i:i+2])>=4800]
    candidates.sort(key=lambda i:sum(len(r["func"]) for r in rows[i:i+2]))
    rows = rows[candidates[0]:candidates[0]+2]
    sources = load_sources(rows,tokenizer)
    windows = [pipeline.encoder_window_ends(s) for s in sources]
    ends = pipeline.cuts_for(sources,None,False)
    encoder = load_context_encoder().requires_grad_(False)
    vectors,cost = pipeline.encode_blocks(encoder,sources,tokenizer,windows,ends)
    del encoder
    split = pipeline.SourceSplit(rows,sources,windows,ends,vectors,cost,0.)
    annotations = reliable_annotations(rows,sources,rows)
    targets = [repair_block_distribution(s,e,a) for s,e,a in zip(sources,ends,annotations,strict=True)]
    block_data = pipeline.BlockData(rows,ends,vectors,targets)
    index = CoarseClassifier(768,"joint",1.,relative_repair=True).cuda().train()
    optimizer = torch.optim.AdamW(index.parameters(),lr=2e-5)
    report = index(to_gpu(collate_blocks([block_data[i] for i in range(len(rows))]),labels=True))
    report["loss"].backward()
    task_grad = index.indexer.task_query.grad.norm().item()
    optimizer.step()
    if not task_grad>0 or not index.indexer.task_query.detach().ne(0).any():
        raise ValueError("Task query did not update")
    del optimizer
    index.eval().requires_grad_(False)
    config = experiment_config(dataset,42,1)
    train,_,_,counts = prepare_train(split,index,tokenizer,annotations)
    valid,*_ = pipeline.prepare_fine_inputs(split,index,tokenizer,config)
    model = pipeline.fine_classifier(tokenizer,config).train()
    dual = model.collator(train[0].examples)
    if len(dual["fixed"])<=len(rows) or len(dual["labels"])!=len(rows):
        raise ValueError("Real Train smoke inputs did not exercise the second view")
    single = model.collator(valid.examples)
    if "repair_owners" in single or len(single["fixed"])!=len(rows):
        raise ValueError("Validation received a privileged view")
    torch.cuda.reset_peak_memory_stats()
    fit = model(to_gpu(dual,labels=True))
    fit["loss"].backward()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    torch.optim.AdamW(model.parameters(),lr=2e-5).step()
    model.eval()
    with torch.no_grad():
        inferred = model(to_gpu(single))
    if not grad.item()>0 or inferred["probability"].shape!=(len(rows),) or max(dual["lengths"]).item()>512:
        raise ValueError("Fine budget, optimizer gradient or predicted inference failed")
    write_json(RESULTS/"repair_guided_smoke.json",dict(task_query_gradient_norm=task_grad,
        region_loss=float(report["loss_components"]["train_relative_repair"].detach()),
        fine_gradient_norm=grad.item(),inference_functions=len(rows),train=counts,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),samples=[r["sample_key"] for r in rows]))
    print("Repair-guided LongVul real GPU smoke passed",counts,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",choices=(*DATASETS,"smoke"))
    parser.add_argument("--seed",type=int,default=42,choices=SEEDS)
    args = parser.parse_args()
    if torch.cuda.device_count()!=1 or "4090" not in torch.cuda.get_device_name():
        raise ValueError("Select one RTX 4090")
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    smoke() if args.dataset=="smoke" else run(args.dataset,args.seed)
