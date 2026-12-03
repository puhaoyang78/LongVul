"""Function classification adapters for ModernBERT, LeanCode, and XLNetVD."""
import argparse
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, set_seed

from vendor.LongVul.syntax import source_parser
from benchmark.training import AdamW, BATCH_SIZE, classifier_config, fit_classifier, predict, to_gpu, train_epoch
from benchmark.evaluation import RESULTS, write_scores
from benchmark.data import BASE, BASELINE_WEIGHTS, DATASETS, SEEDS, benchmark_path, dataset_rows
from vendor.rgcl.artifacts import read_json, write_json
from vendor.rgcl.metrics import metrics
from vendor.LeanCode.adapter import LeanDetector, categories, select_tokens, train_only_lexicon
from vendor.ModernBERT.adapter import ModernBertDetector
from vendor.XLNetVD.adapter import RatioBatches, SYMBOLS, UPSTREAM_REVISION, XLNetDetector, xlnet_optimizer

LENGTHS = {"modernbert":2048,"leancode":512,"xlnetvd":768}
MODERNBERT_PROFILE = RESULTS / "modernbert_cost.json"
MODERNBERT_MICRO = 4


class FunctionData(Dataset):
    def __init__(self,rows,tokenizer,method,lexicon=None,*,max_positions=None):
        self.rows = rows
        self.targets = torch.tensor([r["target"] for r in rows])
        self.ids = []
        parser = source_parser() if lexicon is not None else None
        length = max_positions or LENGTHS[method]
        for i in range(0,len(rows),48):
            texts = [r["func"] for r in rows[i:i+48]]
            if method=="modernbert":
                batch = tokenizer(texts,add_special_tokens=True,max_length=length,truncation=True,
                                  return_attention_mask=False,verbose=False)
                self.ids.extend(torch.tensor(ids) for ids in batch["input_ids"])
                continue
            encode = texts if method!="xlnetvd" else [" ".join(SYMBOLS.sub(r" \1 ",x).split()) for x in texts]
            batch = tokenizer(encode,add_special_tokens=False,return_attention_mask=False,
                              return_offsets_mapping=parser is not None,verbose=False)
            for j,ids in enumerate(batch["input_ids"]):
                offsets = batch["offset_mapping"][j] if parser is not None else None
                if lexicon is not None and len(ids)>length-2:
                    ids = select_tokens(texts[j], ids, offsets, parser, lexicon, length-2)
                body = ids[:length-2]
                tokens = (body+[tokenizer.sep_token_id,tokenizer.cls_token_id] if method=="xlnetvd" else
                          [tokenizer.cls_token_id,*body,tokenizer.sep_token_id])
                self.ids.append(torch.tensor(tokens))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        return self.ids[index],self.targets[index]


def collate(tokens,pad,*,pad_multiple=1):
    ids,labels = zip(*tokens,strict=True)
    attention = pad_sequence([torch.ones_like(a,dtype=torch.bool) for a in ids],batch_first=True)
    input_ids = pad_sequence(ids,batch_first=True,padding_value=pad)
    extra = -input_ids.shape[1] % pad_multiple
    if extra:
        input_ids = F.pad(input_ids,(0,extra),value=pad)
        attention = F.pad(attention,(0,extra),value=False)
    return dict(input_ids=input_ids,attention_mask=attention,labels=torch.stack(labels))


def build_classifier(method,prior):
    if method=="leancode":
        model = LeanDetector()
    elif method=="modernbert":
        model = ModernBertDetector()
    else:
        model = XLNetDetector(prior)
    return model.cuda()


def measure_modernbert(rows,tokenizer,positions):
    from functools import partial

    set_seed(42)
    data = FunctionData(rows,tokenizer,"modernbert",max_positions=positions)
    if any(len(ids)!=positions for ids in data.ids):
        raise ValueError("Use real Train functions reaching both ModernBERT budgets")
    collator = partial(collate,pad=tokenizer.pad_token_id,pad_multiple=8)
    loader = DataLoader(data,batch_size=MODERNBERT_MICRO,collate_fn=collator)
    model = build_classifier("modernbert",None).train()
    before = model.model.classifier.weight.detach().clone()
    optimizer = AdamW(model.parameters(),lr=2e-5)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,lambda _:1.)
    train_epoch(model,loader,optimizer,scheduler,bf16=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    seconds = []
    for _ in range(3):
        start = perf_counter()
        train_epoch(model,loader,optimizer,scheduler,bf16=True)
        torch.cuda.synchronize()
        seconds.append(perf_counter()-start)
    if torch.equal(before,model.model.classifier.weight.detach()):
        raise ValueError("ModernBERT native classification head did not update")
    allocated,reserved = torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()
    batch = to_gpu(next(iter(loader)),labels=True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
        with torch.autocast("cuda",dtype=torch.bfloat16):
            model(batch)["loss"].backward()
    kernels = sorted({event.key for event in trace.key_averages() if "_scaled_dot_product_" in event.key})
    if not any(any(k in event for k in ("efficient","flash","cudnn")) for event in kernels) or any(
        "attention_math" in event for event in kernels):
        raise ValueError(f"ModernBERT did not use fused attention end-to-end: {kernels}")
    return dict(positions=positions,examples=len(rows),optimizer_steps=len(rows)//BATCH_SIZE,
                timed_seconds=seconds,examples_per_second=len(rows)/median(seconds),
                positions_per_second=len(rows)*positions/median(seconds),peak_allocated_bytes=allocated,
                peak_reserved_bytes=reserved,sdpa_operators=kernels)


def profile_modernbert(dataset):
    import gc

    root = BASELINE_WEIGHTS/"modernbert"
    tokenizer = AutoTokenizer.from_pretrained(root,local_files_only=True,use_fast=True)
    rows = dataset_rows(dataset,"train")
    examples = sorted(rows,key=lambda r:-len(r["func"]))[:4*BATCH_SIZE]
    trials = {}
    for width in (1024,2048):
        try:
            result = measure_modernbert(examples,tokenizer,width)
        except torch.cuda.OutOfMemoryError as error:
            result = dict(positions=width,error=str(error))
        trials[str(width)] = result
        print(dataset,"ModernBERT cost",width,result,flush=True)
        gc.collect()
        torch.cuda.empty_cache()
    selected = next((n for n in (2048,1024) if "error" not in trials[str(n)]),None)
    if selected is None:
        raise ValueError("Neither ModernBERT length fits the matched effective batch")
    write_json(MODERNBERT_PROFILE,dict(dataset=dataset,split="train",trials=trials,selected_positions=selected,
               selection="Prefer 2048 if the matched BF16 training budget fits; otherwise use 1024",
               pretrained_revision=(root/"revision.txt").read_text().strip(),gpu=torch.cuda.get_device_name(),
               torch=torch.__version__,micro_batch=MODERNBERT_MICRO,effective_batch=BATCH_SIZE,
               sample_keys=[r["sample_key"] for r in examples]))


def run(dataset,method,seed,*,smoke_only=False):
    from functools import partial
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    area,weights = [benchmark_path(tree,dataset,method,seed) for tree in ("results","checkpoints")]
    if not smoke_only and (area/"metrics.json").exists():
        return
    root = BASE if method=="leancode" else BASELINE_WEIGHTS/method
    tokenizer = AutoTokenizer.from_pretrained(root,local_files_only=True,use_fast=method!="xlnetvd")
    rows = dataset_rows(dataset,"train")
    prior = sum(r["target"] for r in rows)/len(rows)
    modern = method=="modernbert"
    length = read_json(MODERNBERT_PROFILE)["selected_positions"] if modern and not smoke_only else LENGTHS[method]
    collator = partial(collate,pad=tokenizer.pad_token_id,pad_multiple=8 if modern else 1)
    micro = MODERNBERT_MICRO if modern else BATCH_SIZE
    epochs = 15 if method=="xlnetvd" else 16
    amp = method!="leancode"
    eval_amp = modern
    model_factory = partial(build_classifier,method,prior)
    set_seed(seed)
    model = model_factory()
    optimizer = xlnet_optimizer if method=="xlnetvd" else None
    config = dict(classifier_config(method),dataset=dataset,seed=seed,epochs=epochs,
                  model=str(root),max_positions=length,train_micro_batch=micro,
                  precision="BF16 autocast" if amp else "FP32 eager",
                  eval_precision="BF16 autocast" if eval_amp else "FP32 eager")
    if modern:
        config.update(length=length,pretrained_revision=(root/"revision.txt").read_text().strip(),
                      model_id="answerdotai/ModernBERT-base",attention="sdpa",pad_multiple=8,
                      reference_compile=False,loss="native two-class cross entropy")
    elif method=="xlnetvd":
        config.update(pretrained_revision=(root/"revision.txt").read_text().strip(),
                      upstream_revision=UPSTREAM_REVISION.read_text().strip(),
                      optimizer="torch AdamW",encoder_weight_decay=.01,head_learning_rate=6e-4,eps=1e-6,
                      loss="BCE + 0.25 hard-negative ranking, warmed over two epochs",
                      train_sampler="RGCL prevalence stratified, all training members")
    if method!="leancode":
        write_json(area/"initialization.json",model.audit)
    if smoke_only:
        model.train()
        start = perf_counter()
        indices = sorted(range(len(rows)),key=lambda i:len(rows[i]["func"]),reverse=True)
        examples = [rows[indices[0]]] if micro==1 else [rows[indices[0]],next(r for r in rows if r["target"]!=rows[indices[0]]["target"])]
        data = FunctionData(examples,tokenizer,method,max_positions=length)
        step = (optimizer(model) if optimizer else torch.optim.AdamW(model.parameters(),lr=2e-5))
        batch = to_gpu(collator([data[i] for i in range(len(data))]),labels=True)
        torch.cuda.reset_peak_memory_stats()
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=amp):
            loss = model(batch)["loss"]
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        if not grad.item()>0:
            raise ValueError("Zero GPU smoke gradient")
        step.step()
        smoke_extra = {}
        if method=="leancode":
            lexicon = train_only_lexicon(model,examples,tokenizer)
            compressed = FunctionData(examples,tokenizer,method,lexicon)
            if not lexicon or not all(len(ids)<=512 for ids in compressed.ids):
                raise ValueError("Train-only token weights did not produce budgeted LeanCode inputs")
            smoke_extra = dict(lexicon_entries=len(lexicon),compressed_positions=list(map(len,compressed.ids)))
        write_json(area/"smoke.json",dict(loss=loss.item(),gradient_norm=grad.item(),
             positions=batch["attention_mask"].sum(1).tolist(),peak_bytes=torch.cuda.max_memory_allocated(),
             seconds=perf_counter()-start,**smoke_extra))
        return
    del model
    lexicon,teacher_cost = None,0.
    if method=="leancode":
        start = perf_counter()
        cache = weights/"lean_token_weights.json"
        if not cache.exists():
            set_seed(seed)
            teacher = model_factory()
            teacher_train = FunctionData(rows,tokenizer,method)
            _, history = fit_classifier(teacher,teacher_train,teacher_train,weights/"teacher",area/"teacher",
                                        dict(config,selection="Train MCC (teacher only)"),collator=collator)
            lexicon = train_only_lexicon(teacher,rows,tokenizer)
            write_json(cache,dict(entries=[[k,t,v] for (k,t),v in lexicon.items()],
                       teacher_seconds=perf_counter()-start))
            del teacher, teacher_train
        bank = read_json(cache)
        teacher_cost = bank["teacher_seconds"]
        lexicon = {(k,t):v for k,t,v in bank["entries"]}
        config.update(importance="mean Train-only last-layer CLS attention by (C/C++ statement category, BPE)",
                      teacher="CodeBERT full 512-token Train-only fit",reduction="remove lowest scores to fit 510 body BPE")
    start = perf_counter()
    train = FunctionData(rows,tokenizer,method,lexicon,max_positions=length)
    prep = {"train":perf_counter()-start}
    del rows
    start = perf_counter()
    valid = FunctionData(dataset_rows(dataset,"valid"),tokenizer,method,lexicon,max_positions=length)
    prep["valid"] = perf_counter()-start
    set_seed(seed)
    model = model_factory()
    def before_epoch(current,epoch):
        current.rank_weight = .25*min(1.,epoch/2.)
    selected,history = fit_classifier(model,train,valid,weights,area,config,micro_batch=micro,bf16=amp,
                                      collator=collator,epochs=epochs,optimizer_factory=optimizer,
                                      batch_sampler=RatioBatches(train.targets) if optimizer else None,
                                      before_epoch=before_epoch if optimizer else None,eval_bf16=eval_amp)
    result = dict(selected_epoch=selected["epoch"],training_seconds=sum(r["training_seconds"] for r in history)+teacher_cost,
                  teacher_seconds=teacher_cost,peak_train_allocated_bytes=max(r["peak_allocated_bytes"] for r in history),
                  preparation_seconds=prep,split={})
    del train
    for fold in ("valid","test"):
        if fold=="test":
            start = perf_counter()
            data = FunctionData(dataset_rows(dataset,"test"),tokenizer,method,lexicon,max_positions=length)
            prep[fold] = perf_counter()-start
        else:
            data = valid
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        scores = predict(model,DataLoader(data,batch_size=micro,collate_fn=collator),bf16=eval_amp)
        seconds = perf_counter()-start
        score = metrics(data.targets.tolist(),scores)
        if fold=="valid" and score!=selected["validation"]:
            raise ValueError("Selected checkpoint did not reproduce Valid MCC")
        write_scores(area/f"{fold}.csv.gz",[dict(sample_key=r["sample_key"],target=r["target"],
                    probability=p,prediction=int(p>.5),encoded_positions=len(ids)) for r,p,ids in
                    zip(data.rows,scores,data.ids,strict=True)])
        result["split"][fold] = dict(groups=dict(overall=score),inference_seconds=seconds,
                                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                        coverage=dict(plm_windows=len(data)))
    write_json(area/"metrics.json",result)
    print(dataset,method,seed,"complete",result["split"]["test"]["groups"]["overall"]["mcc"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset",choices=DATASETS)
    parser.add_argument("method",choices=LENGTHS)
    parser.add_argument("--seed",type=int,default=42,choices=SEEDS)
    parser.add_argument("--smoke-only",action="store_true")
    parser.add_argument("--profile-lengths",action="store_true")
    args = parser.parse_args()
    if args.profile_lengths:
        if args.method!="modernbert" or args.smoke_only or torch.cuda.device_count()!=1 or "4090" not in torch.cuda.get_device_name():
            parser.error("The ModernBERT cost comparison needs a single RTX 4090")
        torch.set_num_threads(4)
        profile_modernbert(args.dataset)
    else:
        run(args.dataset,args.method,args.seed,smoke_only=args.smoke_only)
