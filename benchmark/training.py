"""Shared optimization and validation-MCC checkpoint selection."""
import gc
import math
import platform
from time import perf_counter

import torch
import transformers
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from benchmark.data import BASE
from vendor.rgcl.artifacts import write_json
from vendor.rgcl.config import ADAM_EPSILON, BATCH_SIZE, EPOCHS, LEARNING_RATE, MAX_GRAD_NORM, MAX_LENGTH, WARMUP_FRACTION
from vendor.rgcl.metrics import metrics
from vendor.rgcl.model import load_tokenizer
from vendor.rgcl.training import AdamW, load_training_state, restore_rng, save_training_state


def to_gpu(batch, *, labels=False):
    return {k: v.cuda() for k, v in batch.items() if labels or k != "labels"}

def train_epoch(model, loader, optimizer, scheduler, *, bf16=False):
    model.train()
    losses = []
    components = {}
    counts = {}
    accumulation = BATCH_SIZE // (loader.batch_size or loader.batch_sampler.batch_size)
    for i, batch in enumerate(loader):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            report = model(to_gpu(batch, labels=True))
            loss = report["loss"]
        if accumulation == 1:
            loss.backward()
        else:
            group_first = i//accumulation * BATCH_SIZE
            group_size = min(BATCH_SIZE, len(loader.dataset)-group_first)
            (loss * (len(batch["labels"])/group_size)).backward()
        if (i+1) % accumulation == 0 or i+1 == len(loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
        losses.append(loss.detach())
        for name, value in report.get("loss_components", {}).items():
            components.setdefault(name, []).append(value.detach())
        for name, value in report.get("batch_counts", {}).items():
            counts.setdefault(name, []).append(value.detach())
    result = dict(train_loss=torch.stack(losses).mean().item())
    result.update({name: torch.stack(values).mean().item() for name, values in components.items()})
    result.update({name: torch.stack(values).sum().item() for name, values in counts.items()})
    return result


@torch.inference_mode()
def predict(model, loader, *, bf16=False):
    model.eval()
    scores = []
    for batch in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            report = model(to_gpu(batch))
        probability = report["logits"].float().sigmoid() if bf16 else report["probability"]
        scores.extend(probability.tolist())
    return scores


def fit_classifier(model, train, valid, weights, root, config, *, micro_batch=BATCH_SIZE, bf16=False, collator,
                   epochs=EPOCHS, before_epoch=None,
                   optimizer_factory=None, batch_sampler=None, eval_bf16=None, validation_readout=None):
    if micro_batch <= 0 or BATCH_SIZE % micro_batch:
        raise ValueError("Micro-batch must divide the effective batch size")
    weights.mkdir(parents=True, exist_ok=True)
    train_loader = (DataLoader(train,batch_size=micro_batch,shuffle=True,collate_fn=collator) if batch_sampler is None
                    else DataLoader(train,batch_sampler=batch_sampler,collate_fn=collator))
    valid_loader = DataLoader(valid, batch_size=micro_batch, collate_fn=collator)
    optimizer = (AdamW(model.parameters(),lr=LEARNING_RATE,eps=ADAM_EPSILON) if optimizer_factory is None
                 else optimizer_factory(model))
    per_epoch = math.ceil(len(train) / BATCH_SIZE)
    steps = per_epoch * epochs
    schedule = get_linear_schedule_with_warmup(optimizer, steps*WARMUP_FRACTION, steps)
    history = []
    if (weights / "last.pt").exists():
        history, rng = load_training_state(weights, model, optimizer, config, scheduler=schedule)
        restore_rng(rng)
    else:
        write_json(root / "config.json", config)
    def criterion(row):
        return row["validation"]["mcc"]

    best = max(map(criterion,history),default=-math.inf)
    for epoch in range(len(history)+1, epochs+1):
        if before_epoch is not None:
            before_epoch(model, epoch)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        train_stats = train_epoch(model, train_loader, optimizer, schedule, bf16=bf16)
        seconds, peak = perf_counter()-start, torch.cuda.max_memory_allocated()
        start = perf_counter()
        if validation_readout is not None:
            scores, report = validation_readout(model, valid_loader)
            retrieval = {"validation_readout": report}
        else:
            scores = predict(model,valid_loader,bf16=bf16 if eval_bf16 is None else eval_bf16)
            retrieval = {}
        valid_seconds = perf_counter()-start
        validation = metrics(valid.targets.tolist(), scores)
        row = dict(epoch=epoch,optimizer_steps=per_epoch,**train_stats,peak_allocated_bytes=peak,
                   validation=validation,training_seconds=seconds,validation_seconds=valid_seconds,**retrieval)
        if criterion(row)>best:
            best = criterion(row)
            temporary = weights / "best.tmp"
            torch.save(model.state_dict(), temporary)
            temporary.replace(weights / "best.pt")
        history.append(row)
        save_training_state(weights, model, optimizer, config, history, scheduler=schedule)
        write_json(root / "epochs.json", history)
        print(root.name, epoch, f"loss={train_stats['train_loss']:.5f} valid_mcc={validation['mcc']:.4f} train_s={seconds:.1f}",
              flush=True)
    del optimizer, schedule
    # Checkpoint serialization can retain CUDA optimizer tensors in cycles.
    gc.collect()
    selected = max(history,key=criterion)
    model.load_state_dict(torch.load(weights / "best.pt", weights_only=True, map_location="cpu"), strict=True)
    return selected, history



def classifier_config(method):
    return dict(method=method, seed=42, epochs=EPOCHS, batch_size=BATCH_SIZE, length=MAX_LENGTH,
                lr=LEARNING_RATE, eps=ADAM_EPSILON, optimizer="AdamW", weight_decay=0.,
                warmup=WARMUP_FRACTION, grad_clip=MAX_GRAD_NORM, precision="fp32 eager",
                model=str(BASE), loss="function BCE", class_weight=1., threshold=.5, comparison=">",
                selection="highest full validation MCC, earliest tie", gpu=torch.cuda.get_device_name(),
                cuda=torch.version.cuda, torch=torch.__version__, transformers=transformers.__version__,
                python=platform.python_version())
