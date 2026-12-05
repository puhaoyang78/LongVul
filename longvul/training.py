"""Train LongVul on a prepared split and evaluate full-function predictions."""
import math
from time import perf_counter

import torch
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, RobertaConfig, RobertaModel, RobertaTokenizerFast, get_linear_schedule_with_warmup, set_seed

from .artifacts import read_json, write_json
from .config import ADAM_EPSILON, BACKBONES, BATCH_SIZE, EPOCHS, LEARNING_RATE, MAX_GRAD_NORM, WARMUP_FRACTION
from .data import class_weight, dataset_rows
from .metrics import metrics, outcomes
from .model import FullFunctionClassifier, FullFunctionData, collate
from .optimizer import AdamW, load_training_state, restore_rng, save_training_state


def backbone_source(name, local=None):
    model, revision = BACKBONES[name]
    return (str(local), {"local_files_only": True}) if local else (model, {"revision": revision})


def load_longvul(device, backbone, *, checkpoint=None, positive_weight=1.):
    source, options = backbone_source("unixcoder", backbone)
    tokenizer = RobertaTokenizerFast.from_pretrained(source, trim_offsets=False, **options)
    if checkpoint is None:
        encoder = RobertaModel.from_pretrained(source, add_pooling_layer=False, attn_implementation="sdpa", **options)
    else:
        config = RobertaConfig.from_pretrained(source, attn_implementation="sdpa", **options)
        encoder = RobertaModel(config, add_pooling_layer=False)
    model = FullFunctionClassifier(encoder, positive_weight)
    if checkpoint is not None:
        model.load_state_dict(load_file(checkpoint), strict=True)
    return model.to(device), tokenizer


def move_batch(batch, device, *, training=False):
    return {key: value.to(device) for key, value in batch.items() if training or key != "labels"}


@torch.inference_mode()
def predict(model, data, device):
    model.eval()
    scores = []
    for batch in DataLoader(data, batch_size=BATCH_SIZE, collate_fn=collate):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            report = model(move_batch(batch, device))
        scores.extend(report["probability"].tolist())
    return scores


def evaluate(model, tokenizer, dataset, split, data_dir, device, length_tokenizer=None):
    rows = dataset_rows(data_dir, dataset, split)
    data = FullFunctionData(rows, tokenizer)
    scores = predict(model, data, device)
    source, options = backbone_source("codebert", length_tokenizer)
    codebert = AutoTokenizer.from_pretrained(source, use_fast=True, **options)
    lengths = []
    for start in range(0, len(rows), 32):
        lengths.extend(codebert([r["func"] for r in rows[start:start+32]], add_special_tokens=False,
                                return_length=True, return_attention_mask=False, verbose=False)["length"])
    # Annotations are loaded only after source-only inference has finished.
    annotations = dataset_rows(data_dir, dataset, split, with_diff=True)
    for row, annotated in zip(rows, annotations, strict=True):
        if (row["sample_key"], row["target"]) != (annotated["sample_key"], annotated["target"]):
            raise ValueError("Evaluation membership differs from repair annotations")
    records = [
        dict(sample_key=row["sample_key"], target=row["target"], codebert_bpe=length,
             unixcoder_bpe=feature["original_bpe"], windows=len(feature["lengths"]),
             probability=score, prediction=int(score > .5))
        for row, length, feature, score in zip(rows, lengths, data.features, scores, strict=True)
    ]
    return {"groups": outcomes(annotations, lengths, scores), "predictions": records}


def train(dataset, seed, data_dir, run, device, backbone):
    if device.type != "cuda" or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("Training requires a CUDA GPU with native BF16 support")
    set_seed(seed)
    positive_weight = class_weight(data_dir / "prepared", dataset)
    model, tokenizer = load_longvul(device, backbone, positive_weight=positive_weight)
    train_rows = dataset_rows(data_dir, dataset, "train", with_diff=True)
    valid_rows = dataset_rows(data_dir, dataset, "valid")
    data = FullFunctionData(train_rows, tokenizer, with_repair=True)
    valid = FullFunctionData(valid_rows, tokenizer)
    del train_rows
    loader = DataLoader(data, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, eps=ADAM_EPSILON)
    steps = math.ceil(len(data) / BATCH_SIZE) * EPOCHS
    schedule = get_linear_schedule_with_warmup(optimizer, steps * WARMUP_FRACTION, steps)
    config = {
        "dataset": dataset, "seed": seed, "positive_weight": positive_weight, "epochs": EPOCHS,
        "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE, "adam_epsilon": ADAM_EPSILON,
        "warmup_fraction": WARMUP_FRACTION, "max_gradient_norm": MAX_GRAD_NORM,
        "backbone": backbone_source("unixcoder", backbone), "precision": "BF16 autocast",
        "selection": "highest full-validation MCC, earliest tie", "threshold": .5,
    }
    # Use a JSON-equivalent representation for the saved resume metadata.
    source, options = config["backbone"]
    config["backbone"] = {"source": source, **options}
    history = []
    if (run / "last.pt").exists():
        history, rng = load_training_state(run, model, optimizer, config, scheduler=schedule)
        restore_rng(rng)
    elif (run / "config.json").exists():
        if read_json(run / "config.json") != config:
            raise ValueError("Run configuration differs from the existing output")
    else:
        write_json(run / "config.json", config)
    best = max((row["validation"]["mcc"] for row in history), default=-math.inf)
    labels = [row["target"] for row in valid_rows]
    for epoch in range(len(history) + 1, EPOCHS + 1):
        model.train()
        start = perf_counter()
        losses = {}
        for batch in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                report = model(move_batch(batch, device, training=True))
            report["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            schedule.step()
            for name, value in {"train_loss": report["loss"], **report["loss_components"]}.items():
                losses.setdefault(name, []).append(value.detach())
        losses = {name: torch.stack(values).mean().item() for name, values in losses.items()}
        training_seconds = perf_counter() - start
        validation = metrics(labels, predict(model, valid, device))
        if validation["mcc"] > best:
            best = validation["mcc"]
            temporary = run / "best.tmp"
            save_file({name: value.detach().cpu() for name, value in model.state_dict().items()}, temporary)
            temporary.replace(run / "best.safetensors")
        history.append(dict(epoch=epoch, validation=validation, training_seconds=training_seconds, **losses))
        save_training_state(run, model, optimizer, config, history, scheduler=schedule)
        write_json(run / "epochs.json", history)
        print(f"Epoch {epoch}/{EPOCHS} loss={losses['train_loss']:.4f} valid_mcc={validation['mcc']:.4f}", flush=True)
    return run / "best.safetensors"
