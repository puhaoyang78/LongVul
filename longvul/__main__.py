"""Prepare, train, evaluate, or run single-function LongVul inference."""
import argparse
import json
from pathlib import Path

from .config import DATASETS, SEEDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "train", "evaluate", "predict"):
        sub = commands.add_parser(command)
        if command != "predict":
            sub.add_argument("dataset", choices=DATASETS)
            sub.add_argument("--data-dir", type=Path, default=Path("data"))
        if command != "prepare":
            sub.add_argument("--device", default="cuda:0")
            sub.add_argument("--backbone", type=Path, help="use a local UniXcoder snapshot")
        if command in ("evaluate", "predict"):
            sub.add_argument("--checkpoint", type=Path, required=True)
        if command == "train":
            sub.add_argument("--seed", type=int, choices=SEEDS, default=42)
            sub.add_argument("--output-dir", type=Path, default=Path("runs"))
        if command == "evaluate":
            sub.add_argument("--split", choices=("valid", "test"), default="test")
            sub.add_argument("--length-tokenizer", type=Path, help="use a local CodeBERT tokenizer snapshot")
            sub.add_argument("--output", type=Path)
        if command == "predict":
            sub.add_argument("source", type=Path, help="UTF-8 file containing a single C/C++ function")
    args = parser.parse_args()
    if args.command == "prepare":
        from .data import prepare_dataset
        prepare_dataset(args.data_dir, args.dataset)
        print(args.data_dir / "prepared" / args.dataset)
        return

    import torch

    from .artifacts import write_json
    from .model import FullFunctionData
    from .training import evaluate, load_longvul, predict, train

    torch.set_num_threads(4)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            parser.error("CUDA inference requires BF16 support. Use --device cpu for FP32.")
    elif device.type != "cpu":
        parser.error("--device must be cpu or cuda:N")
    torch.backends.cudnn.deterministic = True
    if args.command == "train":
        run = args.output_dir / args.dataset / f"seed{args.seed}"
        print(train(args.dataset, args.seed, args.data_dir, run, device, args.backbone))
        return

    model, tokenizer = load_longvul(device, args.backbone, checkpoint=args.checkpoint)
    if args.command == "predict":
        data = FullFunctionData([{"func": args.source.read_text(encoding="utf-8")}], tokenizer)
        score, = predict(model, data, device)
        print(json.dumps({"probability": score, "prediction": int(score > .5)}))
        return
    result = evaluate(model, tokenizer, args.dataset, args.split, args.data_dir, device, args.length_tokenizer)
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result["groups"], indent=2))


if __name__ == "__main__":
    main()
