# LongVul

LongVul detects vulnerabilities in complete C/C++ functions. It encodes the source in non-overlapping UniXcoder windows and pools token states by source line. Tree-sitter identifies enclosing conditions, declarations, and preceding assignments that provide context across windows. A learned attention readout aggregates the resulting line states for function classification.

During training, LongVul probes a minimum attention mass of 0.25 on reliable repair lines. A probe supervises the attention weights when it increases the predicted probability of the correct class. Inference takes a single function as input.

## Installation

Use Python 3.11. The paper runs use one CUDA GPU with BF16 support.

```bash
git clone https://github.com/puhaoyang78/LongVul.git
cd LongVul
python -m pip install -r requirements.txt
```

| Path | Contents |
|---|---|
| [`longvul/`](longvul/) | Model, syntax relations, data preparation, training, and evaluation |
| [`data/`](data/README.md) | Dataset downloads and split preparation |
| [`checkpoints/`](checkpoints/README.md) | ModelScope checkpoints and download commands |

## Predict one function

Download the [PrimeVul checkpoint](checkpoints/README.md) and provide a UTF-8 file containing a single C/C++ function.

```bash
DEVICE=cuda:0
CHECKPOINT=checkpoints/unixcoder/primevul_paired/seed42/longvul.safetensors
python -m longvul predict function.c --checkpoint "$CHECKPOINT" --device "$DEVICE"
```

The command prints the vulnerability probability and the binary prediction at the fixed threshold `probability > 0.5`. Use `DEVICE=cpu` for FP32 inference. The first run retrieves the pinned UniXcoder configuration and tokenizer from Hugging Face. To use an existing snapshot, pass `--backbone /path/to/unixcoder-base-nine`.

## Prepare data and evaluate

Follow the [dataset download guide](data/README.md). Use `primevul_paired`, `secvuleval`, or `megavul` as the dataset argument and use the corresponding checkpoint.

```bash
DATA_DIR=data
DEVICE=cuda:0
CHECKPOINT=checkpoints/unixcoder/primevul_paired/seed42/longvul.safetensors
python -m longvul prepare primevul_paired --data-dir "$DATA_DIR"
python -m longvul evaluate primevul_paired --data-dir "$DATA_DIR" --split test \
  --checkpoint "$CHECKPOINT" --device "$DEVICE" --output runs/primevul-evaluation.json
```

Evaluation reports overall and length-stratified scores using original CodeBERT token counts. The optional JSON includes per-function probabilities. Pairwise metrics use the dataset's reliable repair pairs. A local CodeBERT tokenizer can be supplied with `--length-tokenizer /path/to/codebert-base`.

## Train

```bash
DATA_DIR=data
DEVICE=cuda:0
python -m longvul train primevul_paired --data-dir "$DATA_DIR" --seed 42 --device "$DEVICE"
```

Training starts with the pinned [UniXcoder base-nine weights](https://huggingface.co/microsoft/unixcoder-base-nine/tree/5f0dc256eb0904af496d427451da5d7f90261676). The paper configuration uses 512 positions per window, 16 epochs, batch size 8, learning rate `2e-5`, and 10% linear warmup. The earliest epoch with the highest full validation MCC supplies `runs/<dataset>/seed<seed>/best.safetensors`. Repeating the same training command resumes from the last saved epoch.

Dataset preparation and parts of the training and evaluation code are adapted from [RGCL](https://github.com/puhaoyang78/RGCL) at `d8570b98fabe92caf15bcc075ac7796ef307b3b3`. [RGCL license](licenses/RGCL-MIT.txt)
