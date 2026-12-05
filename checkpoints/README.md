# Download the LongVul checkpoints

The three files contain the complete fine-tuned model selected by validation MCC for Seed 42. Each file is approximately 505 MB. [LongVul on ModelScope](https://modelscope.cn/models/udisns/LongVul)

| Dataset | ModelScope file |
|---|---|
| PrimeVul original | `unixcoder/primevul_paired/seed42/longvul.safetensors` |
| SecVulEval | `unixcoder/secvuleval/seed42/longvul.safetensors` |
| MegaVul | `unixcoder/megavul/seed42/longvul.safetensors` |

Run the following from the repository root. Change `CHECKPOINT_FILE` to download another dataset's model.

```bash
python -m pip install modelscope
CHECKPOINT_FILE=unixcoder/primevul_paired/seed42/longvul.safetensors
modelscope download --model udisns/LongVul "$CHECKPOINT_FILE" --local_dir checkpoints

DEVICE=cuda:0
python -m longvul predict function.c \
  --checkpoint "checkpoints/$CHECKPOINT_FILE" --device "$DEVICE"
```

See [the main README](../README.md#prepare-data-and-evaluate) for evaluating a checkpoint on the paper split.
