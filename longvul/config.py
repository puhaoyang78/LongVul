"""The fixed configurations used in the paper."""

BACKBONES = {
    "unixcoder": ("microsoft/unixcoder-base-nine", "5f0dc256eb0904af496d427451da5d7f90261676"),
    "codebert": ("microsoft/codebert-base", "3b0952feddeffad0063f274080e3c23d75e7eb39"),
}
DATASETS = {
    "primevul_paired": (8708, 1124, 1128),
    "secvuleval": (20352, 2544, 2544),
    "megavul": (28760, 3596, 3594),
}
SPLITS = ("train", "valid", "test")
SEEDS = (42, 1234, 123456)
MAX_LENGTH = 512
BATCH_SIZE = 8
EPOCHS = 16
LEARNING_RATE = 2e-5
ADAM_EPSILON = 1e-8
WARMUP_FRACTION = .1
MAX_GRAD_NORM = 1.

# Original, untruncated CodeBERT BPE for length-stratified evaluation.
GROUPS = {
    "overall": (0, float("inf")),
    "short": (0, 510),
    "long": (511, float("inf")),
    "511-1020": (511, 1020),
    "1021-2040": (1021, 2040),
    "2041+": (2041, float("inf")),
}
