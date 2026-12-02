"""The fixed configurations used in the paper."""

BACKBONES = {
    "unixcoder": ("microsoft/unixcoder-base-nine", "5f0dc256eb0904af496d427451da5d7f90261676"),
    "codebert": ("microsoft/codebert-base", "3b0952feddeffad0063f274080e3c23d75e7eb39"),
    "codet5": ("Salesforce/codet5-base", "02cd2d31bb7c6d0e4d91156167b2de044989c733"),
}
DATASETS = {
    "primevul_paired": (8708, 1124, 1128),
    "secvuleval": (20352, 2544, 2544),
    "cleanvul": (5016, 628, 628),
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
