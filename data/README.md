# Download and prepare the datasets

Download the source files from their respective releases. Place them under `data/` as shown below, or supply another directory via `--data-dir`.

## PrimeVul original

Download the three paired JSONL files from the author's original release. The files retain the published train, validation, and test splits. [Author release notes](https://github.com/DLVulDet/PrimeVul#original-release) · [Original download](https://drive.google.com/drive/folders/19iLaNDS0z99N8kB_jBRTmDLehwZBolMY?usp=drive_link)

```text
data/PrimeVul_original/
  primevul_train_paired.jsonl
  primevul_valid_paired.jsonl
  primevul_test_paired.jsonl
```

## SecVulEval

Download the fixed C/C++ snapshot of 25,440 functions. [Author repository](https://github.com/basimbd/SecVulEval) · [Dataset revision](https://huggingface.co/datasets/arag0rn/SecVulEval/tree/bde3e7c3225cc61c9ad727133737255428a2ea3d)

```bash
DATA_DIR=data
hf download arag0rn/SecVulEval data/train-00000-of-00001.parquet \
  --repo-type dataset --revision bde3e7c3225cc61c9ad727133737255428a2ea3d \
  --local-dir "$DATA_DIR/SecVulEval"
```

## MegaVul

Download the flattened C/C++ release file containing 353,873 original records. Save it as `data/megavul/megavul.json`. [Author download links](https://github.com/Icyrockton/MegaVul#-download-dataset)

## Reproduce the paper splits

With the dependencies installed, run the command for each downloaded dataset.

```bash
DATA_DIR=data
python -m longvul prepare primevul_paired --data-dir "$DATA_DIR"
python -m longvul prepare secvuleval --data-dir "$DATA_DIR"
python -m longvul prepare megavul --data-dir "$DATA_DIR"
```

Preparation writes split membership and repair annotations under `data/prepared/`. It preserves PrimeVul's author splits. For SecVulEval and MegaVul, grouping with seed 42 keeps shared CVEs, commits, linked repairs, and whitespace-normalized duplicate functions together. MegaVul keeps every original positive and samples the same number of original negatives within each split. The after-repair source for a MegaVul positive supplies its repair annotations.

| Dataset argument | Train | Validation | Test |
|---|---:|---:|---:|
| `primevul_paired` | 8,708 | 1,124 | 1,128 |
| `secvuleval` | 20,352 | 2,544 | 2,544 |
| `megavul` | 28,760 | 3,596 | 3,594 |
