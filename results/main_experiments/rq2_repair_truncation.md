# RQ2 修复信息截断，Seed 42

按原始 CodeBERT 正文的前 510 个 BPE 对真实修改 Token 分组。表中的三个组表示同一个假想截断位置下修改 Token 的可见程度。所有方法复用原有预测并共享组成员。修改行来自函数当前版本的可靠标注，跨行 Token 按位置去重。

正式修复截断分析覆盖 PrimeVul_original 和 SecVulEval，重点分析长度 >510 BPE 的函数。表头括号内为样本数，表格报告 MCC。CSV 同时列出全部有可靠修改 Token 的样本、正负例数、Recall、FNR、混淆矩阵及 LongVul 减各基线的差值。配对表按照漏洞侧的长度和修复截断程度分组，并保留对应的修复侧。

## PrimeVul_original

| 方法 | Fully Retained (187) | Partially Retained (158) | Fully Truncated (336) |
|---|---:|---:|---:|
| LongVul | 0.0580 | 0.1431 | **0.1127** |
| SEA | 0.0928 | **0.1887** | 0.0591 |
| ModernBERT | **0.1593** | 0.0748 | -0.0054 |
| LeanCode | -0.0086 | 0.0422 | -0.0027 |
| StagedVulBERT | 0.1192 | 0.1803 | 0.0700 |
| VulnScout | 0.1234 | -0.0312 | -0.0015 |
| XLNetVD | 0.0749 | 0.1451 | 0.0285 |

[完整指标与差值](primevul_paired/comparison/rq2_repair_truncation.csv) · [排除原因](primevul_paired/comparison/rq2_repair_truncation_exclusions.csv) · [逐函数分组](primevul_paired/comparison/rq2_repair_truncation_members.csv.gz) · [配对指标](primevul_paired/comparison/rq2_repair_truncation_pairs.csv)

## SecVulEval

| 方法 | Fully Retained (305) | Partially Retained (325) | Fully Truncated (437) |
|---|---:|---:|---:|
| LongVul | 0.0343 | **0.2508** | 0.0301 |
| SEA | -0.0022 | 0.0872 | **0.0714** |
| ModernBERT | 0.0095 | 0.1925 | 0.0387 |
| LeanCode | 0.0000 | 0.0000 | 0.0000 |
| StagedVulBERT | **0.0539** | 0.0505 | 0.0333 |
| VulnScout | -0.0315 | 0.1077 | 0.0162 |
| XLNetVD | 0.0000 | 0.0000 | 0.0000 |

[完整指标与差值](secvuleval/comparison/rq2_repair_truncation.csv) · [排除原因](secvuleval/comparison/rq2_repair_truncation_exclusions.csv) · [逐函数分组](secvuleval/comparison/rq2_repair_truncation_members.csv.gz) · [配对指标](secvuleval/comparison/rq2_repair_truncation_pairs.csv)

## 结果解读

- PrimeVul_original 的 336 个长函数在前 510 个 BPE 中完全缺少修改 Token。LongVul 的 MCC 为 0.1127，比该组最强基线 StagedVulBERT 高 0.0427。在部分保留组，LongVul 落后 SEA 0.0456。
- SecVulEval 的部分保留组有 325 个长函数。LongVul 的 MCC 为 0.2508，比 ModernBERT 高 0.0583。全截断组中，LongVul 的 MCC 为 0.0301，低于 SEA 的 0.0714。
- PrimeVul_original 的长函数里，142 个函数因为当前侧没有非空修改行而排除。SecVulEval 的长函数里，211 个函数缺少可靠修复标注，35 个函数当前侧没有非空修改行。已知配对中只有另一侧包含修改的情况也计入后一原因。

组间类别比例、长度和样本构成有差异，差值应在同一组内比较。分组描述传统前缀截断下的潜在可见性。

## 长度参考 Tokenizer 的补充验证

| 数据集 | Pearson | Spearman | >510 样本数 CodeBERT / UniXcoder | >510 Jaccard | ≥2041 Jaccard | LongVul 的 >510 MCC CodeBERT / UniXcoder | MCC 名次 |
|---|---:|---:|---:|---:|---:|---:|---:|
| PrimeVul_original | 0.974 | 0.987 | 823 / 732 | 0.889 | 0.734 | 0.0866 / 0.0873 | 1 / 1 |
| SecVulEval | 0.978 | 0.990 | 1313 / 1137 | 0.866 | 0.700 | 0.1426 / 0.1150 | 1 / 1 |
| MegaVul | 0.963 | 0.990 | 1392 / 1134 | 0.815 | 0.658 | 0.3629 / 0.3264 | 2 / 3 |

两个参考 Tokenizer 下，LongVul 在 PrimeVul_original 和 SecVulEval 的 >510 组都排名第一，MegaVul 则从第二降到第三。MegaVul 的 UniXcoder ≥2041 组 241 个样本均为正例，MCC 记为 N/A，LongVul 检出 241 个。正式的跨方法长度主表仍采用 CodeBERT。

[PrimeVul_original 对照](primevul_paired/comparison/rq2_mcc_sensitivity.csv) · [SecVulEval 对照](secvuleval/comparison/rq2_mcc_sensitivity.csv) · [MegaVul 对照](megavul/comparison/rq2_mcc_sensitivity.csv)

<details>
<summary>历史扩展口径的已算结果</summary>

## MegaVul

| 方法 | Fully Retained (231) | Partially Retained (148) | Fully Truncated (332) |
|---|---:|---:|---:|
| LongVul | 0.7619 | 0.8716 | 0.9337 |
| SEA | 0.7229 | 0.8108 | 0.9247 |
| ModernBERT | 0.5974 | 0.7703 | 0.9157 |
| LeanCode | 0.6407 | 0.7973 | 0.9277 |
| StagedVulBERT | 0.7792 | 0.8649 | 0.9548 |
| VulnScout | **0.8182** | **0.9459** | **0.9819** |
| XLNetVD | **0.8182** | 0.8581 | 0.9337 |

[完整指标与差值](megavul/comparison/rq2_repair_truncation.csv) · [排除原因](megavul/comparison/rq2_repair_truncation_exclusions.csv) · [逐函数分组](megavul/comparison/rq2_repair_truncation_members.csv.gz) · [配对指标](megavul/comparison/rq2_repair_truncation_pairs.csv)

## CleanVul

| 方法 | Fully Retained (117) | Partially Retained (74) | Fully Truncated (116) |
|---|---:|---:|---:|
| LongVul | 0.0609 | **0.1334** | -0.0531 |
| SEA | 0.1272 | 0.0651 | -0.0476 |
| ModernBERT | 0.0223 | 0.0923 | -0.0407 |
| LeanCode | 0.0831 | -0.0635 | 0.0582 |
| StagedVulBERT | **0.1620** | 0.1022 | **0.0790** |
| VulnScout | 0.1013 | -0.0123 | -0.0326 |
| XLNetVD | 0.0900 | 0.1043 | -0.0260 |

[完整指标与差值](cleanvul/comparison/rq2_repair_truncation.csv) · [排除原因](cleanvul/comparison/rq2_repair_truncation_exclusions.csv) · [逐函数分组](cleanvul/comparison/rq2_repair_truncation_members.csv.gz) · [配对指标](cleanvul/comparison/rq2_repair_truncation_pairs.csv)

</details>
