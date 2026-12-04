# LongVul

LongVul 对完整的 C/C++ 函数进行漏洞二分类。共享的 UniXcoder 按非重叠窗口编码全部正文，再把 Token 表示汇聚到原始物理行。Tree-sitter 提取的外围条件、变量声明和前置赋值为跨窗口行表示补充上下文。这些连接表示语法及词法关联。

最终分类器根据学习到的行权重读出函数表示。训练时，模型尝试将可靠修改行的总权重提高到至少 25%。只有这次调整提高了正确类别的预测概率，它才为行权重提供辅助监督。分类 BCE 更新整个模型。推理只读取当前函数源码。

## 实现与来源

| 方法 | 模型与运行入口 | 实验使用的实现 |
|---|---|---|
| LongVul | [模型](vendor/LongVul/model.py) · [语句关系](vendor/LongVul/syntax.py) · [训练](vendor/LongVul/train.py) | 全函数 UniXcoder，跨窗语句上下文，修复引导行注意力 |
| SEA | [上游](vendor/SEA) · [运行入口](vendor/window_classifiers.py) | 上游 Token Splitting、窗口注意力，适配函数分类 |
| StagedVulBERT | [上游](vendor/StagedVulBERT) · [运行入口](vendor/stagedvulbert.py) | 上游两级 Transformer、函数分类头及作者发布的 MSP 权重 |
| VulnScout | [上游](vendor/VulnScout) · [运行入口](vendor/window_classifiers.py) | 冻结 CodeBERT、重叠窗口平均及上游 MLP |
| ModernBERT | [适配器](vendor/ModernBERT/adapter.py) · [训练](vendor/sequence_classifiers.py) | Transformers 原生序列分类，2,048 个位置 |
| LeanCode | [适配器](vendor/LeanCode/adapter.py) · [训练](vendor/sequence_classifiers.py) | 根据论文实现 C/C++ 分类适配，各数据集仅用自己的 Train 学习 Token 重要性。[论文](https://aclanthology.org/2025.acl-long.78/) |
| XLNetVD | [适配器](vendor/XLNetVD/adapter.py) · [作者源码节选与版本](vendor/XLNetVD/upstream) · [训练](vendor/sequence_classifiers.py) | 参考作者实现，保留 XLNet 和排序损失，按本实验训练集类别比例构造批次。[作者仓库](https://github.com/strayTiger/Vulnerability-Detection/tree/139ba38d99f1a21c1a4f4c2cff867b3af86de2dd/model/XLNet) |

[benchmark](benchmark) 包含共享的数据、训练和评价流程。[vendor/rgcl](vendor/rgcl) 收录实验实际使用的 RGCL 数据处理、优化、指标与 CodeBERT 分类组件，来源提交为 `d8570b98fabe92caf15bcc075ac7796ef307b3b3`。[RGCL 许可证](vendor/rgcl/LICENSE)

## 数据与评价

| 数据集 | Train | Valid | Test | 成员口径 |
|---|---:|---:|---:|---|
| PrimeVul_original | 8,708 | 1,124 | 1,128 | RGCL 原始配对划分，两个版本独立分类 |
| SecVulEval | 20,352 | 2,544 | 2,544 | 全部函数，可靠对应关系另用于修复诊断 |
| CleanVul | 5,016 | 628 | 628 | 置信度 3、4 的 C/C++ 配对 |
| MegaVul | 28,760 | 3,596 | 3,594 | 数据集内分组，保留全部原生正样本，各划分独立等量抽取原生负样本 |

MegaVul 使用 C/C++ 发布版的 353,873 个原生函数。先按 CVE、修复提交、修复关系与空白归一化源码的传递连通分量划分，再使用固定种子 42 平衡类别。原生漏洞记录中的修复后源码只提供修改行标注。测试集的 1,797 个负样本均为普通函数，因此配对指标记为不适用。训练与测试均在各数据集内部进行，各数据集保留自己的成员。MegaVul Test 中，>510 BPE 有 1,392 个函数（1,018 正、374 负）；≥2,041 BPE 有 366 个（360 正、6 负）。超长组的单个负例足以显著改变 MCC，解读时需同时查看混淆矩阵。[样本分层](results/main_experiments/megavul/profile.json) [MegaVul 发布仓库](https://github.com/Icyrockton/MegaVul)

本轮在查看新模型结果前选定 MegaVul，依据是现有 RGCL 划分协议、漏洞函数的同侧修复标注以及多项目测试集（259 个项目）。VulSpot 同样适合长函数研究。其发布版的 C/C++ 项目留出 Test 中，≥2,041 BPE 有 514 个正例和 1,966 个负例，对估计超长负例的误报有更强支撑。该数字来自作者的项目留出划分，不能直接与 RGCL 平衡抽样后的分母比较。[VulSpot 固定发布版](https://huggingface.co/datasets/ods01/VulSpot/tree/v2026-10-12)

以完整 Valid 的最高 MCC 选择检查点，并列取首次达到的轮次。所有测试函数按固定规则 `p > 0.5` 分类；统一长度分层使用未截断的 CodeBERT 正文 BPE。P-C 表示同一修复对的两个函数都分类正确的比例，配对排序准确率单独报告。

## 复现

使用 Python 3.11 和单张 RTX 4090。克隆后在仓库根目录执行：

```bash
git submodule update --init --recursive
python -m pip install -r requirements.txt
export LONGVUL_DATA=/home/PublicData/PHY-data/vul_detect/data
export LONGVUL_RESOURCES=/home/PublicData/PHY-data/resource
export CUDA_VISIBLE_DEVICES=0
```

原始数据分别位于 `PrimeVul_original/`、`SecVulEval/`、`cleanvul/` 与 `megavul/megavul.json`。资源目录包含 `unixcoder-base-nine/`、`codebert-base/` 和 `StagedVulBERT/pretrain_model.bin`。ModernBERT 与 XLNetVD 使用 `checkpoints/main_experiments/upstream/` 下各自的预训练模型与 tokenizer。已有 RGCL 划分从 `$RGCL_ROOT/data/prepared/` 读取，`RGCL_ROOT` 默认是同级的 `../RGCL`。MegaVul 划分保存在本仓库的 `checkpoints/datasets/megavul/`。仅在首次准备数据时执行 `prepare`。

```bash
python -m benchmark.prepare megavul
python -m benchmark.evaluation profile megavul
python -m vendor.LongVul.train megavul --smoke
python -m vendor.LongVul.train megavul --seed 42
python -m vendor.window_classifiers sea --dataset megavul --seed 42
python -m vendor.stagedvulbert --dataset megavul --seed 42
python -m vendor.window_classifiers vulnscout --dataset megavul --seed 42
python -m vendor.sequence_classifiers megavul modernbert --seed 42
python -m vendor.sequence_classifiers megavul leancode --seed 42
python -m vendor.sequence_classifiers megavul xlnetvd --seed 42
python -m benchmark.evaluation summarize megavul --seeds 42
python -m pytest -q
```

SEA 和 StagedVulBERT 的正式入口会先执行真实训练样本的 GPU 检查，再从原始预训练权重开始正式微调。LongVul 使用 16 轮、有效 batch 8、学习率 `2e-5`、10% warmup 及 BF16。各基线的独立训练设置保存在对应运行目录的 `config.json`。

## 结果与历史

### MegaVul，Seed 42

七种方法在同一批 3,594 个测试函数上评测。StagedVulBERT 的整体 MCC 最高。ModernBERT 在 1,392 个 >510 BPE 的函数上 MCC 最高，比 LongVul 高 0.0234。LongVul 的整体 F1 和 Recall 最高。本节报告单种子结果。

| 方法 | 整体 MCC | F1 | Precision | Recall | ROC-AUC | PR-AUC | >510 MCC | ≥2041 MCC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LongVul | 0.4340 | 0.7063 | 0.7327 | 0.6817 | 0.7922 | 0.8075 | 0.3629 | 0.3222 |
| SEA | 0.4232 | 0.6572 | 0.7794 | 0.5682 | 0.7900 | 0.8099 | 0.3171 | −0.0096 |
| ModernBERT | 0.4374 | 0.6419 | 0.8156 | 0.5292 | 0.7904 | 0.8111 | 0.3863 | 0.2823 |
| LeanCode | 0.4153 | 0.6320 | 0.7968 | 0.5237 | 0.7798 | 0.8020 | 0.3124 | 0.1934 |
| StagedVulBERT | 0.4400 | 0.6917 | 0.7597 | 0.6349 | 0.7936 | 0.8116 | 0.3538 | 0.2823 |
| VulnScout | 0.3673 | 0.6639 | 0.7053 | 0.6272 | 0.7586 | 0.7747 | 0.1623 | −0.0117 |
| XLNetVD | 0.4056 | 0.6854 | 0.7250 | 0.6500 | 0.7736 | 0.7721 | 0.2671 | 0.0668 |

≥2041 BPE 组有 360 个正例和 6 个负例。各方法正确识别了 0 至 2 个负例，单个负例即可显著改变 MCC。

| 方法 | 选中轮次 / 运行轮数 | 训练耗时（小时） | Test 源码准备与推理（秒） | 训练峰值显存（GiB） |
|---|---:|---:|---:|---:|
| LongVul | 12 / 16 | 4.77 | 45.94 | 3.63 |
| SEA | 2 / 15 | 2.67 | 67.71 | 10.39 |
| ModernBERT | 2 / 16 | 4.21 | 45.13 | 8.09 |
| LeanCode | 2 / 16 | 4.63 | 38.44 | 6.43 |
| StagedVulBERT | 4 / 16 | 3.83 | 118.95 | 11.72 |
| VulnScout | 11 / 21 | 0.11 | 70.17 | 1.67 |
| XLNetVD | 3 / 15 | 3.09 | 54.70 | 9.40 |

训练耗时按各轮训练步骤累计，LeanCode 另计教师训练和词元重要性估计，VulnScout 另计训练和验证特征提取。测试耗时覆盖全部 3,594 个函数，峰值为单张 RTX 4090 上 PyTorch 的已分配显存。汇总表从逐函数预测重算，包含完整长度分层和计算成本。[整体指标](results/main_experiments/megavul/comparison/rq1.csv) · [长度分层](results/main_experiments/megavul/comparison/rq2.csv) · [计算成本](results/main_experiments/megavul/comparison/cost.csv)

[PrimeVul、SecVulEval 主表](results/main_experiments/repair_guided_attention/report.md) · [逐种子指标](results/main_experiments/repair_guided_attention/primevul_secvuleval_comparison.csv) · [修复区域与长度分布](results/motivation/report.md) · [第三个数据集的选择依据](results/motivation/third_dataset_survey.md)

### 修复截断与消融，Seed 42

RQ2 的三数据集长度主表统一使用原始 CodeBERT BPE。PrimeVul_original 和 SecVulEval 的修复截断分析按照前 510 个正文 BPE 的修复 Token 可见性分组，读取已有 Test 预测。配对表使用漏洞侧分组并保留完整配对。词元长度的补充验证比较两种 Tokenizer 的分组重合度与长函数 MCC。[修复截断结果](results/main_experiments/rq2_repair_truncation.md)

```bash
for dataset in primevul_paired secvuleval megavul; do
    python -m benchmark.evaluation tokenizer-sensitivity "$dataset" --seeds 42
done
for dataset in primevul_paired secvuleval; do
    python -m benchmark.evaluation repair-truncation "$dataset" --seeds 42
    for ablation in without_context without_repair_guidance without_utility_gating mean_pooling; do
        python -m vendor.LongVul.train "$dataset" --seed 42 --ablation "$ablation" --smoke
        python -m vendor.LongVul.train "$dataset" --seed 42 --ablation "$ablation"
    done
    python -m benchmark.evaluation ablation "$dataset" --seeds 42
done
```

RQ3 在 PrimeVul_original 和 SecVulEval 上使用相同的优化配置训练四种消融。去除效用门控的版本以探测收益绝对值加权，逐轮记录正、负收益次数。均值池化使用有效行的等权平均，与仅使用分类 BCE 的可学习注意力对比。各数据集的 `comparison/rq3.csv` 统一按原始 UniXcoder 正文 BPE 计算，包括整体、长函数和超长函数 MCC。

Seed 42 下，完整 LongVul 在两个数据集的三个 MCC 口径均最高。仅用 BCE 的行注意力相对均值池化，在 PrimeVul_original 的 >510 BPE 组低 0.0665，在 SecVulEval 的同口径组高 0.0139。[PrimeVul_original 消融表](results/main_experiments/primevul_paired/comparison/rq3.csv) · [SecVulEval 消融表](results/main_experiments/secvuleval/comparison/rq3.csv)

### RQ4 与 RQ5 机制分析

**RQ4 · Cross-window Context Modeling** 使用 PrimeVul_original Seed 42 的 UniXcoder 长函数，按正式模型构建的跨窗口语句关系是否与修复区域相交分组，并在固定检查点上等量移除修复相关边和背景边。

**RQ5 · Repair-utility Guidance Analysis** 使用 PrimeVul_original 和 SecVulEval 的已有训练日志统计修复探测收益，在 PrimeVul_original 的同一组位置匹配行上比较完整模型与两种消融的注意力。两项分析复用已有模型，新增训练次数为 0。

[RQ4 与 RQ5 结果及复现说明](results/main_experiments/primevul_paired/comparison/rq4_rq5_utility_report.md) · [已有关系分组、行读出移除与修复稀疏性分析](results/main_experiments/primevul_paired/comparison/rq4_rq5_report.md)

```bash
python -m diagnostics.mechanisms --smoke
python -m diagnostics.mechanisms
```

正式运行的配置、逐轮指标、逐函数预测和分层结果位于 `results/main_experiments/<dataset>/<method>/seed<seed>/`。最佳权重保存在对应的 `checkpoints/` 路径。PrimeVul 三个上游基线延续已有结果路径。历史实验数据保留于 [results](results/)；整理前的实现、引用与运行命令可在提交 `5326ef1` 查阅。
