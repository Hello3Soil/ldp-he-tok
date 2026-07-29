# LDP-HE-Tok：大模型分词器阶段隐私泄露机制与差分隐私同态防御

《现代密码学》研究生课程报告（选题五）配套实验代码。
本仓库包含全部分词器成员推断攻击（MIA）复现代码、LDP-HE-Tok 防御协议实现、
以及报告全部图表的一键复现脚本。所有实验数据均为本脚本真实运行产出。

## 1. 环境配置

```bash
python -m venv .venv && .venv/Scripts/activate   # Windows
pip install -r requirements.txt
```

- Python ≥ 3.10（开发与实测环境：Python 3.11，x86-64 八核 CPU，单线程，无需 GPU）
- 关键依赖：`tokenizers`（HF BPE）、`phe`（python-paillier）、`scikit-learn`、`matplotlib`

## 2. 数据准备

实验使用 WikiText-2 原始版（Salesforce），三个 parquet 文件**已随仓库附带**于 `data/`
（合计约 7.4 MB，遵循原始许可 CC BY-SA 4.0）：

- `wikitext2-train.parquet`
- `wikitext2-valid.parquet`
- `wikitext2-test.parquet`

如需重新下载，原始地址（HuggingFace `Salesforce/wikitext`，config `wikitext-2-raw-v1`）：

```
https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet
https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/validation-00000-of-00001.parquet
https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/test-00000-of-00001.parquet
```

## 3. 一键复现

```bash
cd src
python run_all.py
```

全流程约 15–20 分钟（含 Paillier 实测约 3–4 分钟）；分词器训练与 Paillier 实测
阶段带磁盘缓存，可断点续跑；攻击评估阶段每次重算（约 3–5 分钟）。
**强制全量重算**：删除 `results/` 与 `tokenizers/` 后再运行 `run_all.py`。
产出：`results/*.json`（报告全部数值）、`figures/*.png/.pdf`（报告全部插图）。

## 4. 分阶段手动执行

```bash
# 实验一：分词器成员推断攻击（报告第 4 节）
python exp1_attack.py --stage train   # 训练目标/参照/8 个影子分词器（HF BPE, V=16000）
python exp1_attack.py --stage score   # COMP / RARE / IMIA-Tok 攻击评分 → attack_results.json

# 实验二：LDP-HE-Tok 防御（报告第 5、6 节）
python exp2_defense.py --stage freq      # 客户端词频统计 + 块级 ℓ1 截断 + Laplace 加噪
python exp2_defense.py --stage paillier  # Paillier-1024 同态聚合 + 开销实测 → he_overhead.json
python exp2_defense.py --stage train     # 各 ε 防御分词器（频率驱动 WordBPE）
python exp2_defense.py --stage eval      # 攻击复测 + 效用评估 → defense_results.json

# 实验三：扩展补强实验（报告第 6 节）
python exp3_extended.py --stage cdp    # 中心 DP（C=1 可信聚合）基线对照
python exp3_extended.py --stage ppl    # 子词 trigram PPL / BPC 下游建模质量实测
python exp3_extended.py --stage imia   # 最强攻击 IMIA-Tok 对防御分词器的复测
python exp3_extended.py --stage audit  # 5 噪声种子 DP 理论界审计（TPR 均值±标准差）

# 图表汇总（报告图 1–4）
python make_figs.py
```

## 5. 仓库结构

```
├── data/                  # WikiText-2 语料（已随仓库附带，CC BY-SA 4.0）
├── src/
│   ├── common.py          # 语料加载/切块、指标（AUC、TPR@FPR、ROC）
│   ├── bpe.py             # 频率驱动 WordBPE（支持加噪外部词频表，防御核心）
│   ├── exp1_attack.py     # 实验一：COMP / RARE / IMIA-Tok 三类攻击
│   ├── exp2_defense.py    # 实验二：LDP 加噪 + Paillier 同态聚合 + 防御评估
│   ├── exp3_extended.py   # 实验三：CDP 基线 / trigram BPC / IMIA 复测 / 多种子审计
│   ├── make_figs.py       # 图表生成与结果汇总
│   └── run_all.py         # 一键复现入口
├── tokenizers/            # HF BPE 分词器缓存（.gitignore 排除，首次运行自动生成）
├── results/               # 实验输出（JSON / PKL，报告数值来源）
├── figures/               # 报告插图（PNG + PDF）
└── requirements.txt
```

## 6. 实验方法学说明

1. **语料划分**：train+validation 用于背景语料（16000 块）与成员集（4000 块），
   test 专供非成员集（2500 块）；文本统一切分为 400 字符块，消除长度混杂。
2. **Paillier 开销实测**：在 `d=2000` 高频子空间、C=8 客户端下完整执行真实加密—
   同态累加—解密流程并计时（ε=1 演示档）；其余 ε 档的防御分词器使用数学上
   完全等价的明文模拟聚合（同态加密不改变数值，实测最大误差 3.6×10⁻¹² 已验证）。
   全维度 d=10000 的开销在报告中按线性外推并明确标注。
3. **随机种子**：逐阶段固定——语料划分 20260721；LDP 噪声 7；Paillier 11；
   中心 DP 21；PPL 抽样 5；影子注入 1234；界审计 101–105。所有表格数值可逐位复现。
   `requirements.txt` 已按实测环境锁定精确版本，跨版本重跑可能产生数值漂移。
4. **PKL 结果文件加载**：`results/*.pkl` 含自定义类实例，直接 `pickle.load`
   会报 `No module named 'bpe'`；加载前需将 `src/` 加入模块搜索路径：

   ```python
   import sys, pickle
   sys.path.insert(0, "src")
   obj = pickle.load(open("results/wordbpe_eps1.0.pkl", "rb"))
   ```

   JSON 结果文件（报告全部表格数值来源）无此限制，可直接读取。
4. **隐私单元**：单条 400 字符文本块（与 MIA 判定粒度一致）；块级 ℓ1 截断
   C_BLK=30，即 Laplace 噪声敏感度 Δ=30。

## 7. 对应报告结论的主要数值

| 指标 | 数值 |
|---|---|
| IMIA-Tok 攻击 AUC（无防御） | 0.6702 |
| COMP 攻击 AUC（无防御） | 0.6386 |
| 压缩增益效应量 Cohen's d | 0.515 |
| ε=1 防御后 COMP-AUC | 0.4490（≈随机） |
| ε=1 fertility 退化 | +9.5%（截断基线 +30.7%） |
| ε=1 trigram BPC 退化 | +2.4%（无防御 3.014 → 3.086） |
| 中心 DP vs LDP 效用税（ε=1） | 约 0.035 BPC（3.051 → 3.086，相对约 1.1%） |
| 多种子界审计（ε=0.5, 5 种子） | TPR 1.66%±0.24%（理论界 1.65%） |
| Paillier-1024 加密（d=2000） | 25.74 s/客户端 |
| 密文通信 | 500 KB/客户端 |

## 8. 许可与引用

代码以 MIT 协议发布（见 `LICENSE`）。WikiText-2 数据集遵循其原始许可（CC BY-SA 4.0），
`data/` 内文件版权归原作者与 Salesforce 所有，仅用于学术复现。
