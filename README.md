# LDP-HE-Tok：大模型分词器阶段隐私泄露机制与差分隐私同态防御

《现代密码学》研究生课程报告（选题五）完整提交材料。

- `code/` — 全部实验代码、数据、结果与一键复现脚本（详见 `code/README.md`）
- `paper/` — 论文 LaTeX 源文件与最终 PDF（详见 `paper/README.md`）

## 快速开始

```bash
cd code
python -m venv .venv && .venv/Scripts/activate   # Windows
# source .venv/bin/activate                      # Linux/macOS
pip install -r requirements.txt
cd src && python run_all.py
```

全流程约 10–15 分钟，产出报告全部数值（`code/results/`）与插图（`code/figures/`）。

## 许可

代码与论文以 MIT 协议发布；`code/data/` 内 WikiText-2 数据集遵循其原始
许可 CC BY-SA 4.0，仅作学术复现用途。
