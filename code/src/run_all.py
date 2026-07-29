# -*- coding: utf-8 -*-
"""一键复现入口：依次执行全部实验阶段并生成图表。
用法：  python run_all.py
说明：  分词器训练与 Paillier 实测阶段带磁盘缓存，中断后重新运行将自动续跑；
        攻击评估阶段每次重算（约 3-5 分钟）。Paillier 实测约 3-4 分钟（单线程 CPU）。
"""
import os
import subprocess
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))

STAGES = [
    ("实验一：训练目标/参照/影子分词器", ["exp1_attack.py", "--stage", "train"]),
    ("实验一：三类 MIA 攻击评分", ["exp1_attack.py", "--stage", "score"]),
    ("实验二：词频统计与 LDP 加噪", ["exp2_defense.py", "--stage", "freq"]),
    ("实验二：Paillier 同态聚合与开销实测", ["exp2_defense.py", "--stage", "paillier"]),
    ("实验二：防御分词器训练", ["exp2_defense.py", "--stage", "train"]),
    ("实验二：攻击复测与效用评估", ["exp2_defense.py", "--stage", "eval"]),
    ("实验三：中心 DP（C=1）基线", ["exp3_extended.py", "--stage", "cdp"]),
    ("实验三：trigram PPL/BPC 下游实测", ["exp3_extended.py", "--stage", "ppl"]),
    ("实验三：IMIA-Tok 防御复测", ["exp3_extended.py", "--stage", "imia"]),
    ("实验三：多种子 DP 界审计", ["exp3_extended.py", "--stage", "audit"]),
    ("汇总：生成全部图表与 summary.json", ["make_figs.py"]),
]


def main():
    for desc, cmd in STAGES:
        print("=" * 60)
        print(f"[run_all] {desc}")
        print("=" * 60)
        r = subprocess.run([sys.executable] + cmd)
        if r.returncode != 0:
            print(f"[run_all] 阶段失败：{desc}（退出码 {r.returncode}）")
            sys.exit(r.returncode)
    print("\n[run_all] 全部完成。结果见 results/，图表见 figures/")


if __name__ == "__main__":
    main()
