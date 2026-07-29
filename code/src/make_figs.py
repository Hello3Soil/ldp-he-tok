# -*- coding: utf-8 -*-
"""汇总实验结果并生成报告图表（SCI 期刊风格，英文标注，600dpi 矢量输出）。"""
import json
import os
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RES_DIR, FIG_DIR
from common import auc_score as _auc, tpr_at_fpr as _tpr

# ---- SCI 一区绘图规范：Times 字体 / Okabe-Ito 色盲安全色板 / 刻度内指 ----
C_BLUE, C_VERM, C_GREEN, C_ORANGE = "#0072B2", "#D55E00", "#009E73", "#E69F00"
C_GRAY = "#7F7F7F"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "axes.linewidth": 0.9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "figure.dpi": 600,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "lines.linewidth": 1.5,
    "lines.markersize": 4.5,
})

with open(os.path.join(RES_DIR, "attack_results.json"), encoding="utf-8") as f:
    ATK = json.load(f)
with open(os.path.join(RES_DIR, "defense_results.json"), encoding="utf-8") as f:
    DEF = json.load(f)
with open(os.path.join(RES_DIR, "he_overhead.json"), encoding="utf-8") as f:
    HE = json.load(f)


def save(fig, name):
    fig.savefig(os.path.join(FIG_DIR, name + ".png"))
    fig.savefig(os.path.join(FIG_DIR, name + ".pdf"))
    plt.close(fig)
    print("saved", name)


def panel_tag(ax, tag):
    ax.set_title(tag, loc="left", fontweight="bold", fontsize=10, pad=4)


# ---------- 图1：攻击 ROC（对数横轴突出低 FPR 区域） ----------
fig, ax = plt.subplots(figsize=(3.5, 3.0))
styles = {"COMP": (C_VERM, "-", "o"), "RARE": (C_ORANGE, "--", "s"),
          "IMIA-Tok": (C_BLUE, "-.", "^")}
for name, (c, ls, mk) in styles.items():
    fpr, tpr = ATK["attacks"][name]["roc"]
    auc = ATK["attacks"][name]["auc"]
    mar = max(1, len(fpr) // 8)
    ax.plot(fpr, tpr, ls, color=c, marker=mk, markevery=mar, mfc="white",
            mew=1.0, label=f"{name} (AUC = {auc:.3f})")
ax.plot([1e-3, 1], [1e-3, 1], ":", color=C_GRAY, lw=1.1, label="Random guess")
ax.set_xscale("log")
ax.set_xlim(1e-3, 1.0)
ax.set_ylim(0, 1.02)
ax.set_xlabel("False positive rate (log scale)")
ax.set_ylabel("True positive rate")
ax.legend(loc="upper left", handlelength=2.4)
save(fig, "fig1_attack_roc")

# ---------- 图2：压缩增益分布 ----------
fig, ax = plt.subplots(figsize=(3.5, 2.8))
h = ATK["hist"]
ax.plot(h["bin_centers"], h["member"], color=C_VERM, lw=1.5, label="Member")
ax.fill_between(h["bin_centers"], h["member"], color=C_VERM, alpha=0.18, lw=0)
ax.plot(h["bin_centers"], h["nonmember"], color=C_BLUE, lw=1.5, label="Non-member")
ax.fill_between(h["bin_centers"], h["nonmember"], color=C_BLUE, alpha=0.18, lw=0)
d = ATK["gain_stats"]["cohen_d"]
ax.set_xlabel(r"Compression gain $g(x)=|\mathcal{T}_{\mathrm{ref}}(x)|/|\mathcal{T}_{v}(x)|$")
ax.set_ylabel("Density")
ax.legend(loc="upper right")
ax.text(0.02, 0.96, rf"Cohen's $d$ = {d:.2f}", transform=ax.transAxes,
        fontsize=8, va="top")
save(fig, "fig2_gain_dist")

# ---------- 图3：隐私-效用权衡 ----------
order = ["inf", "eps8.0", "eps4.0", "eps2.0", "eps1.0", "eps0.5"]
xlabels = [r"$\infty$", "8", "4", "2", "1", "0.5"]
cfgs = DEF["configs"]
aucs = [cfgs[n]["comp"]["auc"] for n in order]
ferts = [cfgs[n]["fertility"] for n in order]
frags = [cfgs[n]["char_frag_rate"] for n in order]
x = np.arange(len(order))

trunc_names = ["trunc10", "trunc50", "trunc200", "trunc500"]
t_aucs = [cfgs[n]["comp"]["auc"] for n in trunc_names]
t_ferts = [cfgs[n]["fertility"] for n in trunc_names]

fig, (ax1, axf) = plt.subplots(1, 2, figsize=(7.0, 2.9))
ax2 = ax1.twinx()
ax2.tick_params(direction="in")
ax1.plot(x, aucs, "o-", color=C_VERM, mfc="white", mew=1.1)
ax2.plot(x, ferts, "s--", color=C_BLUE, mfc="white", mew=1.1)
ax2.plot(x, frags, "^:", color=C_GREEN, mfc="white", mew=1.1)
ax1.axhline(0.5, color=C_GRAY, ls=":", lw=1.0)
ax1.text(0.02, 0.508, "random guess", transform=ax1.get_yaxis_transform(),
         fontsize=7, color=C_GRAY, va="bottom")
# 双轴颜色编码代替图例：左轴=攻击 AUC（朱红），右轴=效用指标（蓝/绿）
ax2.text(2.3, 0.185, "char-frag rate (green dotted)", color=C_GREEN,
         fontsize=7, va="center")
ax1.set_xticks(x)
ax1.set_xticklabels(xlabels)
ax1.set_xlabel(r"LDP privacy budget $\varepsilon$")
ax1.set_ylabel("Attack AUC", color=C_VERM)
ax1.tick_params(axis="y", colors=C_VERM)
ax2.set_ylabel("Fertility / char-frag rate", color=C_BLUE)
ax2.tick_params(axis="y", colors=C_BLUE)
ax1.set_ylim(0.40, 0.62)
panel_tag(ax1, "(a)")

# (b) 防御前沿对比：Trunc 阈值扫描 vs 本文方案
axf.plot(t_ferts, t_aucs, "X--", color="black", lw=1.1, ms=6.5,
         mfc="white", mew=1.1, label=r"Trunc frontier ($\tau$ sweep)")
for n, fx, fy in zip(["10", "50", "200", "500"], t_ferts, t_aucs):
    axf.annotate(rf"$\tau$={n}", (fx, fy), textcoords="offset points",
                 xytext=(5, 4), fontsize=7)
axf.plot(ferts[1:], aucs[1:], "o-", color=C_VERM, mfc="white", mew=1.1,
         label=r"LDP-HE ($\varepsilon$ = 8$\rightarrow$0.5)")
axf.scatter([ferts[0]], [aucs[0]], marker="s", s=38, color=C_BLUE,
            zorder=5, label="No defense")
axf.set_xlabel("Fertility (lower = better utility)")
axf.set_ylabel("COMP attack AUC\n(lower = better privacy)")
axf.set_ylim(0.425, 0.578)
panel_tag(axf, "(b)")
axf.legend(fontsize=7.5, loc="upper right")
fig.tight_layout(w_pad=2.0)
save(fig, "fig3_tradeoff")

# ---------- 图4：(a) 理论界验证 (b) HE 开销 ----------
with open(os.path.join(RES_DIR, "defense_scores.pkl"), "rb") as f:
    _dsc = pickle.load(f)
_labels = _dsc["labels"]
_scores = _dsc["scores"]

fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.0, 2.9))

eps_names = ["eps8.0", "eps4.0", "eps2.0", "eps1.0", "eps0.5"]
eps_vals = [8, 4, 2, 1, 0.5]
tprs = []
for n in eps_names:      # 最优方向攻击者：AUC<0.5 时翻转得分
    g = _scores[n]["gain"]
    s = g if _auc(_labels, g) >= 0.5 else -g
    tprs.append(_tpr(_labels, s, 0.01)[0])
try:
    with open(os.path.join(RES_DIR, "exp3_results.json"), encoding="utf-8") as _f:
        _audit = json.load(_f).get("audit", {})
except FileNotFoundError:
    _audit = {}
fpr = 0.01
eps_grid = np.linspace(0.2, 8.5, 200)
bound = np.minimum(1.0, np.exp(eps_grid) * fpr)
axa.plot(eps_grid, bound, color=C_VERM, lw=1.6,
         label=r"DP bound $e^{\varepsilon}\cdot$FPR")
axa.scatter(eps_vals, tprs, facecolors="white", edgecolors=C_BLUE, zorder=5,
            s=26, lw=1.1, label="Single-seed TPR@1%FPR")
if _audit:
    axa.errorbar([1.0, 0.5],
                 [_audit["eps1.0"]["tpr_mean"], _audit["eps0.5"]["tpr_mean"]],
                 yerr=[_audit["eps1.0"]["tpr_std"], _audit["eps0.5"]["tpr_std"]],
                 fmt="D", color="black", ms=4.5, capsize=3, capthick=1.0,
                 elinewidth=1.0, zorder=6,
                 label="Multi-seed mean $\pm$ std (5 seeds)")
axa.axhline(fpr, color=C_GRAY, ls=":", lw=1.0, label="Random guess")
axa.set_xscale("log")
axa.set_yscale("log")
axa.set_xlabel(r"$\varepsilon$ (log scale)")
axa.set_ylabel("TPR (log scale)")
panel_tag(axa, "(a)")
axa.legend(loc="upper left", fontsize=7.4)

stages = ["KeyGen", "Enc/client", "HE aggregate", "Decrypt"]
times = [HE["keygen_s"], HE["enc_per_client_s"], HE["agg_s"], HE["dec_s"]]
bar_colors = [C_GRAY, C_VERM, C_ORANGE, C_BLUE]
bars = axb.bar(stages, times, width=0.62, color=bar_colors,
               edgecolor="black", linewidth=0.6, zorder=3)
axb.set_yscale("log")
axb.set_ylabel("Time (s, log scale)")
axb.set_ylim(5e-2, 1.2e2)
for b, t in zip(bars, times):
    axb.text(b.get_x() + b.get_width() / 2, t * 1.22, f"{t:.2f}",
             ha="center", fontsize=7.8)
axb.tick_params(axis="x", labelsize=8)
axb.grid(axis="y", ls=":", lw=0.5, color=C_GRAY, alpha=0.5, zorder=0)
axb.text(0.03, 0.95, f"Paillier-1024, $d$={HE['dim']}, $C$={HE['n_client']}, "
         f"{HE['ct_kb_per_client']:.0f} KB/client",
         transform=axb.transAxes, fontsize=7.6, va="top")
panel_tag(axb, "(b)")
fig.tight_layout(w_pad=2.0)
save(fig, "fig4_bound_he")

# ---------- 汇总表（供报告引用） ----------
summary = {
    "attack_table": {k: {"auc": v["auc"], "tpr1": v["tpr@1%"], "tpr01": v["tpr@0.1%"]}
                      for k, v in ATK["attacks"].items()},
    "gain_stats": ATK["gain_stats"],
    "defense_table": {n: cfgs[n] for n in ["inf"] + trunc_names + eps_names},
    "freq_err": DEF["freq_err"],
    "he": HE,
}
with open(os.path.join(RES_DIR, "summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print("summary.json written")
