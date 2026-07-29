# -*- coding: utf-8 -*-
"""实验一：分词器成员推断攻击（MIA）复现与改进。

实现三类攻击：
  1) COMP  —— 压缩增益攻击：成员文本在目标分词器下被压缩得更短
  2) RARE  —— 特有子词攻击：目标分词器含有参照分词器没有的合并规则，
              成员文本命中这些“私有”子词的比例更高
  3) IMIA-Tok —— 模仿型攻击（对 IMIA, USENIX Sec'26 的分词器适配）：
              训练 K 个影子分词器并随机注入候选样本，学习
              “编码特征 -> 成员身份”的攻击分类器
用法：
  py -3 exp1_attack.py --stage train   # 训练目标/参照/影子分词器（缓存）
  py -3 exp1_attack.py --stage score   # 计算攻击指标并保存结果
"""
import argparse
import os
import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from common import (load_wikitext, split_corpus, train_hf_bpe, enc_len,
                    fertility, auc_score, tpr_at_fpr, roc_curve_points,
                    save_json, TOK_DIR, RES_DIR)

VOCAB = 16000
N_SHADOW = 8


def tok_path(name):
    return os.path.join(TOK_DIR, f"{name}.json")


def stage_train(D_bg, D_in, D_out):
    cand = D_in + D_out  # 候选池 6500 条（4000 成员 + 2500 非成员）
    rng = np.random.default_rng(1234)

    print("[train] 目标分词器 T_v（D_bg ∪ D_in）...")
    train_hf_bpe(D_bg + D_in, VOCAB, tok_path("target"))
    print("[train] 参照分词器 T_ref（仅 D_bg）...")
    train_hf_bpe(D_bg, VOCAB, tok_path("ref"))

    inject_masks = np.zeros((N_SHADOW, len(cand)), dtype=np.int8)
    for k in range(N_SHADOW):
        bg_sub = rng.choice(len(D_bg), size=16000, replace=False)
        inject = rng.random(len(cand)) < 0.5
        inject_masks[k] = inject.astype(np.int8)
        lines = [D_bg[i] for i in bg_sub] + [cand[j] for j in np.where(inject)[0]]
        print(f"[train] 影子分词器 {k + 1}/{N_SHADOW}（注入 {int(inject.sum())} 条候选）...")
        train_hf_bpe(lines, VOCAB, tok_path(f"shadow{k}"))
    np.save(os.path.join(RES_DIR, "inject_masks.npy"), inject_masks)
    print("[train] 完成。")


def features(tok, tok_ref, texts):
    """对每条文本提取 3 维编码特征。"""
    lv = enc_len(tok, texts).astype(np.float64)
    lr = enc_len(tok_ref, texts).astype(np.float64)
    gain = lr / np.maximum(lv, 1.0)
    fert = fertility(tok, texts)
    return np.stack([lv, gain, fert], axis=1)


def rare_ratio(tok, tok_ref, texts):
    """目标分词器“私有”子词（参照分词器词表之外）在编码中的占比。"""
    vocab_ref = set(tok_ref.get_vocab().keys())
    encs = tok.encode_batch(texts, add_special_tokens=False)
    ratios = []
    for e in encs:
        if len(e.tokens) == 0:
            ratios.append(0.0)
            continue
        rare = sum(1 for t in e.tokens if t not in vocab_ref)
        ratios.append(rare / len(e.tokens))
    return np.array(ratios, dtype=np.float64)


def stage_score(D_bg, D_in, D_out):
    from tokenizers import Tokenizer as _Tok
    cand = D_in + D_out
    labels = np.array([1] * len(D_in) + [0] * len(D_out))

    tok_v = _Tok.from_file(tok_path("target"))
    tok_ref = _Tok.from_file(tok_path("ref"))

    # ---------- 攻击 1: COMP ----------
    gain_v = features(tok_v, tok_ref, cand)[:, 1]
    auc_comp = auc_score(labels, gain_v)
    tpr1_comp, _ = tpr_at_fpr(labels, gain_v, 0.01)
    tpr01_comp, _ = tpr_at_fpr(labels, gain_v, 0.001)

    # ---------- 攻击 2: RARE ----------
    rare = rare_ratio(tok_v, tok_ref, cand)
    auc_rare = auc_score(labels, rare)
    tpr1_rare, _ = tpr_at_fpr(labels, rare, 0.01)
    tpr01_rare, _ = tpr_at_fpr(labels, rare, 0.001)

    # ---------- 攻击 3: IMIA-Tok ----------
    masks = np.load(os.path.join(RES_DIR, "inject_masks.npy"))
    X_train, y_train = [], []
    for k in range(N_SHADOW):
        tok_k = _Tok.from_file(tok_path(f"shadow{k}"))
        feats_k = features(tok_k, tok_ref, cand)
        X_train.append(feats_k)
        y_train.append(masks[k])
    X_train = np.concatenate(X_train, axis=0)
    y_train = np.concatenate(y_train, axis=0)
    scaler = StandardScaler().fit(X_train)
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(scaler.transform(X_train), y_train)

    feats_v = features(tok_v, tok_ref, cand)
    score_imia = clf.predict_proba(scaler.transform(feats_v))[:, 1]
    auc_imia = auc_score(labels, score_imia)
    tpr1_imia, _ = tpr_at_fpr(labels, score_imia, 0.01)
    tpr01_imia, _ = tpr_at_fpr(labels, score_imia, 0.001)

    # ---------- 效应量（成员 vs 非成员压缩增益差） ----------
    g_in, g_out = gain_v[labels == 1], gain_v[labels == 0]
    cohen_d = (g_in.mean() - g_out.mean()) / np.sqrt(
        (g_in.var() + g_out.var()) / 2.0 + 1e-12)

    results = {
        "n_member": int(len(D_in)), "n_nonmember": int(len(D_out)),
        "vocab": VOCAB, "n_shadow": N_SHADOW,
        "attacks": {
            "COMP": {"auc": auc_comp, "tpr@1%": tpr1_comp, "tpr@0.1%": tpr01_comp,
                      "roc": roc_curve_points(labels, gain_v)},
            "RARE": {"auc": auc_rare, "tpr@1%": tpr1_rare, "tpr@0.1%": tpr01_rare,
                      "roc": roc_curve_points(labels, rare)},
            "IMIA-Tok": {"auc": auc_imia, "tpr@1%": tpr1_imia, "tpr@0.1%": tpr01_imia,
                          "roc": roc_curve_points(labels, score_imia)},
        },
        "gain_stats": {
            "member_mean": float(g_in.mean()), "member_std": float(g_in.std()),
            "nonmember_mean": float(g_out.mean()), "nonmember_std": float(g_out.std()),
            "cohen_d": float(cohen_d),
        },
        "imia_coef": clf.coef_[0].tolist(),
    }

    # 特征分布直方图（绘图用）
    bins = np.linspace(np.percentile(gain_v, 1), np.percentile(gain_v, 99), 60)
    h_in, edges = np.histogram(g_in, bins=bins, density=True)
    h_out, _ = np.histogram(g_out, bins=bins, density=True)
    results["hist"] = {"bin_centers": ((edges[:-1] + edges[1:]) / 2).tolist(),
                        "member": h_in.tolist(), "nonmember": h_out.tolist()}

    save_json(results, "attack_results.json")
    # 保存原始得分供防御实验复用
    with open(os.path.join(RES_DIR, "attack_scores.pkl"), "wb") as f:
        pickle.dump({"labels": labels, "gain_v": gain_v, "rare": rare,
                      "score_imia": score_imia}, f)
    print(f"COMP     AUC={auc_comp:.4f}  TPR@1%={tpr1_comp:.4f}  TPR@0.1%={tpr01_comp:.4f}")
    print(f"RARE     AUC={auc_rare:.4f}  TPR@1%={tpr1_rare:.4f}  TPR@0.1%={tpr01_rare:.4f}")
    print(f"IMIA-Tok AUC={auc_imia:.4f}  TPR@1%={tpr1_imia:.4f}  TPR@0.1%={tpr01_imia:.4f}")
    print(f"gain: member={g_in.mean():.4f}±{g_in.std():.4f}  "
          f"nonmember={g_out.mean():.4f}±{g_out.std():.4f}  Cohen's d={cohen_d:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["train", "score"], required=True)
    args = ap.parse_args()
    train_lines, test_lines = load_wikitext()
    D_bg, D_in, D_out = split_corpus(train_lines, test_lines)
    print(f"语料: |D_bg|={len(D_bg)} |D_in|={len(D_in)} |D_out|={len(D_out)}")
    if args.stage == "train":
        stage_train(D_bg, D_in, D_out)
    else:
        stage_score(D_bg, D_in, D_out)


if __name__ == "__main__":
    main()
