# -*- coding: utf-8 -*-
"""实验三（扩展）：评审补强的四组实验。

  --stage cdp    中心 DP（C=1，可信聚合）基线：全局直方图一次加噪，
                 与同 eps 的 LDP（C=8）对照，量化"LDP 效用税"
  --stage ppl    子词 trigram 困惑度（add-k 平滑）：下游语言建模质量实测
  --stage imia   最强攻击 IMIA-Tok 对防御分词器的复测（黑盒迁移）
  --stage audit  多种子（5 个噪声种子）DP 界审计，输出 TPR 均值与标准差

所有子结果带 JSON 缓存，超时/中断后重跑自动续算。
"""
import argparse
import json
import math
import os
import pickle
from collections import Counter

import numpy as np

from common import (load_wikitext, split_corpus, auc_score, tpr_at_fpr,
                    save_json, RES_DIR)
from bpe import build_word_freq, WordBPE
from exp2_defense import (FREQ_PKL, TOK_PKL, EPS_LIST, C_BLK, N_CLIENT,
                          freq_to_wordtable, train_one, load_wb, wb_len,
                          wb_fertility, wb_rare, char_frag_rate)

CDP_EPS = [1.0, 2.0]          # 中心 DP 对照档
AUDIT_EPS = [1.0, 0.5]        # 多种子审计档
AUDIT_SEEDS = [101, 102, 103, 104, 105]
PPL_TRAIN_N = 4000            # trigram 训练子样本
PPL_K = 0.1                   # add-k 平滑
EXP3_JSON = os.path.join(RES_DIR, "exp3_results.json")


def _load():
    with open(EXP3_JSON, encoding="utf-8") as f:
        return json.load(f)


def _save(d):
    with open(EXP3_JSON, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)


def _get(section):
    d = _load() if os.path.exists(EXP3_JSON) else {}
    return d, d.setdefault(section, {})


# ---------------- 中心 DP 基线 ----------------

def stage_cdp(D_bg, D_in, D_out):
    with open(FREQ_PKL, "rb") as f:
        tables = pickle.load(f)
    vocab_list, h_true = tables["vocab_list"], tables["h_true"]
    out, sec = _get("cdp")

    for eps in CDP_EPS:
        name = f"cdp{eps}"
        if name not in sec:
            rng = np.random.default_rng(21)
            # 中心 DP：可信聚合器对全局直方图加一次 Laplace(Delta/eps)
            h_cdp = np.clip(h_true + rng.laplace(0.0, C_BLK / eps, size=h_true.shape),
                            0.0, None)
            top = np.argsort(-h_true)[:200]
            rel = np.abs(h_cdp[top] - h_true[top]) / np.maximum(h_true[top], 1.0)
            sec[name] = {"freq_err": float(rel.mean())}
            _save(out)
            print(f"  [cdp] eps={eps}: top-200 词频相对误差 = {rel.mean():.4f}")
        train_one(name, freq_to_wordtable(vocab_list,
                  np.clip(h_true + np.random.default_rng(21).laplace(
                      0.0, C_BLK / eps, size=h_true.shape), 0.0, None)))

    # 指标评估（攻击复测 + 效用）
    cand = D_in + D_out
    labels = np.array([1] * len(D_in) + [0] * len(D_out))
    tok_ref = load_wb("ref")
    len_ref = wb_len(tok_ref, cand)
    base_syms = set(load_wb("inf").symbols)
    for eps in CDP_EPS:
        name = f"cdp{eps}"
        if "comp" in sec.get(name, {}):
            continue
        tok = load_wb(name)
        gain = len_ref / np.maximum(wb_len(tok, cand), 1.0)
        rare = wb_rare(tok, tok_ref, cand)
        s = set(tok.symbols)
        sec[name].update({
            "vocab_size": len(tok.symbols),
            "comp": {"auc": auc_score(labels, gain),
                      "tpr@1%": tpr_at_fpr(labels, gain, 0.01)[0]},
            "rare": {"auc": auc_score(labels, rare),
                      "tpr@1%": tpr_at_fpr(labels, rare, 0.01)[0]},
            "fertility": float(wb_fertility(tok, D_out).mean()),
            "char_frag_rate": float(char_frag_rate(tok, D_out)),
            "vocab_jaccard": len(s & base_syms) / max(len(s | base_syms), 1),
        })
        _save(out)
        print(f"  [cdp] {name}: COMP-AUC={sec[name]['comp']['auc']:.4f} "
              f"fertility={sec[name]['fertility']:.4f}")
    print("[cdp] 完成")


# ---------------- trigram PPL ----------------

def _trigram_ppl(train_seqs, eval_seqs, n_symbols, eval_chars):
    """返回 (trigram PPL, bits-per-char)。BPC 以字符数归一，跨词表可比。"""
    bi, tri = Counter(), Counter()
    for s in train_seqs:
        s = ["<bos>"] + list(s)
        for i in range(len(s) - 1):
            bi[(s[i], s[i + 1])] += 1
        for i in range(len(s) - 2):
            tri[(s[i], s[i + 1], s[i + 2])] += 1
    V = n_symbols + 1
    ll, n = 0.0, 0
    for s in eval_seqs:
        s = ["<bos>"] + list(s)
        for i in range(len(s) - 2):
            c3 = tri.get((s[i], s[i + 1], s[i + 2]), 0)
            c2 = bi.get((s[i], s[i + 1]), 0)
            ll += math.log2((c3 + PPL_K) / (c2 + PPL_K * V))
            n += 1
    ppl = math.exp(-ll / max(n, 1) * math.log(2))
    bpc = -ll / max(eval_chars, 1)
    return ppl, bpc


def stage_ppl(D_bg, D_in, D_out):
    rng = np.random.default_rng(5)
    idx = rng.choice(len(D_bg), size=PPL_TRAIN_N, replace=False)
    train_texts = [D_bg[i] for i in idx]
    out, sec = _get("ppl")

    n_chars = sum(max(len(t), 1) for t in D_out)
    names = (["inf", "trunc50", "trunc200", "cdp1.0", "cdp2.0"]
             + [f"eps{e}" for e in EPS_LIST])
    for name in names:
        if name in sec and "bpc" in sec[name]:
            continue
        tok = load_wb(name)
        train_seqs = [tok.encode(t) for t in train_texts]
        eval_seqs = [tok.encode(t) for t in D_out]
        ppl, bpc = _trigram_ppl(train_seqs, eval_seqs, len(tok.symbols),
                                n_chars)
        sec[name] = {"trigram_ppl": ppl, "bpc": bpc}
        _save(out)
        print(f"  [ppl] {name:>8}: trigram PPL = {ppl:.2f}  BPC = {bpc:.4f}")

    # HF target 锚点（真实 LLM 风格 BPE，V=16000）
    if "hf_target" not in sec or "bpc" not in sec["hf_target"]:
        from tokenizers import Tokenizer as _Tok
        tok = _Tok.from_file(os.path.join(
            os.path.dirname(RES_DIR), "tokenizers", "target.json"))
        train_seqs = [e.tokens for e in tok.encode_batch(train_texts)]
        eval_seqs = [e.tokens for e in tok.encode_batch(D_out)]
        ppl, bpc = _trigram_ppl(train_seqs, eval_seqs, tok.get_vocab_size(),
                                n_chars)
        sec["hf_target"] = {"trigram_ppl": ppl, "bpc": bpc}
        _save(out)
        print(f"  [ppl] hf_target: trigram PPL = {ppl:.2f}  BPC = {bpc:.4f}")
    print("[ppl] 完成")


# ---------------- IMIA-Tok 防御复测 ----------------

def stage_imia(D_bg, D_in, D_out):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from tokenizers import Tokenizer as _Tok

    tok_dir = os.path.join(os.path.dirname(RES_DIR), "tokenizers")
    cand = D_in + D_out
    labels = np.array([1] * len(D_in) + [0] * len(D_out))
    tok_ref_hf = _Tok.from_file(os.path.join(tok_dir, "ref.json"))
    len_ref_hf = np.array([len(e.tokens) for e in tok_ref_hf.encode_batch(cand)],
                          dtype=np.float64)
    masks = np.load(os.path.join(RES_DIR, "inject_masks.npy"))

    def feats_hf(tok_hf):
        lv = np.array([len(e.tokens) for e in tok_hf.encode_batch(cand)],
                      dtype=np.float64)
        gain = len_ref_hf / np.maximum(lv, 1.0)
        fert = lv / np.array([max(len(t), 1) for t in cand], dtype=np.float64)
        return np.stack([lv, gain, fert], axis=1)

    def feats_wb(tok_wb):
        lv = wb_len(tok_wb, cand)
        gain = len_ref_hf / np.maximum(lv, 1.0)
        fert = lv / np.array([max(len(t), 1) for t in cand], dtype=np.float64)
        return np.stack([lv, gain, fert], axis=1)

    # 与实验一完全一致：8 影子特征 + 注入标签训练 LR
    X, y = [], []
    for k in range(8):
        tok_k = _Tok.from_file(os.path.join(tok_dir, f"shadow{k}.json"))
        X.append(feats_hf(tok_k))
        y.append(masks[k])
    X = np.concatenate(X)
    y = np.concatenate(y)
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(scaler.transform(X), y)

    out, sec = _get("imia_defense")
    for name in ["inf", "eps1.0", "eps0.5", "cdp1.0"]:
        if name in sec:
            continue
        tok = load_wb(name)
        sc = clf.predict_proba(scaler.transform(feats_wb(tok)))[:, 1]
        sec[name] = {"auc": auc_score(labels, sc),
                     "tpr@1%": tpr_at_fpr(labels, sc, 0.01)[0],
                     "tpr@0.1%": tpr_at_fpr(labels, sc, 0.001)[0]}
        _save(out)
        print(f"  [imia] {name:>7}: AUC={sec[name]['auc']:.4f} "
              f"TPR@1%={sec[name]['tpr@1%']:.4f}")
    print("[imia] 完成")


# ---------------- 多种子界审计 ----------------

def stage_audit(D_bg, D_in, D_out):
    with open(FREQ_PKL, "rb") as f:
        tables = pickle.load(f)
    vocab_list = tables["vocab_list"]
    client_vecs = tables["client_vecs"]
    cand = D_in + D_out
    labels = np.array([1] * len(D_in) + [0] * len(D_out))
    tok_ref = load_wb("ref")
    len_ref = wb_len(tok_ref, cand)
    out, sec = _get("audit")

    for eps in AUDIT_EPS:
        key = f"eps{eps}"
        rec = sec.setdefault(key, {"seeds": {}})
        for seed in AUDIT_SEEDS:
            skey = str(seed)
            if skey in rec["seeds"]:
                continue
            rng = np.random.default_rng(seed)
            noisy = client_vecs + rng.laplace(0.0, C_BLK / eps,
                                              size=client_vecs.shape)
            h = np.clip(noisy.sum(axis=0), 0.0, None)
            wb = WordBPE().fit(freq_to_wordtable(vocab_list, h),
                               n_merges=8000, min_pair_count=2)
            gain = len_ref / np.maximum(wb_len(wb, cand), 1.0)
            a = auc_score(labels, gain)
            g = gain if a >= 0.5 else -gain
            rec["seeds"][skey] = {
                "auc": max(a, 1 - a),
                "tpr@1%": tpr_at_fpr(labels, g, 0.01)[0],
            }
            _save(out)
            print(f"  [audit] eps={eps} seed={seed}: "
                  f"AUC={rec['seeds'][skey]['auc']:.4f} "
                  f"TPR@1%={rec['seeds'][skey]['tpr@1%']:.4f}")
        tprs = [v["tpr@1%"] for v in rec["seeds"].values()]
        rec["tpr_mean"] = float(np.mean(tprs))
        rec["tpr_std"] = float(np.std(tprs))
        rec["bound"] = float(min(1.0, math.exp(eps) * 0.01))
        _save(out)
        print(f"  [audit] eps={eps}: TPR@1% = {rec['tpr_mean']:.4f}"
              f"±{rec['tpr_std']:.4f}（界 {rec['bound']:.4f}）")
    print("[audit] 完成")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["cdp", "ppl", "imia", "audit"],
                    required=True)
    args = ap.parse_args()
    train_lines, test_lines = load_wikitext()
    D_bg, D_in, D_out = split_corpus(train_lines, test_lines)
    {"cdp": stage_cdp, "ppl": stage_ppl, "imia": stage_imia,
     "audit": stage_audit}[args.stage](D_bg, D_in, D_out)


if __name__ == "__main__":
    main()
