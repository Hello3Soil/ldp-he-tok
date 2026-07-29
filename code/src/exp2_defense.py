# -*- coding: utf-8 -*-
"""实验二：LDP + Paillier 同态加法的分词器词频安全重构与防御评估。

威胁模型：聚合服务器“诚实且好奇”，不可信；隐私单元为单条文本块
（与成员推断攻击的判定粒度一致）。

防御流程（对应报告协议 \Pi_{LDP-HE}）：
  1) 各客户端本地统计公开词表骨架 V 上的词频向量，块级 l1 截断（每块 <= C）
  2) 每个客户端为本地直方图注入 Laplace(Delta/eps) 噪声（Delta = C，块级敏感度）
  3) 客户端用 Paillier 公钥逐分量加密加噪向量并上传
  4) 服务器在密文域同态累加，解密方解密得到全局加噪词频表（负计数截断为 0）
  5) 词表构建方在加噪词频表上运行频率驱动 BPE，得到防御分词器

阶段：
  --stage freq      统计词频、注入噪声（各 eps）、保存聚合直方图
  --stage paillier  对 eps=1 跑完整真实 Paillier 流程并实测开销
  --stage train     训练各 eps 的防御 WordBPE（含 NoDefense 与四档截断基线）
  --stage eval      攻击复测 + 效用指标 + trigram PPL + 汇总
"""
import argparse
import os
import pickle
import time
import numpy as np

from common import (load_wikitext, split_corpus, auc_score, tpr_at_fpr,
                    save_json, RES_DIR)
from bpe import build_word_freq, WordBPE

N_CLIENT = 8
DIM = 10000           # 公开词表骨架大小
DIM_HE_DEMO = 2000    # Paillier 实测开销演示维度（生产外推见报告）
C_BLK = 30            # 块级 l1 截断阈值（敏感度 Delta）
EPS_LIST = [8.0, 4.0, 2.0, 1.0, 0.5]
N_MERGES = 8000
FREQ_PKL = os.path.join(RES_DIR, "freq_tables.pkl")
TOK_PKL = os.path.join(RES_DIR, "wordbpe_{}.pkl")


# ---------------- 阶段 1：词频与噪声 ----------------

def client_vectors(lines, vocab_list, vocab_idx, rng):
    """把客户端语料转成块级截断后的词频向量。"""
    import re
    pat = re.compile(r"\w+|[^\w\s]", re.UNICODE)
    vec = np.zeros(len(vocab_list), dtype=np.float64)
    for ln in lines:
        words = [w for w in pat.findall(ln) if w in vocab_idx]
        if len(words) > C_BLK:                       # 块级 l1 截断
            keep = rng.choice(len(words), size=C_BLK, replace=False)
            words = [words[i] for i in keep]
        for w in words:
            vec[vocab_idx[w]] += 1.0
    return vec


def stage_freq(D_bg, D_in):
    rng = np.random.default_rng(7)
    corpus = D_bg + D_in                              # 协作语料 20000 块
    rng.shuffle(corpus)
    # 公开词表骨架：来自背景语料的 top-DIM 高频词（视为公开知识）
    wf_bg = build_word_freq(D_bg)
    vocab_list = [w for w, _ in sorted(wf_bg.items(), key=lambda kv: -kv[1])[:DIM]]
    vocab_idx = {w: i for i, w in enumerate(vocab_list)}

    shards = [corpus[i::N_CLIENT] for i in range(N_CLIENT)]
    client_vecs = []
    for i, sh in enumerate(shards):
        v = client_vectors(sh, vocab_list, vocab_idx, rng)
        client_vecs.append(v)
        print(f"  客户端 {i}: 块数={len(sh)}  l1={v.sum():.0f}  非零维={int((v > 0).sum())}")
    client_vecs = np.stack(client_vecs)
    h_true = client_vecs.sum(axis=0)

    tables = {"vocab_list": vocab_list, "h_true": h_true,
              "client_vecs": client_vecs, "noisy": {}}
    for eps in EPS_LIST:
        scale = C_BLK / eps                          # Laplace(Delta/eps), Delta=C_BLK
        noisy_clients = client_vecs + rng.laplace(0.0, scale, size=client_vecs.shape)
        h_noisy = np.clip(noisy_clients.sum(axis=0), 0.0, None)   # 负计数截断
        tables["noisy"][eps] = h_noisy
        # 频率保真度：top-200 高频词的相对误差
        top = np.argsort(-h_true)[:200]
        rel = np.abs(h_noisy[top] - h_true[top]) / np.maximum(h_true[top], 1.0)
        print(f"  eps={eps}: top-200 词频相对误差 = {rel.mean():.4f}")
        tables.setdefault("freq_err", {})[eps] = float(rel.mean())

    with open(FREQ_PKL, "wb") as f:
        pickle.dump(tables, f)
    print("[freq] 已保存", FREQ_PKL)


# ---------------- 阶段 2：真实 Paillier 同态聚合（eps=1） ----------------

def stage_paillier():
    out_path = os.path.join(RES_DIR, "he_overhead.json")
    if os.path.exists(out_path):
        print("[paillier] he_overhead.json 已存在，跳过（删除该文件可重跑）")
        return
    import phe
    with open(FREQ_PKL, "rb") as f:
        tables = pickle.load(f)
    client_vecs = tables["client_vecs"][:, :DIM_HE_DEMO]   # 开销实测在高频子空间
    rng = np.random.default_rng(11)
    eps = 1.0
    noisy_clients = client_vecs + rng.laplace(0.0, C_BLK / eps, size=client_vecs.shape)
    d = noisy_clients.shape[1]

    t0 = time.perf_counter()
    pub, priv = phe.generate_paillier_keypair(n_length=1024)
    t_keygen = time.perf_counter() - t0

    # 客户端：逐分量加密（全维度，零/负分量同样加密以免泄露稀疏模式）
    enc_all = []
    t_enc = 0.0
    for i in range(N_CLIENT):
        t0 = time.perf_counter()
        enc_all.append([pub.encrypt(float(x)) for x in noisy_clients[i]])
        t_enc += time.perf_counter() - t0
    ct_bytes = sum(c.ciphertext().bit_length() for row in enc_all for c in row) // 8

    # 服务器：密文域同态累加
    t0 = time.perf_counter()
    agg = enc_all[0]
    for i in range(1, N_CLIENT):
        agg = [a + b for a, b in zip(agg, enc_all[i])]
    t_agg = time.perf_counter() - t0

    # 解密方：解密并截断负计数
    t0 = time.perf_counter()
    h_dec = np.array([priv.decrypt(c) for c in agg], dtype=np.float64)
    t_dec = time.perf_counter() - t0

    h_ref = noisy_clients.sum(axis=0)
    err = float(np.max(np.abs(h_dec - h_ref)))
    overhead = {
        "scheme": "Paillier", "n_length": 1024, "dim": int(d),
        "dim_full_vocab": DIM,
        "n_client": N_CLIENT, "eps_demo": eps,
        "keygen_s": t_keygen,
        "enc_total_s": t_enc, "enc_per_client_s": t_enc / N_CLIENT,
        "agg_s": t_agg, "dec_s": t_dec,
        "ct_bytes_total": int(ct_bytes),
        "ct_kb_per_client": ct_bytes / N_CLIENT / 1024.0,
        "max_abs_err": err,
        "plain_agg_s": 0.0,
    }
    # 明文聚合对照（数值上同态结果与明文一致，差异仅为编码误差）
    t0 = time.perf_counter()
    _ = noisy_clients.sum(axis=0)
    overhead["plain_agg_s"] = time.perf_counter() - t0

    save_json(overhead, "he_overhead.json")
    print(f"[paillier] keygen={t_keygen:.2f}s enc/client={t_enc/N_CLIENT:.2f}s "
          f"agg={t_agg:.2f}s dec={t_dec:.2f}s 通信/客户端={overhead['ct_kb_per_client']:.0f}KB "
          f"最大数值误差={err:.2e}")


# ---------------- 阶段 3：训练防御分词器 ----------------

def freq_to_wordtable(vocab_list, h):
    return {w: float(c) for w, c in zip(vocab_list, h) if c > 0}


def train_one(name, word_freq):
    path = TOK_PKL.format(name)
    if os.path.exists(path):
        print(f"  [train] {name}: 缓存命中，跳过")
        return
    t0 = time.perf_counter()
    wb = WordBPE().fit(word_freq, n_merges=N_MERGES, min_pair_count=2)
    with open(path, "wb") as f:
        pickle.dump(wb, f)
    print(f"  [train] {name}: {time.perf_counter()-t0:.1f}s, 符号数={len(wb.symbols)}")


def stage_train(D_bg):
    with open(FREQ_PKL, "rb") as f:
        tables = pickle.load(f)
    vocab_list, h_true = tables["vocab_list"], tables["h_true"]

    # 攻击者参照分词器：仅在公开背景语料上明文训练
    wf_bg = build_word_freq(D_bg)
    train_one("ref", {w: c for w, c in wf_bg.items() if w in set(vocab_list)})
    # NoDefense 基线：明文聚合频率
    train_one("inf", freq_to_wordtable(vocab_list, h_true))
    # 截断基线（对应自适应防御思想：剔除低频词与低频合并），扫描四档阈值
    for tau in [10, 50, 200, 500]:
        h_trunc = np.where(h_true >= float(tau), h_true, 0.0)
        train_one(f"trunc{tau}", freq_to_wordtable(vocab_list, h_trunc))
    # 各 eps 的 LDP-HE 防御分词器
    for eps in EPS_LIST:
        train_one(f"eps{eps}", freq_to_wordtable(vocab_list, tables["noisy"][eps]))


# ---------------- 阶段 4：评估 ----------------

def load_wb(name):
    with open(TOK_PKL.format(name), "rb") as f:
        return pickle.load(f)


def wb_len(tok, texts):
    return np.array([len(tok.encode(t)) for t in texts], dtype=np.float64)


def wb_fertility(tok, texts):
    lens = wb_len(tok, texts)
    chars = np.array([max(len(t), 1) for t in texts], dtype=np.float64)
    return lens / chars


def wb_rare(tok, tok_ref, texts):
    ref_syms = set(tok_ref.symbols)
    ratios = []
    for t in texts:
        syms = tok.encode(t)
        if not syms:
            ratios.append(0.0)
            continue
        ratios.append(sum(1 for s in syms if s not in ref_syms) / len(syms))
    return np.array(ratios)


def char_frag_rate(tok, texts):
    """单字符碎片率：编码后长度为 1 的子词占比（词表破碎程度）。"""
    frag = 0
    tot = 0
    for t in texts:
        syms = tok.encode(t)
        tot += len(syms)
        frag += sum(1 for s in syms if len(s) <= 2)   # 含 </w> 的单字符碎片
    return frag / max(tot, 1)


def stage_eval(D_bg, D_in, D_out):
    cand = D_in + D_out
    labels = np.array([1] * len(D_in) + [0] * len(D_out))
    tok_ref = load_wb("ref")
    len_ref = wb_len(tok_ref, cand)

    names = (["inf", "trunc10", "trunc50", "trunc200", "trunc500"]
             + [f"eps{e}" for e in EPS_LIST])
    out = {"n_client": N_CLIENT, "dim": DIM, "c_blk": C_BLK,
           "n_merges": N_MERGES, "configs": {}}
    scores_dump = {}

    for name in names:
        tok = load_wb(name)
        len_def = wb_len(tok, cand)
        gain = len_ref / np.maximum(len_def, 1.0)
        rare = wb_rare(tok, tok_ref, cand)
        scores_dump[name] = {"gain": gain, "rare": rare}
        fert = float(wb_fertility(tok, D_out).mean())
        frag = float(char_frag_rate(tok, D_out))
        cfg = {
            "vocab_size": len(tok.symbols),
            "comp": {"auc": auc_score(labels, gain),
                      "tpr@1%": tpr_at_fpr(labels, gain, 0.01)[0]},
            "rare": {"auc": auc_score(labels, rare),
                      "tpr@1%": tpr_at_fpr(labels, rare, 0.01)[0]},
            "fertility": fert,
            "char_frag_rate": frag,
        }
        out["configs"][name] = cfg
        print(f"  {name:>7}: COMP-AUC={cfg['comp']['auc']:.4f} "
              f"RARE-AUC={cfg['rare']['auc']:.4f} "
              f"fertility={fert:.4f} frag={frag:.4f}")

    # 词表 Jaccard 相似度（相对 NoDefense）
    base_syms = set(load_wb("inf").symbols)
    for name in names[1:]:
        s = set(load_wb(name).symbols)
        out["configs"][name]["vocab_jaccard"] = len(s & base_syms) / max(len(s | base_syms), 1)

    with open(os.path.join(RES_DIR, "defense_scores.pkl"), "wb") as f:
        pickle.dump({"labels": labels, "scores": scores_dump}, f)

    with open(FREQ_PKL, "rb") as f:
        out["freq_err"] = pickle.load(f).get("freq_err", {})
    save_json(out, "defense_results.json")
    print("[eval] 已保存 defense_results.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["freq", "paillier", "train", "eval"], required=True)
    args = ap.parse_args()
    train_lines, test_lines = load_wikitext()
    D_bg, D_in, D_out = split_corpus(train_lines, test_lines)
    if args.stage == "freq":
        stage_freq(D_bg, D_in)
    elif args.stage == "paillier":
        stage_paillier()
    elif args.stage == "train":
        stage_train(D_bg)
    else:
        stage_eval(D_bg, D_in, D_out)


if __name__ == "__main__":
    main()
