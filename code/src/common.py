# -*- coding: utf-8 -*-
"""公共工具：语料加载、分词器训练/加载、评价指标。
课程报告《分词器阶段隐私泄露机制与差分隐私同态防御》配套代码。
"""
import os
import json
import random
import numpy as np
import pandas as pd

SEED = 20260721
random.seed(SEED)
np.random.seed(SEED)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RES_DIR = os.path.join(BASE_DIR, "results")
TOK_DIR = os.path.join(BASE_DIR, "tokenizers")
FIG_DIR = os.path.join(BASE_DIR, "figures")
for d in (RES_DIR, TOK_DIR, FIG_DIR):
    os.makedirs(d, exist_ok=True)


def load_wikitext():
    """加载 WikiText-2 原始文本并清洗：去空行、去标题行（' = ' 开头）。"""
    def read(name):
        return pd.read_parquet(os.path.join(DATA_DIR, name))["text"].tolist()

    train = read("wikitext2-train.parquet")
    valid = read("wikitext2-valid.parquet")
    test = read("wikitext2-test.parquet")

    def clean(lines):
        out = []
        for ln in lines:
            s = ln.strip()
            if len(s) < 40:            # 过短行信息量低
                continue
            if s.startswith("="):      # 维基标题行
                continue
            out.append(s)
        return out

    # train+valid 用于背景/成员语料，test 仅用于非成员（保证分布一致且不相交）
    return clean(train) + clean(valid), clean(test)


def chunk_lines(lines, win=400, min_len=300):
    """把长文本按固定字符窗口切块，使样本长度归一，
    避免文本长度差异成为成员推断的混杂特征。"""
    chunks = []
    for ln in lines:
        for i in range(0, len(ln), win):
            seg = ln[i:i + win]
            if len(seg) >= min_len:
                chunks.append(seg)
    return chunks


def split_corpus(train_lines, test_lines,
                 n_bg=16000, n_in=4000, n_out=2500):
    """切块后划分实验语料：
    D_bg  : 背景语料（目标/影子分词器共享的非敏感部分）
    D_in  : 成员集（被用于训练目标分词器的敏感样本）
    D_out : 非成员集（来自测试集，与训练集同分布但不相交）
    """
    rng = random.Random(SEED)
    train_chunks = chunk_lines(train_lines)
    test_chunks = chunk_lines(test_lines)
    rng.shuffle(train_chunks)
    rng.shuffle(test_chunks)
    assert len(train_chunks) >= n_bg + n_in, "训练语料块数不足"
    assert len(test_chunks) >= n_out, "测试语料块数不足"
    D_bg = train_chunks[:n_bg]
    D_in = train_chunks[n_bg:n_bg + n_in]
    D_out = test_chunks[:n_out]
    return D_bg, D_in, D_out


# ---------------- 分词器训练与编码 ----------------

def train_hf_bpe(lines, vocab_size, save_path):
    """用 HuggingFace tokenizers 训练 BPE 分词器并缓存到磁盘。"""
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers
    if os.path.exists(save_path):
        return Tokenizer.from_file(save_path)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<|endoftext|>"],
        show_progress=False,
    )
    tok.train_from_iterator(lines, trainer)
    tok.save(save_path)
    return tok


def enc_len(tok, texts):
    """批量编码，返回每条文本的 token 数（numpy int 数组）。"""
    encs = tok.encode_batch(texts, add_special_tokens=False)
    return np.array([len(e.ids) for e in encs], dtype=np.int64)


def fertility(tok, texts):
    """fertility = token 数 / 字符数（分词粒度越细值越大）。"""
    lens = enc_len(tok, texts)
    chars = np.array([max(len(t), 1) for t in texts], dtype=np.float64)
    return lens / chars


# ---------------- 攻击评价指标 ----------------

def auc_score(labels, scores):
    """ROC-AUC（labels: 1=成员, 0=非成员；scores 越大越倾向成员）。
    采用 sklearn 的 Mann-Whitney U 标准实现。"""
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(np.asarray(labels), np.asarray(scores)))


def tpr_at_fpr(labels, scores, fpr_budget):
    """给定 FPR 上限时的 TPR（低误报率区域是 MIA 文献的关键指标）。"""
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    neg_scores = np.sort(scores[labels == 0])
    n_neg = len(neg_scores)
    k = int(np.floor(fpr_budget * n_neg))
    k = max(k, 1)
    thr = neg_scores[n_neg - k]          # 恰好允许 k 个假阳性的阈值
    tpr = float(np.mean(scores[labels == 1] >= thr))
    return tpr, float(thr)


def roc_curve_points(labels, scores, n_points=400):
    """ROC 曲线点（sklearn 标准实现，正确处理并列得分），抽稀后用于绘图。"""
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(np.asarray(labels), np.asarray(scores))
    idx = np.linspace(0, len(fpr) - 1, min(n_points, len(fpr))).astype(int)
    return fpr[idx].tolist(), tpr[idx].tolist()


def save_json(obj, name):
    path = os.path.join(RES_DIR, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    return path
