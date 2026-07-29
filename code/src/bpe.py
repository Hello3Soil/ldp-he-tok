# -*- coding: utf-8 -*-
"""频率驱动的 BPE 训练器（subword-nmt 风格，带增量更新）。

与 HuggingFace 实现的关键区别：本实现直接以“词频表”为唯一输入，
因此可以把词频表替换为 LDP 加噪 + 同态聚合后的版本，从而在不接触
任何原始文本的条件下完成词表构建 —— 这正是防御方案的核心闭环。
"""
import re
import heapq
from collections import defaultdict


def build_word_freq(lines, top_k=None, lowercase=False):
    """统计词频表（按空白与标点切词，保留词级粒度）。"""
    wf = defaultdict(int)
    pat = re.compile(r"\w+|[^\w\s]", re.UNICODE)
    for ln in lines:
        if lowercase:
            ln = ln.lower()
        for w in pat.findall(ln):
            wf[w] += 1
    if top_k is not None and len(wf) > top_k:
        wf = dict(sorted(wf.items(), key=lambda kv: -kv[1])[:top_k])
    return dict(wf)


class WordBPE:
    """在（可能加噪的）词频表上训练 BPE。

    接口：
        fit(word_freq, n_merges)  —— 训练
        encode(text) -> list[str] —— 将文本切成子词序列
        vocab()                   —— 最终符号表
    """

    def __init__(self):
        self.merges = []          # [(a, b), ...] 按学习顺序
        self.merge_rank = {}      # pair -> 学习次序（编码时贪心用）
        self.symbols = set()
        self._cache = {}          # 词 -> 子词序列 缓存

    # ---------- 训练 ----------
    def fit(self, word_freq, n_merges, min_pair_count=2, verbose=False):
        # 初始：每个词表示为字符元组 + 结束符 </w>
        words = {}                # word_str -> (tuple_of_symbols, freq)
        pair_index = defaultdict(set)   # pair -> {word_str}
        pair_count = defaultdict(float)

        for w, f in word_freq.items():
            if f <= 0:                # 加噪聚合后可能出现非正计数，直接跳过
                continue
            syms = tuple(w) + ("</w>",)
            words[w] = [list(syms), float(f)]
            for a, b in zip(syms[:-1], syms[1:]):
                pair_index[(a, b)].add(w)
                pair_count[(a, b)] += f

        # 初始堆（惰性删除：pair_count 变动后向堆中推新值，弹旧值时校验）
        heap = [(-c, p) for p, c in pair_count.items()]
        heapq.heapify(heap)

        n_done = 0
        while n_done < n_merges and heap:
            negc, best = heapq.heappop(heap)
            if pair_count.get(best) != -negc:   # 过期堆条目
                continue
            (a, b), cnt = best, -negc
            if cnt < min_pair_count:
                break
            self.merges.append((a, b))
            new_sym = a + b
            self.symbols.add(new_sym)
            n_done += 1

            affected = list(pair_index.get((a, b), ()))
            changed = set()
            # 先移除受影响的旧 pair 计数
            for w in affected:
                syms, f = words[w]
                for x, y in zip(syms[:-1], syms[1:]):
                    pair_count[(x, y)] -= f
                    changed.add((x, y))
                    pair_index[(x, y)].discard(w)
                    if pair_count[(x, y)] <= 1e-9:
                        pair_count.pop((x, y), None)
                        pair_index.pop((x, y), None)
            # 执行合并并重建受影响词的新 pair
            for w in affected:
                syms, f = words[w]
                merged = []
                i = 0
                while i < len(syms):
                    if i < len(syms) - 1 and syms[i] == a and syms[i + 1] == b:
                        merged.append(new_sym)
                        i += 2
                    else:
                        merged.append(syms[i])
                        i += 1
                words[w][0] = merged
                for x, y in zip(merged[:-1], merged[1:]):
                    pair_count[(x, y)] += f
                    pair_index[(x, y)].add(w)
                    changed.add((x, y))
            # 将变动的 pair 以新值入堆（旧值靠惰性删除跳过）
            for p in changed:
                c = pair_count.get(p)
                if c is not None and c > 1e-9:
                    heapq.heappush(heap, (-c, p))
            if verbose and n_done % 500 == 0:
                print(f"  merges: {n_done}")
        # 汇总最终符号表与合并优先级
        self.symbols = set()
        for w, (syms, f) in words.items():
            self.symbols.update(syms)
        self.merge_rank = {p: i for i, p in enumerate(self.merges)}
        return self

    # ---------- 编码 ----------
    def encode_word(self, word):
        """按合并优先级贪心应用规则（每次合并当前最低 rank 的相邻对）。"""
        syms = list(word) + ["</w>"]
        mr = self.merge_rank
        while len(syms) > 1:
            best_rank = None
            best_i = -1
            for i in range(len(syms) - 1):
                r = mr.get((syms[i], syms[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_i = i
            if best_i < 0:
                break
            a, b = syms[best_i], syms[best_i + 1]
            syms[best_i:best_i + 2] = [a + b]
        return syms

    def encode(self, text):
        pat = re.compile(r"\w+|[^\w\s]", re.UNICODE)
        out = []
        cache = self._cache
        for w in pat.findall(text):
            r = cache.get(w)
            if r is None:
                r = self.encode_word(w)
                cache[w] = r
            out.extend(r)
        return out

    def vocab(self):
        return sorted(self.symbols)
