"""预处理模块：中文 jieba 分词、英文 tokenize、语料加载。

知识点：
- 中文分词（jieba）：中文没有空格，需用统计分词切分词语边界。
- 英文 tokenize：小写化 + 用正则分离标点。
- 平行语料加载：保证中英行行对齐，跳过空行。
"""
import re
from pathlib import Path
from typing import List, Tuple

import jieba

# 英文标点正则：把标点和前面的 token 分开（如 "hello." → "hello", "."）
_EN_PUNCT_RE = re.compile(r"([,.!?;:()\"'\-])")


def normalize_zh(text: str) -> str:
    """清洗中文：去首尾空白、合并连续空白。"""
    return text.strip()


def normalize_en(text: str) -> str:
    """清洗英文：去首尾空白、小写化。"""
    return text.strip().lower()


def tokenize_zh(text: str) -> List[str]:
    """中文分词：用 jieba 切分。

    jieba 基于前缀词典 + HMM 识别未登录词，是工业界常用的中文分词工具。
    """
    text = normalize_zh(text)
    if not text:
        return []
    tokens = list(jieba.cut(text, cut_all=False))
    # 过滤纯空白 token
    return [t for t in tokens if t.strip()]


def tokenize_en(text: str) -> List[str]:
    """英文 tokenize：小写化、标点分离、按空白切分。"""
    text = normalize_en(text)
    if not text:
        return []
    # 在标点两侧加空格，然后按空白切分，保留标点为独立 token
    text = _EN_PUNCT_RE.sub(r" \1 ", text)
    return [t for t in text.split() if t]


def load_parallel_corpus(
    zh_path: str, en_path: str,
    max_len: int = 50,
) -> List[Tuple[List[str], List[str]]]:
    """加载平行语料：返回 (中文tokens, 英文tokens) 列表。

    - 行行对齐：第 i 行中文对应第 i 行英文。
    - 跳过空行（任一行为空则该句对被丢弃）。
    - max_len：丢弃任一句子分词后超过 max_len 的句对（控制训练复杂度）。
    """
    zh_lines = Path(zh_path).read_text(encoding="utf-8").splitlines()
    en_lines = Path(en_path).read_text(encoding="utf-8").splitlines()
    if len(zh_lines) != len(en_lines):
        raise ValueError(
            f"语料行数不一致：中文 {len(zh_lines)} 行，英文 {len(en_lines)} 行"
        )
    pairs = []
    for zh_raw, en_raw in zip(zh_lines, en_lines):
        zh_toks = tokenize_zh(zh_raw)
        en_toks = tokenize_en(en_raw)
        if not zh_toks or not en_toks:
            continue
        if len(zh_toks) > max_len or len(en_toks) > max_len:
            continue
        pairs.append((zh_toks, en_toks))
    return pairs
