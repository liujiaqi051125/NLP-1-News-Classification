"""分词和编码在训练、评估、网页中共用。"""
import logging
import re
import unicodedata
from pathlib import Path

import jieba

ROOT = Path(__file__).resolve().parent
LABELS = "财经 房产 股票 教育 科技 社会 时政 体育 游戏 娱乐".split()
DATA, CACHE = ROOT / "data", ROOT / "cache"
RESULTS, WEIGHTS = ROOT / "results", ROOT / "weights"
MAX_LEN, DIM = 20, 64
PAD, UNK = 0, 1
jieba.setLogLevel(logging.WARNING)
piece = re.compile(r"[a-z]+|[0-9]+(?:\.[0-9]+)?|[\u4e00-\u9fff]+")


def tokenize(text):
    """先统一全半角，再分词。连续数字统一记为 <NUM>。"""
    text = unicodedata.normalize("NFKC", text).lower()
    tokens = []
    for part in piece.findall(text):
        if part[0].isdigit():
            tokens.append("<NUM>")
        elif part.isascii():
            tokens.append(part)
        else:
            tokens.extend(jieba.cut(part, HMM=False))
    return tokens


def encode(tokens, vocab):
    ids = [vocab.get(word, UNK) for word in tokens[:MAX_LEN]]
    return ids + [PAD] * (MAX_LEN - len(ids))
