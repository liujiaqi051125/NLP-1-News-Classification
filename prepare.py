"""处理 THUCNews 十类标题，保存整数序列和仅从训练集学到的词向量。"""
import argparse
import hashlib
import json
from collections import Counter
from urllib.request import urlopen

import numpy as np
from common import DATA, RESULTS, CACHE, WEIGHTS, LABELS, MAX_LEN, DIM, tokenize, encode

BASE = "https://raw.githubusercontent.com/649453932/Chinese-Text-Classification-Pytorch/master/THUCNews/data/"
SHA256 = {
    "train": "ba6fcbbb8fb809a9eb2be443b6b4db533c147861d94ebe0931b8c6092d8abe94",
    "dev": "6ed73aa2c57ee1560c8f76570d48735c4b1c29ae4983fe3523d56e115813e175",
    "test": "ebecc8c896635ad69730083ca7b81d37c42c9a5779bc05c9d2479d894e34f026",
    "class": "005e8813ad639c219e5902dc84889202b4a717b4238497d26c3fbd5e43927a86",
}


def get_file(name):
    path = DATA / (name + ".txt")
    if path.exists():
        content = path.read_bytes()
    else:
        with urlopen(BASE + path.name, timeout=90) as r:
            content = r.read()
    if hashlib.sha256(content).hexdigest() != SHA256[name]:
        raise ValueError(f"{path.name} 的校验值与原实验不一致，请核对数据版本。")
    if not path.exists():
        path.write_bytes(content)
    return content.decode("utf-8").splitlines()


def clean(lines, previous):
    # 先分文件处理，再去重。后面的数据不参与决定保留哪些训练样本。
    groups = {}
    stats = dict(raw=len(lines), empty=0, overlap=0, ambiguous=0, duplicate=0)
    for number, line in enumerate(lines, 1):
        text, label = line.rsplit("\t", 1)
        words = tokenize(text)
        key = tuple(words[:MAX_LEN])
        if not key:
            stats["empty"] += 1
        elif key in previous:
            stats["overlap"] += 1
        else:
            groups.setdefault(key, []).append((number, text, int(label), len(words)))
    previous.update(groups)
    rows = []
    for key, items in groups.items():
        if len({item[2] for item in items}) > 1:
            stats["ambiguous"] += len(items)
            continue
        stats["duplicate"] += len(items) - 1
        no, text, label, length = items[0]
        rows.append((key, label, no, length))
    stats["kept"] = len(rows)
    assert stats["raw"] == sum(stats[k] for k in ("empty","overlap","ambiguous","duplicate","kept"))
    stats["truncated"] = sum(r[3] > MAX_LEN for r in rows)
    stats["length_p50_p95_p99"] = np.percentile([r[3] for r in rows], [50, 95, 99]).tolist()
    return rows, stats


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def get_vectors(corpus, vocab, retrain):
    original = WEIGHTS / "word2vec_init.npy"
    if original.exists() and not retrain:
        expected = "d07dbb7d67e65203a8f6b9a7312bdb6c9d7d3118ba6cc9dc885bba1ebc13da30"
        if hashlib.sha256(original.read_bytes()).hexdigest() != expected:
            raise ValueError("初始向量文件与实验版本不符，可加 --retrain-vectors 重新训练。")
        print("复用由本项目训练标题学到的 Word2Vec 初始矩阵。")
        return np.load(original)
    from gensim.models import Word2Vec

    # 只给训练标题拟合 CBOW。单线程减少多线程更新顺序带来的差异。
    w2v = Word2Vec(sentences=corpus, vector_size=DIM, min_count=2, window=4,
                   sg=0, negative=5, workers=1, seed=42, epochs=12)
    matrix = np.zeros((len(vocab), DIM), np.float32)
    for word, i in vocab.items():
        if i >= 2:
            matrix[i] = w2v.wv[word]
    matrix[1] = matrix[2:].mean(axis=0)
    return matrix


def main(retrain=False):
    for folder in (DATA, CACHE, WEIGHTS, RESULTS):
        folder.mkdir(exist_ok=True)
    if get_file("class") != "finance realty stocks education science society politics sports game entertainment".split():
        raise ValueError("原始标签顺序不一致，请核对 class.txt。")
    stats = {}
    previous, encoded_seen = set(), set()
    for split in ("train", "dev", "test"):
        rows, info = clean(get_file(split), previous)
        if split == "train":
            corpus = [list(r[0]) for r in rows]
            count = Counter(w for sentence in corpus for w in sentence)
            vocab = {"<PAD>": 0, "<UNK>": 1}
            for word, freq in count.most_common(40000):
                if freq >= 2:
                    vocab[word] = len(vocab)
            # 防止词表行序不同而把一个词的初始向量交给另一个词。
            saved = WEIGHTS / "vocab.json"
            if saved.exists() and json.loads(saved.read_text(encoding="utf-8")) != vocab:
                raise ValueError("新旧词表不一致，请在独立目录重新训练，避免覆盖原有模型。")
            save_json(saved, vocab)
            stats["vocab_size"] = len(vocab)
        # 不同生词被映射成同一编号后，验证和测试也不使用前一份中已有的输入。
        X, Y, indices = [], [], []
        for tokens, label, no, length in rows:
            ids = encode(tokens, vocab)
            if tuple(ids) in encoded_seen or max(ids) < 2:
                continue
            X.append(ids)
            Y.append(label)
            indices.append(no)
        encoded_seen.update(map(tuple, X))
        x = np.asarray(X, dtype=np.int32)
        info["encoded_removed"] = len(rows) - len(Y)
        info["used"] = len(Y)
        info["by_label"] = dict(zip(LABELS, np.bincount(Y).tolist()))
        info["oov_rate"] = float((x == 1).sum() / (x != 0).sum())
        stats[split] = info
        print(split, info, flush=True)
        np.savez(CACHE / f"{split}.npz", x=x, y=np.array(Y), line=np.array(indices))
    save_json(RESULTS / "data.json", stats)
    matrix = get_vectors(corpus, vocab, retrain)
    if matrix.shape != (len(vocab), DIM) or not np.isfinite(matrix).all():
        raise ValueError("词向量维度错误或包含非有限数。")
    np.save(CACHE / "word2vec.npy", matrix)
    print("词向量矩阵", matrix.shape, "标准差", matrix[2:].std())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrain-vectors", action="store_true", help="从训练标题重新训练 Word2Vec")
    main(parser.parse_args().retrain_vectors)
