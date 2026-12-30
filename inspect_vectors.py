"""读取 prepare.py 的结果，检查开场示例和 Word2Vec 近邻。"""
from pathlib import Path
import json
import numpy as np

def inspect(root):
    train = np.load(root / 'cache/train.npz')
    vocab = json.loads((root / 'weights/vocab.json').read_text(encoding='utf-8'))
    words = {idx: word for word, idx in vocab.items()}
    emb = np.load(root / 'cache/word2vec.npy')
    unit = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)
    examples, nearest = [], {}
    for line in [15904, 167156]:
        key = np.flatnonzero(train['line'] == line).item()
        ids = [int(x) for x in train['x'][key] if x != 0]
        examples.append(dict(line=line, label=int(train["y"][key]), ids=ids,
                             tokens=[words[idx] for idx in ids]))
    for word in ['苹果', '高考', '冠军', '房价', '考研']:
        idx = vocab[word]
        sim = unit @ unit[idx]
        sim[:2] = -np.inf
        sim[idx] = -np.inf
        nearest[word] = [(words[i], round(float(sim[i]), 4)) for i in np.argsort(-sim)[:3]]
    return dict(examples=examples,nearest=nearest)

if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    output = json.dumps(inspect(root), ensure_ascii=False, indent=2)
    (root / 'results/nearby.json').write_text(output, encoding='utf-8')
    print(output)
