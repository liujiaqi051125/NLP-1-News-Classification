"""主实验和补充实验共用同一份数据、网络、训练顺序及选模标准。"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import f1_score

from common import CACHE, ROOT
from model import TextCNN

MODES = ("random", "word2vec", "frozen")
SEED, BATCH, EPOCHS, DROPOUT = 42, 64, 4, 0.4


def load_split(name):
    with np.load(CACHE / f"{name}.npz") as data:
        return torch.from_numpy(data["x"]).long(), torch.from_numpy(data["y"]).long()


@torch.inference_mode()
def classify(model, x, batch=256):
    model.eval()
    return torch.cat([model(rows) for rows in x.split(batch)])


def create_model(mode, seed=SEED, dropout=DROPOUT):
    torch.manual_seed(seed)
    init = torch.from_numpy(np.load(CACHE / "word2vec.npy"))
    model = TextCNN(len(init), dropout)
    # 两种初始化的已知词向量都先调整到单位长度，避免单纯比较模长。
    with torch.no_grad():
        weights = model.embedding.weight
        if mode in ("word2vec", "frozen"):
            weights.copy_(init)
        weights[:2].zero_()
        weights[2:].copy_(F.normalize(weights[2:], dim=1))
    model.embedding.weight.requires_grad_(mode not in ("frozen", "random_frozen"))
    return model


def run_path(seed, epochs, dropout, output=None):
    # 原来的训练命令仍写到项目根目录。换参数时单独保存，避免覆盖演示用的模型。
    if output is None and (seed, epochs, dropout) == (SEED, EPOCHS, DROPOUT):
        return ROOT
    parent = Path(output) if output is not None else ROOT / "runs"
    return parent / f"seed{seed}_epochs{epochs}_dropout{dropout}"


def train(mode, seed=SEED, epochs=EPOCHS, dropout=DROPOUT, output=None):
    if not 0 <= seed < 2**64 or epochs < 1 or not 0 <= dropout < 1:
        raise ValueError("种子须为非负的 64 位整数，轮数须为正整数，Dropout 应在 [0, 1) 内。")
    path = run_path(seed, epochs, dropout, output)
    weights, results = path / "weights", path / "results"
    weights.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    print(f"{mode} 训练结果保存在 {path}", flush=True)
    train_x, train_y = load_split("train")
    dev_x, dev_y = load_split("dev")
    model = create_model(mode, seed, dropout)
    optim = torch.optim.Adam([*model.convs.parameters(), *model.fc.parameters()], lr=0.002)
    if model.embedding.weight.requires_grad:
        emb_optim = torch.optim.SparseAdam(model.embedding.parameters(), lr=0.006)
    history = []
    best = -1
    order = torch.Generator().manual_seed(seed)
    for epoch in range(1, epochs + 1):
        start = perf_counter()
        model.train()
        total_loss, correct = 0., 0
        for idx in torch.randperm(len(train_x), generator=order).split(BATCH):
            model.zero_grad(set_to_none=True)
            logits = model(train_x[idx])
            y = train_y[idx]
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optim.step()
            if model.embedding.weight.requires_grad:
                emb_optim.step()
            total_loss += loss.item() * len(idx)
            correct += int((logits.argmax(1) == y).sum())
        logits = classify(model, dev_x)
        pred = logits.argmax(1)
        f1 = float(f1_score(dev_y.numpy(), pred.numpy(), average="macro"))
        row = dict(epoch=epoch, train_loss=total_loss/len(train_y), train_acc=correct/len(train_y),
                   dev_loss=F.cross_entropy(logits, dev_y).item(),
                   dev_acc=int((pred == dev_y).sum())/len(dev_y), dev_macro_f1=f1,
                   seconds=round(perf_counter()-start, 2))
        history.append(row)
        print(mode, row, flush=True)
        if f1 > best:
            torch.save(model.state_dict(), weights / f"{mode}.pt")
            best = f1
        (results / f"{mode}_history.json").write_text(json.dumps(history, indent=2))
    return path, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=(*MODES, "random_frozen", "all"), default="all")
    parser.add_argument("--seed", type=int, default=SEED, help="分类训练随机种子")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="训练轮数")
    parser.add_argument("--dropout", type=float, default=DROPOUT, help="全连接层前的丢弃率")
    parser.add_argument("--output", type=Path, help="指定根目录，子目录按种子、轮数和丢弃率区分")
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        for name in (MODES if args.mode == "all" else [args.mode]):
            train(name, args.seed, args.epochs, args.dropout, args.output)
    except ValueError as error:
        parser.error(str(error))
