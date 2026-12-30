"""按报告的设置重做三种子、冻结和 Dropout 对照，全部写入 runs/repeat。"""
import csv
import json

import torch
from sklearn.metrics import f1_score

from common import ROOT, WEIGHTS
from model import load_model
from train import train, classify, load_split


def main():
    torch.set_num_threads(1)
    output = ROOT / "runs" / "repeat"
    output.mkdir(parents=True, exist_ok=True)
    size = len(json.loads((WEIGHTS / "vocab.json").read_text(encoding="utf-8")))
    x, y = load_split("test")
    with (output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["实验组", "分类种子", "轮数", "Dropout", "最佳轮次", "验证宏F1",
                         "测试正确数", "测试总数", "测试准确率", "测试宏F1"])

        def run(mode, seed=42, epochs=4, dropout=0.4, test=False):
            path, history = train(mode, seed, epochs, dropout, output)
            best = max(history, key=lambda row: row["dev_macro_f1"])
            scores = [""] * 4
            if test:
                model = load_model(mode, size, path / "weights")
                pred = classify(model, x).argmax(1)
                count = int((pred == y).sum())
                macro = f1_score(y.numpy(), pred.numpy(), average="macro")
                scores = [count, len(y), f"{count / len(y):.6%}", f"{macro:.6f}"]
            writer.writerow([mode, seed, epochs, dropout, best["epoch"],
                             f'{best["dev_macro_f1"]:.6%}', *scores])
            f.flush()

        for seed in (42, 43, 44):
            for mode in ("random", "word2vec"):
                run(mode, seed=seed, test=True)

        # 后两项只比较验证集。丢弃率 0.4 用上面种子 42 的微调记录。
        for mode in ("frozen", "random_frozen"):
            run(mode, epochs=8)
        for dropout in (0.2, 0.6):
            run("word2vec", dropout=dropout)
    print("汇总表", output / "summary.csv")


if __name__ == "__main__":
    main()
