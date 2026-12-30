"""python predict.py "中国队加时赛逆转对手晋级决赛" """
import argparse
import json

import torch

from common import LABELS, MAX_LEN, UNK, WEIGHTS, tokenize, encode
from model import load_model


class Predictor:
    def __init__(self):
        self.vocab = json.loads((WEIGHTS / "vocab.json").read_text(encoding="utf-8"))
        self.models = {name: load_model(name, len(self.vocab)) for name in ("random", "word2vec")}

    @torch.inference_mode()
    def predict(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("请先输入一条新闻标题。")
        if len(text.strip()) > 80:
            raise ValueError("请将标题控制在 80 个字符以内。")
        words = tokenize(text)
        tokens = words[:MAX_LEN]
        known = [word in self.vocab for word in tokens]
        # 数字都会转成同一个标记，只识别出数字时很难判断栏目。
        if not any(ok and word != "<NUM>" for word, ok in zip(tokens, known)):
            raise ValueError("标题信息不足，请补充新闻中的人物、事件或地点。")
        ids = encode(tokens, self.vocab)
        # 第一行是原句。后面的每行只把一个位置换成未知词，其他位置不变。
        x = torch.tensor([ids] * (len(tokens) + 1))
        for position in range(len(tokens)):
            x[position + 1, position] = UNK
        result = {}
        for name, model in self.models.items():
            prob = model(x).softmax(dim=1)
            best = int(prob[0].argmax())
            top = [{"label": LABELS[j], "score": float(prob[0, j])}
                   for j in prob[0].topk(3).indices.tolist()]
            # 遮词后 label 是新的第一名，score 始终追踪原来第一名的分数。
            masked = [{"label": LABELS[int(row.argmax())], "score": float(row[best])}
                      for row in prob[1:]]
            result[name] = {"top": top, "masked": masked}
        return {"tokens": tokens, "known": known, "truncated": len(words) > MAX_LEN,
                "models": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("title", help="一条中文新闻标题")
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        data = Predictor().predict(args.title)
    except ValueError as error:
        parser.error(str(error))
    print("分词", " / ".join(data["tokens"]))
    if data["truncated"]:
        print(f"只使用了前 {MAX_LEN} 个词。")
    for name, record in data["models"].items():
        print(name, "  ".join(f"{r['label']} {r['score']:.2%}" for r in record["top"]))
