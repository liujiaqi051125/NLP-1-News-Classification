"""启动本地演示页面。只监听本机，不上传标题或写入日志。"""
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

import torch

from common import ROOT
from predict import Predictor


class Handler(BaseHTTPRequestHandler):
    def send_body(self, code, body, content_type):
        self.send_response(code)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def reply(self, status, obj):
        self.send_body(status, json.dumps(obj, ensure_ascii=False).encode(), "application/json")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.send_body(200, (ROOT / "static/index.html").read_bytes(), "text/html")
        elif self.path == "/favicon.ico":
            self.send_body(204, b"", "image/x-icon")
        else:
            self.reply(404, {"error": "找不到该页面。"})

    def do_POST(self):
        if self.path != "/api/predict":
            return self.reply(404, {"error": "无效路径。"})
        if self.headers.get_content_type() != "application/json":
            return self.reply(415, {"error": "请发送 JSON。"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 4096:
                raise ValueError("请发送一条简短标题。")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("请求格式不正确。")
            result = self.server.predictor.predict(data.get("text"))
        except (json.JSONDecodeError, UnicodeError):
            return self.reply(400, {"error": "无法读取标题。"})
        except ValueError as e:
            return self.reply(400, {"error": str(e)})
        self.reply(200, result)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument("--open", action="store_true", help="自动在默认浏览器中打开本机页面")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.predictor = Predictor()
        print(f"打开 http://127.0.0.1:{args.port}/ 体验分类，按 Ctrl+C 停止。", flush=True)
        if args.open:
            import webbrowser
            webbrowser.open(f"http://127.0.0.1:{server.server_port}/")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
