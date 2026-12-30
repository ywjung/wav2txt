"""테스트용 가짜 Ollama: 실제 HTTP로 답한다 (모양은 Ollama 0.40의 /api/tags·/api/show·/api/chat에서 확인한 것)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOCAL = "qwen3.8:27b-mlx"
SUMMARY = ["[한눈에 보기]\n", "납품 날짜를 정한 통화.\n", "\n[주요 내용]\n- 납품은 금요일\n"]


class FakeOllama:
    def __init__(self):
        self.models = [
            {"name": LOCAL, "capabilities": ["completion", "thinking"]},
            {"name": "small:latest", "capabilities": ["completion"]},
            {"name": "embedder:8b", "capabilities": ["embedding"]},
            {"name": "big:cloud", "capabilities": ["completion"], "remote_host": "https://ollama.com:443", "remote_model": "big"},
        ]
        self.context_length = 262144
        self.chats = []  # /api/chat로 받은 요청들
        self.parts = list(SUMMARY)
        self.last = {"done": True, "done_reason": "stop"}  # None이면 끝났다는 말 없이 연결을 끊는다
        self.refusal = None  # (상태 코드, 오류 문구): 요약을 시작하기 전에 거절
        self.gate = None  # Event를 두면 첫 조각을 보낸 뒤 이것이 열릴 때까지 기다린다
        self.busy = None  # Event를 두면 이것이 열릴 때까지 아무 답도 하지 않는다 (다른 프로그램이 모델을 쓰는 중)
        self.hung_up = threading.Event()  # 요약을 받던 쪽이 연결을 끊었다
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def reply(self, status, body):
                data = json.dumps(body, ensure_ascii=False).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def chunk(self, body):
                data = json.dumps(body, ensure_ascii=False).encode() + b"\n"
                self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()

            def do_GET(self):
                self.reply(200, {"version": "0.40.26"} if self.path == "/api/version" else {"models": fake.models})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                found = next((m for m in fake.models if m["name"] == body["model"]), None)
                if found is None:
                    self.reply(404, {"error": f"model '{body['model']}' not found"})
                elif self.path == "/api/show":
                    self.reply(200, {"model_info": {"x.context_length": fake.context_length},
                                     **{k: v for k, v in found.items() if k.startswith("remote")}})
                else:
                    self.chat(body)

            def chat(self, body):
                fake.chats.append(body)
                if fake.busy is not None:
                    fake.busy.wait(10)
                if fake.refusal:
                    self.reply(fake.refusal[0], {"error": fake.refusal[1]})
                    return
                self.send_response(200)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.close_connection = True
                try:
                    for i, part in enumerate(fake.parts):
                        self.chunk({"message": {"role": "assistant", "content": part}, "done": False})
                        while i == 0 and fake.gate is not None and not fake.gate.wait(0.02):
                            self.chunk({"message": {"role": "assistant", "content": ""}, "done": False})
                    if fake.last is not None:
                        self.chunk(fake.last)
                        self.wfile.write(b"0\r\n\r\n")
                except OSError:
                    fake.hung_up.set()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        if self.gate is not None:
            self.gate.set()
        self.server.shutdown()
        self.server.server_close()
