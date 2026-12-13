""" Ollama adapter for getting the DeviceCard for the device """

import argparse
import json
import sys
from urllib.request import ProxyHandler, Request, build_opener
from .device import MAX_CONTEXT_BYTES, MAX_RESPONSE_BYTES
from urllib.request import HTTPRedirectHandler

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl): return None

def generate(message: str, model: str, port: int) -> str:
    body = {"model": model,"messages": [{"role": "user", "content": message}],"format": "json","stream": False,"options": {"temperature": 0, "num_predict": 2048}}
    request = Request(f"http://127.0.0.1:{port}/api/chat",data=json.dumps(body).encode(),headers={"Content-Type": "application/json"})
    with build_opener(ProxyHandler({}), NoRedirect()).open(request, timeout=55) as response:
        payload = response.read(MAX_RESPONSE_BYTES + 1)
    if len(payload) > MAX_RESPONSE_BYTES: raise ValueError("Ollama response too long")
    content = json.loads(payload)["message"]["content"]
    if not isinstance(content, str): raise ValueError("Ollama returned invalid response")
    return content


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="An installed local Ollama model")
    parser.add_argument("--port", type=int, default=11434)
    args = parser.parse_args()
    try:
        payload = sys.stdin.buffer.read(MAX_CONTEXT_BYTES + 1)
        if len(payload) > MAX_CONTEXT_BYTES: raise ValueError("Context is too long")
        print(generate(payload.decode(), args.model, args.port))
    except (OSError, KeyError, TypeError, ValueError) as exc: parser.exit(1, f"Ollama Device Card provider: {exc}\n")


if __name__ == "__main__":
    main()
