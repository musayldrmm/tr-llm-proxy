#!/usr/bin/env python3
"""Turkish <-> English translation proxy for local LLM coding agents.

Your agent  ->  this proxy (:8090)  ->  an OpenAI-compatible model server (:8080)

  * user messages are translated Turkish -> English before the model sees them
  * the model's answer is translated English -> Turkish before the agent sees it,
    with code blocks, commands, flags, paths, URLs and numbers kept verbatim.

Two front-ends are served so almost any agent works unchanged:
  * OpenAI    POST /v1/chat/completions   (Goose, OpenCode, Cline, aider, Continue, ...)
  * Anthropic POST /v1/messages           (Claude Code) -- converted to/from OpenAI for the
                                           upstream server, which only needs to speak OpenAI.

Config via environment:
  UPSTREAM   OpenAI-compatible base URL of the real model server (default http://127.0.0.1:8080)
  PROXY_PORT port to listen on                                   (default 8090)
  NLLB_DIR, SRC_LANG, TGT_LANG, NLLB_THREADS -- see mt.py
"""
import json, os, sys, time, uuid, urllib.request, urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mt

UPSTREAM = os.environ.get("UPSTREAM", "http://127.0.0.1:8080").rstrip("/")
PORT = int(os.environ.get("PROXY_PORT", "8090"))
_in_cache = {}


# ---------------------------------------------------------------- translation helpers
def tr_in(text):
    """Turkish -> English for a user string, memoised (agents resend history every turn)."""
    if not isinstance(text, str) or not text.strip():
        return text
    if text not in _in_cache:
        _in_cache[text] = mt.translate_tr_en(text)
        if len(_in_cache) > 4000:
            _in_cache.clear()
    return _in_cache[text]


def tr_in_content(content):
    if isinstance(content, str):
        return tr_in(content)
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                part = {**part, "text": tr_in(part["text"])}
            out.append(part)
        return out
    return content


def post_upstream(path, obj):
    data = json.dumps(obj).encode()
    req = urllib.request.Request(UPSTREAM + path, data=data, method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=None) as r:
        return json.loads(r.read())


# ---------------------------------------------------------------- Anthropic <-> OpenAI
def _system_to_text(system):
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        return "\n".join(b.get("text", "") for b in system if isinstance(b, dict) and b.get("type") == "text")
    return ""


def anthropic_to_openai(a):
    """Convert an Anthropic /v1/messages request to an OpenAI chat-completions request.
    User text is translated Turkish -> English on the way."""
    msgs = []
    sys_text = _system_to_text(a.get("system"))
    if sys_text:
        msgs.append({"role": "system", "content": sys_text})
    for m in a.get("messages", []):
        role, content = m.get("role"), m.get("content")
        if isinstance(content, str):
            msgs.append({"role": role, "content": tr_in(content) if role == "user" else content})
            continue
        texts, tool_calls, tool_results = [], [], []
        for b in content or []:
            t = b.get("type")
            if t == "text":
                txt = b.get("text", "")
                texts.append(tr_in(txt) if role == "user" else txt)
            elif t == "tool_use":
                tool_calls.append({"id": b.get("id"), "type": "function",
                                   "function": {"name": b.get("name"),
                                                "arguments": json.dumps(b.get("input", {}))}})
            elif t == "tool_result":
                c = b.get("content")
                if isinstance(c, list):
                    c = "\n".join(x.get("text", "") for x in c if isinstance(x, dict) and x.get("type") == "text")
                tool_results.append({"role": "tool", "tool_call_id": b.get("tool_use_id"),
                                     "content": c if isinstance(c, str) else json.dumps(c)})
        if role == "assistant":
            msg = {"role": "assistant", "content": "\n".join(texts) or None}
            if tool_calls:
                msg["tool_calls"] = tool_calls
            msgs.append(msg)
        else:
            if texts:
                msgs.append({"role": "user", "content": "\n".join(texts)})
            msgs.extend(tool_results)      # tool results are their own OpenAI messages

    o = {"model": a.get("model", "local"), "messages": msgs, "stream": False,
         "max_tokens": a.get("max_tokens", 1024)}
    for k in ("temperature", "top_p", "stop_sequences"):
        if k in a:
            o["stop" if k == "stop_sequences" else k] = a[k]
    if a.get("tools"):
        o["tools"] = [{"type": "function",
                       "function": {"name": t.get("name"), "description": t.get("description", ""),
                                    "parameters": t.get("input_schema", {})}} for t in a["tools"]]
    tc = a.get("tool_choice")
    if isinstance(tc, dict):
        o["tool_choice"] = ({"type": "function", "function": {"name": tc.get("name")}} if tc.get("type") == "tool"
                            else {"auto": "auto", "any": "required"}.get(tc.get("type"), "auto"))
    return o


_STOP_MAP = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use", "function_call": "tool_use"}


def openai_to_anthropic(o, model):
    """Convert an OpenAI response to an Anthropic message. Assistant text is translated
    English -> Turkish (code protected); tool-call arguments are left exactly as produced."""
    choice = (o.get("choices") or [{}])[0]
    msg = choice.get("message", {}) or {}
    blocks = []
    if msg.get("content"):
        blocks.append({"type": "text", "text": mt.fix_known_urls(mt.translate_en_tr(msg["content"]))})
    for tcall in msg.get("tool_calls") or []:
        fn = tcall.get("function", {})
        try:
            args = json.loads(mt.fix_known_urls(fn.get("arguments") or "{}"))
        except Exception:
            args = {}
        blocks.append({"type": "tool_use", "id": tcall.get("id") or ("toolu_" + uuid.uuid4().hex[:24]),
                       "name": fn.get("name"), "input": args})
    if not blocks:
        blocks.append({"type": "text", "text": ""})
    usage = o.get("usage") or {}
    return {
        "id": o.get("id") or ("msg_" + uuid.uuid4().hex[:24]),
        "type": "message", "role": "assistant", "model": model, "content": blocks,
        "stop_reason": _STOP_MAP.get(choice.get("finish_reason"), "end_turn"), "stop_sequence": None,
        "usage": {"input_tokens": usage.get("prompt_tokens", 0), "output_tokens": usage.get("completion_tokens", 0)},
    }


def anthropic_sse(resp):
    """Serialise an Anthropic message object as the streaming event sequence Claude Code expects."""
    mid, model = resp["id"], resp["model"]
    out = []

    def ev(name, data):
        out.append(f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n")

    ev("message_start", {"type": "message_start",
                         "message": {**{k: resp[k] for k in ("id", "type", "role", "model", "stop_reason", "stop_sequence")},
                                     "content": [], "usage": {"input_tokens": resp["usage"]["input_tokens"], "output_tokens": 0}}})
    for i, block in enumerate(resp["content"]):
        if block["type"] == "text":
            ev("content_block_start", {"type": "content_block_start", "index": i,
                                       "content_block": {"type": "text", "text": ""}})
            ev("content_block_delta", {"type": "content_block_delta", "index": i,
                                       "delta": {"type": "text_delta", "text": block["text"]}})
        else:  # tool_use
            ev("content_block_start", {"type": "content_block_start", "index": i,
                                       "content_block": {"type": "tool_use", "id": block["id"], "name": block["name"], "input": {}}})
            ev("content_block_delta", {"type": "content_block_delta", "index": i,
                                       "delta": {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}})
        ev("content_block_stop", {"type": "content_block_stop", "index": i})
    ev("message_delta", {"type": "message_delta",
                         "delta": {"stop_reason": resp["stop_reason"], "stop_sequence": None},
                         "usage": {"output_tokens": resp["usage"]["output_tokens"]}})
    ev("message_stop", {"type": "message_stop"})
    return "".join(out).encode()


# ---------------------------------------------------------------- HTTP server
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _sse(self, body):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        try:
            with urllib.request.urlopen(UPSTREAM + self.path, timeout=30) as r:
                body = r.read()
            self.send_response(r.status)
            self.send_header("Content-Type", r.headers.get("Content-Type", "application/json"))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except Exception as e:
            self._json(502, {"error": str(e)})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(n)
        try:
            data = json.loads(raw) if raw else {}
        except Exception:
            self._json(400, {"error": "invalid JSON"})
            return
        try:
            if self.path.startswith("/v1/messages/count_tokens"):
                words = sum(len(str(m.get("content", "")).split()) for m in data.get("messages", []))
                self._json(200, {"input_tokens": int(words * 1.3) + 8})
            elif self.path.startswith("/v1/messages"):
                self.handle_anthropic(data)
            elif self.path.startswith("/v1/chat/completions"):
                self.handle_openai(data)
            else:
                self._json(404, {"error": f"unhandled path {self.path}"})
        except urllib.error.HTTPError as e:
            self._json(e.code, {"error": e.read().decode(errors="replace")})
        except Exception as e:
            self._json(502, {"error": f"{type(e).__name__}: {e}"})

    # ---- OpenAI front-end ----
    def handle_openai(self, data):
        for m in data.get("messages", []):
            if m.get("role") == "user" and m.get("content"):
                mt.note_known_urls(m["content"])
                m["content"] = tr_in_content(m["content"])
        want_stream = bool(data.get("stream"))
        data["stream"] = False
        data.pop("stream_options", None)
        resp = post_upstream("/v1/chat/completions", data)
        try:
            msg = resp["choices"][0]["message"]
            if msg.get("content"):
                msg["content"] = mt.fix_known_urls(mt.translate_en_tr(msg["content"]))
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                if fn.get("arguments"):
                    fn["arguments"] = mt.fix_known_urls(fn["arguments"])
        except (KeyError, IndexError):
            pass
        if not want_stream:
            self._json(200, resp)
            return
        ch = resp["choices"][0]
        base = {"id": resp.get("id", "chatcmpl"), "object": "chat.completion.chunk",
                "created": resp.get("created", int(time.time())), "model": resp.get("model", "")}
        m = ch["message"]
        chunks = [{**base, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}]
        if m.get("content"):
            chunks.append({**base, "choices": [{"index": 0, "delta": {"content": m["content"]}, "finish_reason": None}]})
        for i, tc in enumerate(m.get("tool_calls") or []):
            chunks.append({**base, "choices": [{"index": 0, "delta": {"tool_calls": [{**tc, "index": i}]}, "finish_reason": None}]})
        chunks.append({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": ch.get("finish_reason", "stop")}]})
        body = "".join(f"data: {json.dumps(c, ensure_ascii=False)}\n\n" for c in chunks)
        if resp.get("usage"):
            body += f"data: {json.dumps({**base, 'choices': [], 'usage': resp['usage']}, ensure_ascii=False)}\n\n"
        body += "data: [DONE]\n\n"
        self._sse(body.encode())

    # ---- Anthropic front-end (Claude Code) ----
    def handle_anthropic(self, data):
        want_stream = bool(data.get("stream"))
        for m in data.get("messages", []):
            if m.get("role") == "user":
                mt.note_known_urls(m.get("content"))
        oai_req = anthropic_to_openai(data)
        oai_resp = post_upstream("/v1/chat/completions", oai_req)
        a_resp = openai_to_anthropic(oai_resp, data.get("model", "local"))
        if want_stream:
            self._sse(anthropic_sse(a_resp))
        else:
            self._json(200, a_resp)


def main():
    print("loading NLLB translation model ...", flush=True)
    mt._load()
    mt.translate_en_tr("warmup")
    mt.translate_tr_en("ısınma")
    print(f"translation proxy ready on 127.0.0.1:{PORT}", flush=True)
    print(f"  OpenAI    -> http://127.0.0.1:{PORT}/v1/chat/completions", flush=True)
    print(f"  Anthropic -> http://127.0.0.1:{PORT}  (ANTHROPIC_BASE_URL, for Claude Code)", flush=True)
    print(f"  upstream  -> {UPSTREAM}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
