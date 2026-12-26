"""OpenAI-compatible chat-completions server for the top-24 Qwen4 core.

Serves the single retained best candidate `models/ecore4b_qwen4core_top24`
using the native Qwen4 chat template (including its <tools> block and tool-call
special tokens) and native assistant-response parser.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer, Qwen4MoeForCausalLM

MODEL_DIR = Path(r"C:\looped\models\ecore4b_qwen4core_top24")
MODEL_NAME = "qwen4core-top24"
SERVER_LOG = Path(r"C:\looped\servers\qwen4_top24_server.log")
LAST_REQUEST = Path(r"C:\looped\servers\qwen4_top24_last_request.json")

TOKENIZER = None
MODEL = None
LOCK = threading.Lock()
FORCE_WEB_SEARCH = False
DROP_TOOLS_AFTER_RESULT = False
COMPACT_AFTER_TOOL_RESULT = False
CANONICALIZE_TOOL_NAMES = False


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    SERVER_LOG.parent.mkdir(parents=True, exist_ok=True)
    with SERVER_LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def content_to_text(c):
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        out = []
        for part in c:
            if isinstance(part, dict):
                if part.get("type") == "text" or "text" in part:
                    out.append(str(part.get("text", "")))
            else:
                out.append(str(part))
        return "\n".join(out)
    return str(c)


def convert_messages(messages):
    out = []
    for m in messages:
        role = m.get("role", "user")
        d = {"role": role, "content": content_to_text(m.get("content"))}
        if role == "assistant":
            tcs = m.get("tool_calls") or []
            if tcs:
                fixed = []
                for tc in tcs:
                    fn = tc.get("function") or {}
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except Exception:
                            args = {"_raw": args}
                    if not isinstance(args, dict):
                        args = {}
                    fixed.append(
                        {
                            "type": "function",
                            "function": {"name": fn.get("name", ""), "arguments": args},
                        }
                    )
                d["tool_calls"] = fixed
            rc = m.get("reasoning_content")
            if rc:
                d["reasoning_content"] = rc
        if role == "tool":
            # Qwen4 template renders tool content; association id is implicit.
            pass
        out.append(d)
    return out


def parse_response_ids(new_ids):
    """Use the official Qwen4 response parser when possible; otherwise regex."""
    try:
        import encoding_qwen4 as eq

        return eq.parse_assistant_response_ids(new_ids, TOKENIZER)
    except Exception as exc:
        log(f"official parser failed: {exc!r}")
    text = TOKENIZER.decode(new_ids, skip_special_tokens=False)
    calls = []
    for m in re.finditer(
        r"<tool_call>\s*<function=(.*?)>\s*(.*?)</function>\s*</tool_call>", text, re.S
    ):
        name = m.group(1).strip()
        args = {}
        for pm in re.finditer(
            r"<parameter=(.*?)>\s*(.*?)\s*</parameter>", m.group(2), re.S
        ):
            args[pm.group(1).strip()] = pm.group(2).strip()
        calls.append({"name": name, "arguments": args})
    content = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S)
    content = content.replace("<think>", "").replace("</think>", "")
    return {"reasoning_content": None, "content": content.strip() or None, "tool_calls": calls}


def to_openai_calls(calls):
    out = []
    for c in calls:
        args = c.get("arguments")
        if isinstance(args, str):
            try:
                args_obj = json.loads(args)
            except Exception:
                args_obj = args
        else:
            args_obj = args
        out.append(
            {
                "id": "call_" + uuid.uuid4().hex[:12],
                "type": "function",
                "function": {
                    "name": str(c.get("name", "")),
                    "arguments": args_obj if isinstance(args_obj, str) else json.dumps(args_obj or {}, ensure_ascii=False),
                },
            }
        )
    return out


def chunk(cid, created, delta, finish_reason=None):
    return {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": MODEL_NAME,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


def generate(body):
    messages = body.get("messages") or []
    has_tool_result = any(m.get("role") == "tool" for m in messages)
    qwen_messages = convert_messages(messages)
    tools = body.get("tools") or None
    template_tools = None if (DROP_TOOLS_AFTER_RESULT and has_tool_result) else tools
    if COMPACT_AFTER_TOOL_RESULT and has_tool_result:
        orig_user = next((m for m in messages if m.get("role") == "user"), None)
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        result_text = "\n\n".join(content_to_text(m.get("content")) for m in tool_msgs)
        qwen_messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {
                "role": "user",
                "content": (
                    f"Question: {content_to_text(orig_user.get('content')) if orig_user else ''}\n\n"
                    f"Web search result:\n{result_text[:6000]}\n\nAnswer the question."
                ),
            },
        ]
        template_tools = None
    ids = TOKENIZER.apply_chat_template(
        qwen_messages,
        tools=template_tools,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        reasoning_effort="off",
    )
    if isinstance(ids, dict):
        ids = ids["input_ids"]
    ids = torch.tensor([ids], dtype=torch.long, device="cuda")
    max_new = body.get("max_completion_tokens") or body.get("max_tokens") or 320
    try:
        max_new = int(max_new)
    except Exception:
        max_new = 320
    max_new = max(16, min(max_new, 512))
    do_sample = float(body.get("temperature", 0) or 0) > 0 and body.get("do_sample", True)
    gen_kw = {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "max_new_tokens": max_new,
        "use_cache": True,
        "pad_token_id": TOKENIZER.eos_token_id,
        "eos_token_id": TOKENIZER.eos_token_id,
    }
    if do_sample:
        gen_kw.update(
            do_sample=True,
            temperature=float(body.get("temperature", 0.7)),
            top_p=float(body.get("top_p", 0.9)),
        )
    else:
        gen_kw["do_sample"] = False
    t0 = time.time()
    with torch.no_grad():
        out = MODEL.generate(**gen_kw)
    dt = time.time() - t0
    new = out[0, ids.shape[1] :]
    parsed = parse_response_ids(new.tolist())
    calls = to_openai_calls(parsed.get("tool_calls") or [])
    content = parsed.get("content")
    if CANONICALIZE_TOOL_NAMES and calls and tools:
        allowed_names = [
            (t.get("function") or {}).get("name")
            for t in tools
            if isinstance(t, dict)
        ]
        allowed_names = [n for n in allowed_names if n]
        for call in calls:
            nm = call["function"]["name"]
            if nm not in allowed_names:
                target = None
                if "function" in call and "search" in nm.lower() and "web_search" in allowed_names:
                    target = "web_search"
                else:
                    near = difflib.get_close_matches(nm, allowed_names, n=1, cutoff=0.45)
                    target = near[0] if near else None
                if target:
                    log(f"CANONICALIZED_TOOL {nm} -> {target}")
                    call["function"]["name"] = target
    if not calls and not content:
        content = TOKENIZER.decode(new, skip_special_tokens=True).strip() or None
    if parsed.get("reasoning_content"):
        # Keep it out of visible content; optionally expose as extended field.
        reasoning_content = parsed["reasoning_content"]
    else:
        reasoning_content = None
    finish = "tool_calls" if calls else "stop"
    # ---- constrained-prefill fallback (opt-in via --force-web-search) ----
    # The top24 core often says "I will run web_search..." but never emits the
    # native <tool_call> markup.  If enabled, prefill the opening of the native
    # call, let the model generate only the query argument, and close it.
    if (
        not calls
        and FORCE_WEB_SEARCH
        and not has_tool_result
        and tools
        and any(
            (t.get("function") or {}).get("name") == "web_search"
            for t in tools
            if isinstance(t, dict)
        )
    ):
        last_user = next(
            (m for m in reversed(messages) if m.get("role") == "user"), None
        )
        user_text = content_to_text(last_user.get("content")) if last_user else ""
        if any(k in user_text.lower() for k in ("search", "web", "look up", "latest", "news")):
            prefix = "<tool_call>\n<function=web_search>\n<parameter=query>\n"
            pids = TOKENIZER.encode(prefix, add_special_tokens=False)
            fids = torch.cat([ids, torch.tensor([pids], device="cuda")], dim=1)
            with torch.no_grad():
                fout = MODEL.generate(
                    input_ids=fids,
                    attention_mask=torch.ones_like(fids),
                    max_new_tokens=64,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=TOKENIZER.eos_token_id,
                    eos_token_id=TOKENIZER.eos_token_id,
                )
            rawq = TOKENIZER.decode(fout[0, fids.shape[1] :], skip_special_tokens=True)
            q = rawq.strip().split("\n")[0].strip().strip('`"\'')
            if not q:
                q = user_text[:200]
            calls = [
                {
                    "id": "call_" + uuid.uuid4().hex[:12],
                    "type": "function",
                    "function": {
                        "name": "web_search",
                        "arguments": json.dumps({"query": q}, ensure_ascii=False),
                    },
                }
            ]
            content = None
            reasoning_content = None
            finish = "tool_calls"
            log("FORCED_WEB_SEARCH " + json.dumps({"query": q, "raw": rawq[:200]}, ensure_ascii=False))
    usage = {
        "prompt_tokens": int(ids.shape[1]),
        "completion_tokens": int(new.shape[0]),
        "total_tokens": int(ids.shape[1] + new.shape[0]),
    }
    meta = {
        "messages": len(messages),
        "tools": len(tools) if tools else 0,
        "tools_in_template": len(template_tools) if template_tools else 0,
        "tool_names": [
            (t.get("function") or {}).get("name")
            for t in (tools or [])
            if isinstance(t, dict)
        ],
        "prompt_tokens": int(ids.shape[1]),
        "new_tokens": int(new.shape[0]),
        "seconds": round(dt, 1),
        "finish": finish,
        "content_preview": (content or "")[:500],
        "reasoning_preview": (reasoning_content or "")[:400],
        "tool_calls": calls,
    }
    log("CHAT " + json.dumps(meta, ensure_ascii=False))
    return {
        "content": content,
        "reasoning_content": reasoning_content,
        "calls": calls,
        "usage": usage,
        "finish": finish,
        "elapsed": dt,
        "prompt_tokens": int(ids.shape[1]),
    }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send_json(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _sse(self, obj):
        self.wfile.write(
            ("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode("utf-8")
        )
        self.wfile.flush()

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/v1/models", "/models"):
            return self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": MODEL_NAME,
                            "object": "model",
                            "created": int(time.time()),
                            "owned_by": "local-qwen4-top24",
                        }
                    ],
                },
            )
        if path in ("/health", "/"):
            return self._send_json(200, {"status": "ok", "model": MODEL_NAME})
        if path.startswith("/api/show"):
            return self._send_json(200, {"name": MODEL_NAME, "model": MODEL_NAME})
        return self._send_json(404, {"error": "not found"})

    def do_POST(self):
        path = self.path.split("?")[0]
        n = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(n) if n else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            return self._send_json(400, {"error": "bad json"})
        if path not in ("/v1/chat/completions", "/chat/completions"):
            return self._send_json(404, {"error": "not found"})
        try:
            with LOCK:
                result = generate(body)
        except Exception as exc:
            log("ERROR " + repr(exc) + "\n" + traceback.format_exc())
            return self._send_json(500, {"error": str(exc)})
        try:
            LAST_REQUEST.write_text(
                json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception:
            pass
        cid = "chatcmpl-" + uuid.uuid4().hex[:16]
        created = int(time.time())
        stream = bool(body.get("stream", False))
        content = result["content"]
        calls = result["calls"]
        usage = result["usage"]
        finish = result["finish"]
        if not stream:
            msg = {"role": "assistant", "content": content}
            if calls:
                msg["tool_calls"] = calls
            if result.get("reasoning_content"):
                msg["reasoning_content"] = result["reasoning_content"]
            return self._send_json(
                200,
                {
                    "id": cid,
                    "object": "chat.completion",
                    "created": created,
                    "model": MODEL_NAME,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                    "usage": usage,
                },
            )
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        first = {"role": "assistant"}
        if content is not None:
            first["content"] = content
        if result.get("reasoning_content"):
            first["reasoning_content"] = result["reasoning_content"]
        self._sse(chunk(cid, created, first))
        if calls:
            for i, call in enumerate(calls):
                self._sse(
                    chunk(
                        cid,
                        created,
                        {
                            "tool_calls": [
                                {
                                    "index": i,
                                    "id": call["id"],
                                    "type": "function",
                                    "function": call["function"],
                                }
                            ]
                        },
                    )
                )
        self._sse(chunk(cid, created, {}, finish))
        self._sse(
            {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": MODEL_NAME,
                "choices": [],
                "usage": usage,
            }
        )
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def main():
    global TOKENIZER, MODEL, FORCE_WEB_SEARCH, DROP_TOOLS_AFTER_RESULT, COMPACT_AFTER_TOOL_RESULT, CANONICALIZE_TOOL_NAMES
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8091)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--adapters", default=None)
    p.add_argument("--force-web-search", action="store_true")
    p.add_argument("--drop-tools-after-result", action="store_true")
    p.add_argument("--compact-after-tool-result", action="store_true")
    p.add_argument("--canonicalize-tool-names", action="store_true")
    args = p.parse_args()
    FORCE_WEB_SEARCH = bool(args.force_web_search)
    DROP_TOOLS_AFTER_RESULT = bool(args.drop_tools_after_result)
    COMPACT_AFTER_TOOL_RESULT = bool(args.compact_after_tool_result)
    CANONICALIZE_TOOL_NAMES = bool(args.canonicalize_tool_names)
    SERVER_LOG.parent.mkdir(parents=True, exist_ok=True)
    log(f"loading {MODEL_DIR}")
    sys.path.insert(0, str(MODEL_DIR))
    TOKENIZER = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(str(MODEL_DIR))
    cfg._experts_implementation = "eager"
    cfg._attn_implementation = "eager"
    t0 = time.time()
    MODEL = Qwen4MoeForCausalLM.from_pretrained(
        str(MODEL_DIR), config=cfg, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to("cuda").eval()
    try:
        MODEL.reset_kernels()
    except Exception:
        pass
    if args.adapters:
        sys.path.insert(0, str(Path("research/qwen4_core").resolve()))
        from train_lora_top24 import add_lora
        add_lora(MODEL, 8, 16.0)
        st = torch.load(args.adapters, map_location="cpu", weights_only=False)["state"]
        rr = MODEL.load_state_dict(st, strict=False)
        log(f"adapter loaded unexpected={len(rr.unexpected_keys)} path={args.adapters}")
    log(f"loaded in {time.time() - t0:.1f}s; eos={TOKENIZER.eos_token_id}; port {args.port}")
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    log(f"serving {MODEL_NAME} at http://{args.host}:{args.port}/v1")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
