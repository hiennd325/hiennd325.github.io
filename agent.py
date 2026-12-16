#!/usr/bin/env python3
"""Zero-dependency mini AI agent CLI for Linux using an OpenAI-compatible endpoint."""

import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://35.209.107.61:20128/v1").rstrip("/")
DEFAULT_API_KEY = os.environ.get("OPENAI_API_KEY", "sk-538e74fa6df0957c-flk4ji-183228dc")

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Run a shell command on Linux and return stdout, stderr, and exit code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute"},
                    "cwd": {"type": "string", "description": "Optional working directory"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file from disk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                    "max_chars": {"type": "integer", "description": "Max characters to return (default 12000)"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a UTF-8 text file on disk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path"},
                    "content": {"type": "string", "description": "File content"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files and directories under a path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path (default '.')"},
                },
                "required": [],
            },
        },
    },
]

SYSTEM_PROMPT = (
    "You are a capable coding and system agent running on Linux. "
    "Use tools to inspect files, write/edit code, and run commands carefully. "
    "Be concise and accurate."
)


class AgentError(Exception):
    pass


def _headers(api_key: str) -> dict[str, str]:
    h = {"Content-Type": "application/json", "User-Agent": "mini-agent/1.0"}
    if api_key:
        h["Authorization"] = f"Bearer {api_key}"
    return h


def http_json(method: str, url: str, payload: dict | None = None, api_key: str = "", timeout: int = 120) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=_headers(api_key), method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            if not raw.strip():
                return {}
            # Some OpenAI-compatible endpoints append SSE trailers like "data: [DONE]"
            # after the JSON body; read the first complete JSON object only.
            obj, _ = json.JSONDecoder().raw_decode(raw.lstrip())
            return obj
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise AgentError(f"HTTP {e.code} from {url}: {body[:500]}") from e
    except urllib.error.URLError as e:
        raise AgentError(f"Network error reaching {url}: {e.reason}") from e
    except json.JSONDecodeError as e:
        raise AgentError(f"Invalid JSON response from {url}: {e}") from e


def list_models(base_url: str, api_key: str) -> list[str]:
    data = http_json("GET", f"{base_url}/models", api_key=api_key, timeout=20)
    items = data.get("data") or data.get("models") or []
    ids: list[str] = []
    for item in items:
        if isinstance(item, str):
            ids.append(item)
        elif isinstance(item, dict):
            mid = item.get("id") or item.get("name")
            if mid:
                ids.append(str(mid))
    return ids


def execute_tool(name: str, args_json: str) -> str:
    try:
        args = json.loads(args_json) if args_json else {}
    except json.JSONDecodeError as e:
        return f"Error parsing tool arguments: {e}"

    try:
        if name == "run_shell":
            cmd = args.get("command", "")
            cwd = args.get("cwd") or None
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=cwd,
                text=True,
                capture_output=True,
                timeout=60,
            )
            out = f"exit_code: {proc.returncode}\n"
            if proc.stdout:
                out += f"stdout:\n{proc.stdout}"
            if proc.stderr:
                out += f"stderr:\n{proc.stderr}"
            return out[:16000]

        if name == "read_file":
            p = Path(args["path"])
            max_chars = int(args.get("max_chars", 12000))
            text = p.read_text(encoding="utf-8", errors="replace")
            return text[:max_chars]

        if name == "write_file":
            p = Path(args["path"])
            p.parent.mkdir(parents=True, exist_ok=True)
            content = args["content"]
            p.write_text(content, encoding="utf-8")
            return f"Wrote {len(content)} chars to {p}"

        if name == "list_files":
            p = Path(args.get("path", "."))
            if not p.exists():
                return f"Path does not exist: {p}"
            entries = sorted(str(x.relative_to(p)) + ("/" if x.is_dir() else "") for x in p.rglob("*"))[:200]
            return "\n".join(entries) if entries else "(empty)"

        return f"Unknown tool: {name}"
    except Exception as e:
        return f"Tool error ({name}): {e}"


def chat_turn(base_url: str, api_key: str, model: str, messages: list[dict], max_steps: int = 999) -> str:
    for _ in range(max_steps):
        payload = {
            "model": model,
            "messages": messages,
            "tools": TOOLS,
            "tool_choice": "auto",
        }
        resp = http_json("POST", f"{base_url}/chat/completions", payload=payload, api_key=api_key, timeout=180)
        choices = resp.get("choices") or []
        if not choices:
            raise AgentError(f"No choices returned: {json.dumps(resp)[:400]}")
        msg = choices[0].get("message") or {}
        tool_calls = msg.get("tool_calls") or []

        assistant_entry: dict = {"role": "assistant", "content": msg.get("content")}
        if tool_calls:
            assistant_entry["tool_calls"] = tool_calls
        messages.append(assistant_entry)

        if not tool_calls:
            return msg.get("content") or ""

        for tc in tool_calls:
            tc_id = tc.get("id", "call_0")
            fn = tc.get("function") or {}
            fn_name = fn.get("name", "")
            fn_args = fn.get("arguments", "{}")
            preview = fn_args if len(fn_args) <= 80 else fn_args[:77] + "..."
            print(f"[tool] {fn_name}({preview})", file=sys.stderr, flush=True)
            result = execute_tool(fn_name, fn_args)
            messages.append({
                "role": "tool",
                "tool_call_id": tc_id,
                "content": result,
            })

    raise AgentError(f"Reached maximum tool steps ({max_steps}) without final answer.")


def resolve_model(base_url: str, api_key: str, explicit_model: str | None) -> str:
    if explicit_model:
        return explicit_model
    env_model = os.environ.get("OPENAI_MODEL")
    if env_model:
        return env_model
    models = list_models(base_url, api_key)
    if not models:
        raise AgentError("No models returned by /models; pass --model explicitly.")
    return models[0]


def main() -> int:
    parser = argparse.ArgumentParser(description="Zero-dependency Linux AI Agent CLI")
    parser.add_argument("prompt", nargs="*", help="Optional one-shot prompt")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="OpenAI-compatible base URL")
    parser.add_argument("--api-key", default=DEFAULT_API_KEY, help="API key (optional)")
    parser.add_argument("--model", default=None, help="Model ID (auto-detected from /models if omitted)")
    args = parser.parse_args()

    try:
        model = resolve_model(args.base_url, args.api_key, args.model)
    except AgentError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    print(f"Connected to {args.base_url} | model: {model}", file=sys.stderr)

    if args.prompt:
        user_text = " ".join(args.prompt)
        messages.append({"role": "user", "content": user_text})
        try:
            reply = chat_turn(args.base_url, args.api_key, model, messages)
            print(reply)
            return 0
        except AgentError as e:
            print(f"Error: {e}", file=sys.stderr)
            return 1

    print("Interactive mode. Commands: /models, /use <model>, /reset, /exit", file=sys.stderr)
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line == "/exit":
            break
        if line == "/reset":
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            print("Conversation reset.")
            continue
        if line == "/models":
            try:
                for m in list_models(args.base_url, args.api_key):
                    print(f"  - {m}")
            except AgentError as e:
                print(f"Error: {e}")
            continue
        if line.startswith("/use "):
            model = line[5:].strip()
            print(f"Switched model to {model}")
            continue

        messages.append({"role": "user", "content": line})
        try:
            reply = chat_turn(args.base_url, args.api_key, model, messages)
            print(f"\nagent> {reply}\n")
        except AgentError as e:
            print(f"Error: {e}\n", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
