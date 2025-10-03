#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
agent_backend.py — AI-first backend generator/patcher for any project.

What it does
------------
• Scans an existing repo and detects the platform:
  - Next.js/Node (package.json present; Next.js preferred if detected)
  - Python (pyproject.toml / requirements.txt)
  - Unknown → creates standalone FastAPI backend folder
• Uses o3 to design a BackendSpec (endpoints, validation, auth, persistence hints)
• Uses gpt-5-codex to emit STRICT JSON patch actions to add backend code & wiring
  (files, package.json/requirements updates, scripts). Falls back to gpt-5 → gpt-4o.
• Optionally runs install/build and a smoke check (GET /api/healthz or /healthz)

Environment
-----------
export OPENAI_API_KEY=...
export OPENAI_PLAN_MODEL=o3
export OPENAI_CODE_MODEL=gpt-5-codex

CLI
---
python3 agent_backend.py --root ./myapp --prompt "REST: authless MVP; POST /api/contact; GET /api/products"
python3 agent_backend.py --root ./my-next --apply --build --smoke
python3 agent_backend.py --root . --plan-only
python3 agent_backend.py --root . --start-cmd "npm run start" --port 4017 --smoke

Notes
-----
• Minimal, safe defaults: Zod/FastAPI validation, CORS off by default, tiny in-memory limiter.
• STRICT JSON patches, schema-validated, resilient parser, retries & fallbacks.
• Ready to be plugged into agent_studio as “step_backend”.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import socket
import threading
import queue
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from dotenv import load_dotenv

# -------------------- OpenAI SDK --------------------
try:
    from openai import OpenAI  # type: ignore
except Exception:
    OpenAI = None  # type: ignore

# -------------------- Config --------------------
load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY") or ""
if not API_KEY:
    raise RuntimeError("OPENAI_API_KEY not set.")

if OpenAI is None:
    raise RuntimeError("OpenAI SDK not available. `pip install openai` (>=1.0).")

# Timeouts/retries
REQUEST_TIMEOUT = float(os.getenv("OPENAI_TIMEOUT", "60"))
MAX_LLM_RETRIES = int(os.getenv("OPENAI_MAX_RETRIES", "1"))
SLOW_THRESHOLD = float(os.getenv("OPENAI_SLOW_WARN", "20"))
HARD_TOKEN_BUDGET = int(os.getenv("OPENAI_MAX_OUTPUT_TOKENS", "6000"))

# Model cascades
PLAN_MODELS = [os.getenv("OPENAI_PLAN_MODEL", "o3"), "gpt-5", "gpt-4o", "gpt-4o-mini"]
CODE_MODELS = [os.getenv("OPENAI_CODE_MODEL", "gpt-5-codex"), "gpt-5", "gpt-4o", "gpt-4o-mini"]

# Limits
MAX_INDEX_BYTES = int(os.getenv("BACKEND_MAX_INDEX_BYTES", "120000"))
MAX_SNIPPET_CHARS = int(os.getenv("BACKEND_MAX_SNIPPET_CHARS", "800"))

# Pinned versions (safe & boring)
ZOD_VER = "3.23.8"
CORS_VER = "2.8.5"
EXPRESS_VER = "4.19.2"
TS_NODE_VER = "10.9.2"
TSC_VER = "5.5.4"

FASTAPI_VER = "0.115.0"
UVICORN_VER = "0.30.6"
PYDANTIC_VER = "2.9.2"

# -------------------- JSON schemas --------------------
PATCH_ACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "actions": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["type"],
                "properties": {
                    "type": {"type": "string", "enum": [
                        "overwrite_file", "replace_text", "insert_near",
                        "delete_range", "update_json", "rename_file",
                        "delete_file", "ensure_import"
                    ]},
                    "path": {"type": "string"},
                    "contents": {"type": "string"},
                    "find": {"type": "string"},
                    "replace": {"type": "string"},
                    "occurrence": {"type": "string", "enum": ["first", "last", "all"]},
                    "anchor": {"type": "string"},
                    "position": {"type": "string", "enum": ["before", "after", "replace"]},
                    "insert": {"type": "string"},
                    "start_marker": {"type": "string"},
                    "end_marker": {"type": "string"},
                    "json_ops": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["op", "path"],
                            "properties": {
                                "op": {"type": "string", "enum": ["set", "delete", "merge"]},
                                "path": {"type": "string"},
                                "value": {}
                            }
                        }
                    },
                    "from": {"type": "string"},
                    "to": {"type": "string"},
                    "import": {"type": "string"},
                }
            }
        },
        "notes": {"type": "array", "items": {"type": "string"}}
    },
    "required": ["actions"]
}

BACKEND_SPEC_SCHEMA = {
    "type": "object",
    "required": ["platform", "endpoints"],
    "properties": {
        "platform": {"type": "string", "enum": ["next-route-handlers", "node-express", "python-fastapi"]},
        "summary": {"type": "string"},
        "endpoints": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["method", "path", "handler_purpose"],
                "properties": {
                    "method": {"type": "string"},
                    "path": {"type": "string"},
                    "handler_purpose": {"type": "string"},
                    "request_schema": {"type": "object"},
                    "response_schema": {"type": "object"},
                    "needs_auth": {"type": "boolean"},
                    "rate_limit": {"type": "object"},
                }
            }
        },
        "env_vars": {"type": "array", "items": {"type": "string"}},
        "deps": {"type": "array", "items": {"type": "string"}},
        "dev_deps": {"type": "array", "items": {"type": "string"}},
        "notes": {"type": "array", "items": {"type": "string"}}
    }
}

# -------------------- OpenAI plumbing --------------------
client = OpenAI(api_key=API_KEY)

def _extract_text(resp: Any) -> str:
    t = getattr(resp, "output_text", None)
    if t:
        return t
    try:
        parts: List[str] = []
        for blk in getattr(resp, "output", []) or []:
            for c in getattr(blk, "content", []) or []:
                if getattr(c, "type", "") == "output_text":
                    parts.append(getattr(c, "text", ""))
        if parts:
            return "".join(parts)
    except Exception:
        pass
    try:
        return json.dumps(resp.model_dump() if hasattr(resp, "model_dump") else {}, ensure_ascii=False)
    except Exception:
        return ""

def _responses_call(model: str, prompt: str, response_format: Optional[Dict[str, Any]], max_output_tokens: int) -> str:
    kwargs: Dict[str, Any] = {"model": model, "input": prompt, "max_output_tokens": min(max_output_tokens, HARD_TOKEN_BUDGET)}
    if response_format is not None:
        kwargs["response_format"] = response_format
    t0 = time.time()
    try:
        try:
            kwargs["timeout"] = REQUEST_TIMEOUT
            resp = client.responses.create(**kwargs)  # type: ignore
        except TypeError:
            resp = client.responses.create(**{k: v for k, v in kwargs.items() if k != "timeout"})  # type: ignore
        finally:
            if time.time() - t0 > SLOW_THRESHOLD:
                print(f"[backend] … still waiting on {model} (responses.create, {int(time.time()-t0)}s)")
        return _extract_text(resp)
    except Exception:
        return _chat_call(model, prompt, json_mode=False)

def _chat_call(model: str, prompt: str, json_mode: bool) -> str:
    msgs = [
        {"role": "system", "content": "You are a principal backend architect. Always return STRICT JSON."},
        {"role": "user", "content": prompt if prompt.strip().lower().endswith("json.") else (prompt.strip() + "\nReturn STRICT JSON only. No code fences.")},
    ]
    kwargs: Dict[str, Any] = {"model": model, "messages": msgs}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    t0 = time.time()
    try:
        try:
            kwargs["timeout"] = REQUEST_TIMEOUT
            resp = client.chat.completions.create(**kwargs)  # type: ignore
        except TypeError:
            resp = client.chat.completions.create(**{k: v for k, v in kwargs.items() if k != "timeout"})  # type: ignore
        finally:
            if time.time() - t0 > SLOW_THRESHOLD:
                print(f"[backend] … still waiting on {model} (chat.completions, {int(time.time()-t0)}s)")
        return resp.choices[0].message.content or ""
    except Exception as e:
        raise

def _try_models(prompt: str, response_format: Optional[Dict[str, Any]], candidates: List[str], max_output_tokens: int = 6000) -> str:
    last = None
    for m in candidates:
        try:
            print(f"[backend] using model '{m}'")
            if hasattr(client, "responses"):
                return _responses_call(m, prompt, response_format, max_output_tokens)
            return _chat_call(m, prompt, json_mode=bool(response_format))
        except Exception as e:
            last = e
            print(f"[backend] model '{m}' failed ({e.__class__.__name__}); trying next…")
    raise RuntimeError(f"All models failed. Last error: {last}")

def _strip_fences(s: str) -> str:
    s = s.strip()
    s = re.sub(r"^```(?:json|text|javascript|ts)?\s*", "", s, flags=re.I)
    s = re.sub(r"\s*```$", "", s)
    return s.strip()

def _coerce_json(s: str) -> Dict[str, Any]:
    s = _strip_fences(s)
    start, end = s.find("{"), s.rfind("}")
    if start != -1 and end != -1:
        s = s[start:end+1]
    try:
        return json.loads(s or "{}")
    except Exception:
        s2 = re.sub(r",\s*([}\]])", r"\1", s)
        return json.loads(s2 or "{}")

def ask_json(prompt: str, schema: Optional[Dict[str, Any]], prefer: List[str], max_tokens: int = 6000) -> Dict[str, Any]:
    if "Return STRICT JSON" not in prompt:
        prompt = prompt.rstrip() + "\nReturn STRICT JSON only. No code fences."
    rf = {"type": "json_schema", "json_schema": {"name": "BackendJSON", "schema": schema}} if schema else {"type": "json_object"}
    try:
        text = _try_models(prompt, rf, prefer, max_output_tokens=min(max_tokens, HARD_TOKEN_BUDGET))
    except Exception:
        text = _try_models(prompt, None, prefer, max_output_tokens=min(max_tokens, HARD_TOKEN_BUDGET))

    if "{" not in text or "}" not in text:
        strict = prompt + "\nRespond with ONLY one JSON object."
        try:
            text = _try_models(strict, {"type": "json_object"}, CODE_MODELS, max_output_tokens=min(max_tokens, HARD_TOKEN_BUDGET))
        except Exception:
            text = _try_models(strict, None, CODE_MODELS, max_output_tokens=min(max_tokens, HARD_TOKEN_BUDGET))
    return _coerce_json(text)

# -------------------- FS helpers --------------------
def read_text(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""

def write_text(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text.replace("\r\n", "\n"), encoding="utf-8")
    print(f"[backend] wrote: {p}")

def safe_rel(root: Path, candidate: str) -> Path:
    clean = candidate.strip().lstrip("/").replace("\\", "/")
    out = (root / clean).resolve()
    if not str(out).startswith(str(root.resolve())):
        out = (root / re.sub(r"[^a-zA-Z0-9._/-]+", "_", clean)).resolve()
    return out

def list_files(root: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = str(p.relative_to(root))
        if rel.startswith(("node_modules", ".next", ".git", ".venv", "__pycache__", ".pytest_cache")):
            continue
        if p.stat().st_size > 250_000:
            continue
        rows.append({"path": rel, "bytes": p.stat().st_size, "content_snippet": read_text(p)[:MAX_SNIPPET_CHARS]})
    return rows

# -------------------- Project detection --------------------
def detect_platform(root: Path) -> str:
    pkg = root / "package.json"
    if pkg.exists():
        try:
            pj = json.loads(read_text(pkg) or "{}")
            deps = {**pj.get("dependencies", {}), **pj.get("devDependencies", {})}
            if "next" in deps or "next" in pj.get("dependencies", {}):
                return "next-route-handlers"
            return "node-express"
        except Exception:
            return "node-express"
    if (root / "pyproject.toml").exists() or (root / "requirements.txt").exists():
        return "python-fastapi"
    return "python-fastapi"  # default to FastAPI in a standalone backend/ folder

# -------------------- Patch application --------------------
def _dotset(obj: Dict[str, Any], path: str, value: Any) -> Dict[str, Any]:
    parts = [p for p in path.split(".") if p]
    cur = obj
    for i, k in enumerate(parts):
        if i == len(parts) - 1:
            cur[k] = value
        else:
            nxt = cur.get(k)
            if not isinstance(nxt, dict):
                nxt = {}
            cur[k] = nxt
            cur = nxt
    return obj

def _dotdelete(obj: Dict[str, Any], path: str) -> Dict[str, Any]:
    parts = [p for p in path.split(".") if p]
    cur = obj
    for i, k in enumerate(parts):
        if i == len(parts) - 1:
            if k in cur:
                del cur[k]
        else:
            cur = cur.get(k, {})
            if not isinstance(cur, dict):
                break
    return obj

def _deepmerge(dst: Any, src: Any) -> Any:
    if isinstance(dst, dict) and isinstance(src, dict):
        for k, v in src.items():
            dst[k] = _deepmerge(dst.get(k), v)
        return dst
    return src if src is not None else dst

def apply_actions(root: Path, actions: List[Dict[str, Any]]) -> int:
    changed = 0
    for a in actions or []:
        typ = a.get("type")
        if typ == "overwrite_file":
            path = safe_rel(root, a.get("path", ""))
            write_text(path, a.get("contents", ""))
            changed += 1
        elif typ == "replace_text":
            path = safe_rel(root, a.get("path", ""))
            if not path.exists():
                continue
            old = read_text(path)
            find, repl = a.get("find", ""), a.get("replace", "")
            occ = (a.get("occurrence", "all") or "all").lower()
            new = old
            if occ == "first":
                new = old.replace(find, repl, 1)
            elif occ == "last":
                idx = old.rfind(find)
                if idx != -1:
                    new = old[:idx] + repl + old[idx+len(find):]
            else:
                new = old.replace(find, repl)
            if new != old:
                write_text(path, new)
                changed += 1
        elif typ == "insert_near":
            path = safe_rel(root, a.get("path", ""))
            if not path.exists():
                continue
            old = read_text(path)
            anchor = a.get("anchor", "")
            pos = (a.get("position", "after") or "after").lower()
            ins = a.get("insert", "")
            if anchor and anchor in old:
                if pos == "before":
                    new = old.replace(anchor, ins + anchor, 1)
                elif pos == "replace":
                    new = old.replace(anchor, ins, 1)
                else:
                    new = old.replace(anchor, anchor + ins, 1)
                if new != old:
                    write_text(path, new)
                    changed += 1
        elif typ == "delete_range":
            path = safe_rel(root, a.get("path", ""))
            if not path.exists():
                continue
            old = read_text(path)
            start = a.get("start_marker", "")
            end = a.get("end_marker", "")
            if start and end:
                pattern = re.escape(start) + r".*?" + re.escape(end)
                new = re.sub(pattern, "", old, flags=re.S)
                if new != old:
                    write_text(path, new)
                    changed += 1
        elif typ == "update_json":
            path = safe_rel(root, a.get("path", ""))
            cur: Dict[str, Any] = {}
            if path.exists():
                try:
                    cur = json.loads(read_text(path) or "{}")
                except Exception:
                    cur = {}
            for op in a.get("json_ops", []) or []:
                kind = op.get("op")
                jpath = op.get("path", "")
                if kind == "set":
                    cur = _dotset(cur, jpath, op.get("value"))
                elif kind == "delete":
                    cur = _dotdelete(cur, jpath)
                elif kind == "merge":
                    parts = [p for p in jpath.split(".") if p]
                    ref = cur
                    for i, k in enumerate(parts):
                        if i == len(parts) - 1:
                            ref[k] = _deepmerge(ref.get(k, {}), op.get("value") or {})
                        else:
                            ref = ref.setdefault(k, {})
                            if not isinstance(ref, dict):
                                ref = {}
                                break
            write_text(path, json.dumps(cur, indent=2))
            changed += 1
        elif typ == "rename_file":
            src = safe_rel(root, a.get("from", ""))
            dst = safe_rel(root, a.get("to", ""))
            if src.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                src.replace(dst)
                print(f"[backend] renamed: {src} -> {dst}")
                changed += 1
        elif typ == "delete_file":
            path = safe_rel(root, a.get("path", ""))
            if path.exists():
                path.unlink()
                print(f"[backend] deleted: {path}")
                changed += 1
        elif typ == "ensure_import":
            path = safe_rel(root, a.get("path", ""))
            if not path.exists():
                continue
            txt = read_text(path)
            imp = a.get("import", "").strip()
            if imp and imp not in txt:
                m = re.search(r"^import\s.*?$", txt, flags=re.M)
                if m:
                    insert_at = m.end()
                    new = txt[:insert_at] + "\n" + imp + txt[insert_at:]
                else:
                    new = imp + "\n" + txt
                write_text(path, new)
                changed += 1
    return changed

# -------------------- Planning & code gen --------------------
def make_backend_spec(user_prompt: str, platform: str, index: List[Dict[str, Any]]) -> Dict[str, Any]:
    # keep index compact
    idx = json.dumps(index, ensure_ascii=False)
    if len(idx) > MAX_INDEX_BYTES:
        idx = idx[:MAX_INDEX_BYTES]

    defaults = """
Defaults:
- Always include GET /api/healthz (or /healthz) that returns { ok: true }.
- Validate inputs (Zod on Node/Next, Pydantic on FastAPI).
- Rate limit: very simple in-memory token bucket per IP (no external services).
- No auth by default unless the prompt asks; if needed, JWT with HS256 and env JWT_SECRET.
- Persistence: 'none' unless prompt clearly asks; then prefer SQLite file with minimal setup (but keep optional).
- CORS disabled unless prompt asks for public API.
"""
    prompt = f"""
You are designing a backend surface for an existing project.

User prompt (intent/requirements):
{user_prompt}

Detected platform: {platform}

Repo index (path + snippet; truncated):
{idx}

{defaults}

Return STRICT JSON with:
- platform: "next-route-handlers" | "node-express" | "python-fastapi"
- summary: short description
- endpoints[]: method, path, handler_purpose, request_schema, response_schema, needs_auth(bool), rate_limit{{ tokens:int, interval_ms:int }}
- env_vars[] if needed
- deps[] and dev_deps[] minimal set for this platform
- notes[]
"""
    return ask_json(prompt, BACKEND_SPEC_SCHEMA, PLAN_MODELS, max_tokens=2200)

def code_patches_for_backend(root: Path, spec: Dict[str, Any]) -> Dict[str, Any]:
    # Provide guardrails & templates so the code model emits concrete files
    scaffolds = {
        "next-route-handlers": """Create TS Route Handlers under app/api/* with Next.js 14:
- Example /api/healthz/route.ts: returns JSON {ok:true,ts:number}
- Use Zod for request body validation in POST handlers.
- Add tiny limiter utility at app/api/_lib/limiter.ts (per-IP).
- Ensure package.json scripts: "build": "next build --no-lint", "start": "next start".
""",
        "node-express": """Create backend/server.ts with Express 4:
- Register /api/healthz.
- For POST endpoints: zod validation and express.json().
- Tiny per-IP limiter util in backend/limiter.ts.
- Update package.json: deps express, zod; devDeps ts-node, typescript; scripts: "dev:server": "ts-node --transpile-only backend/server.ts", "start:server": "node dist/server.js" (optional).
""",
        "python-fastapi": """Create backend/main.py with FastAPI:
- Endpoints per spec; pydantic models; /healthz.
- requirements.txt add: fastapi, uvicorn, pydantic.
- Add simple rate limiter (per-IP dict with timestamps).
- Start command for smoke: python -m uvicorn backend.main:app --port {PORT}
"""
    }

    prompt = f"""
You are gpt-5-codex. Generate STRICT JSON patch actions to implement the backend per this spec.

BackendSpec:
{json.dumps(spec, indent=2)}

Scaffold notes:
{scaffolds.get(spec.get('platform','next-route-handlers'), '')}

Rules:
- Only minimal, production-safe defaults; no external services.
- Implement /api/healthz (or /healthz) always.
- For Next.js Route Handlers: files under app/api/NAME/route.ts with Request/Response Web API.
- For Express: backend/server.ts + backend/limiter.ts; ensure JSON body parsing.
- For FastAPI: backend/main.py with pydantic models; CORS off by default; include simple limiter.
- Update package.json or requirements.txt as needed via update_json / overwrite_file.
- No commentary inside files; just code.
- Keep TS strict-compatible.

Return STRICT JSON: {{ "actions": [...], "notes": [...] }} following Patch Action schema.
"""
    return ask_json(prompt, PATCH_ACTION_SCHEMA, CODE_MODELS, max_tokens=6000)

# -------------------- Build / Start / Smoke --------------------
def which(cmd: str) -> bool:
    import shutil as _sh
    return _sh.which(cmd) is not None

def run(cmd: List[str], cwd: Optional[str] = None) -> subprocess.CompletedProcess:
    print(f"[backend] $ {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

def align_scripts_if_next(root: Path) -> None:
    p = root / "package.json"
    if not p.exists():
        return
    try:
        data = json.loads(read_text(p) or "{}")
        scripts = data.setdefault("scripts", {})
        scripts.setdefault("build", "next build --no-lint")
        scripts.setdefault("start", "next start")
        write_text(p, json.dumps(data, indent=2))
    except Exception:
        pass

def npm_install(root: Path) -> bool:
    for args in [
        ["npm", "install", "--no-audit", "--no-fund"],
        ["npm", "install", "--no-audit", "--no-fund", "--legacy-peer-deps"],
        ["npm", "install", "--no-audit", "--no-fund", "--force"],
    ]:
        r = run(args, cwd=str(root))
        print(r.stdout)
        if r.returncode == 0 and "ERR!" not in r.stdout:
            return True
    return False

def pip_install(root: Path) -> bool:
    req = root / "requirements.txt"
    if not req.exists():
        return True
    r = run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], cwd=str(root))
    print(r.stdout)
    return r.returncode == 0

def _free_port(preferred: int = 4025) -> int:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", preferred))
            return preferred
    except OSError:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        return port

def _start_proc(cmd: List[str], cwd: Path) -> Tuple[subprocess.Popen, "queue.Queue[str]"]:
    proc = subprocess.Popen(cmd, cwd=str(cwd), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    q: "queue.Queue[str]" = queue.Queue()
    t = threading.Thread(target=lambda: _pipe_reader(proc, q), daemon=True)
    t.start()
    return proc, q

def _pipe_reader(proc: subprocess.Popen, q: "queue.Queue[str]") -> None:
    try:
        for line in iter(proc.stdout.readline, ""):
            if not line:
                break
            q.put(line.rstrip("\n"))
    except Exception:
        pass
    finally:
        q.put("__EOF__")

def _drain(q: "queue.Queue[str]", limit: int = 400) -> List[str]:
    out: List[str] = []
    while True:
        try:
            item = q.get_nowait()
        except queue.Empty:
            break
        if item == "__EOF__":
            break
        out.append(item)
    return out[-limit:]

def smoke_check(root: Path, platform: str, start_cmd: Optional[str], port: int, path_hint: str = "/api/healthz") -> bool:
    if platform == "python-fastapi" and start_cmd is None:
        cmd = [sys.executable, "-m", "uvicorn", "backend.main:app", "--port", str(port)]
    elif platform in ("next-route-handlers", "node-express") and start_cmd is None:
        # try npm start; Express may have dev:server, but start should exist after patches
        cmd = ["npm", "run", "start"]
    else:
        cmd = (start_cmd or "").replace("{PORT}", str(port)).split()

    print(f"[backend] Smoke on port {port} …")
    proc, q = _start_proc(cmd, root)
    time.sleep(2.5)
    try:
        # Try /api/healthz then /healthz
        for path in [path_hint, "/healthz"]:
            try:
                r = requests.get(f"http://127.0.0.1:{port}{path}", timeout=10)
                if r.status_code == 200 and "ok" in (r.text.lower()):
                    print("[backend] ✅ Smoke 200 OK.")
                    return True
            except Exception:
                pass
        return False
    finally:
        try:
            logs = "\n".join(_drain(q))
            if logs:
                print("[backend] logs (tail):\n" + logs.splitlines()[-40:] and "\n".join(logs.splitlines()[-40:]))
        finally:
            try:
                proc.terminate(); proc.wait(timeout=5)
            except Exception:
                proc.kill()

# -------------------- Main flow --------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="AI-first backend generator for existing projects.")
    ap.add_argument("--root", type=str, default=".", help="Project root.")
    ap.add_argument("--prompt", type=str, default="", help="Backend intent (endpoints, auth, etc.).")
    ap.add_argument("--plan-only", action="store_true", help="Only print plan (BackendSpec) and exit.")
    ap.add_argument("--apply", action="store_true", help="Apply patches (default on if not plan-only).")
    ap.add_argument("--build", action="store_true", help="Install deps/build if applicable.")
    ap.add_argument("--smoke", action="store_true", help="Run a quick smoke check after build.")
    ap.add_argument("--start-cmd", type=str, default=None, help="Custom start command; {PORT} substituted.")
    ap.add_argument("--port", type=int, default=4025, help="Port for smoke check.")
    return ap.parse_args()

def main() -> int:
    args = parse_args()
    root = Path(args.root).resolve()
    if not root.exists():
        print(f"[backend] Root not found: {root}", file=sys.stderr)
        return 2

    platform = detect_platform(root)
    index = list_files(root)
    print(f"[backend] detected platform: {platform}")
    print(f"[backend] indexed {len(index)} file(s)")

    user_prompt = args.prompt.strip() or "MVP backend with /api/healthz plus any obvious endpoints inferred from repo."

    # 1) Plan
    spec = make_backend_spec(user_prompt, platform, index)
    print("[backend] BackendSpec:", json.dumps(spec, indent=2))

    if args.plan_only and not args.apply:
        return 0

    # 2) Code patches
    patch = code_patches_for_backend(root, spec)
    actions = patch.get("actions", [])
    if not actions:
        print("[backend] Code model returned no actions; nothing to apply.")
        return 0

    changed = apply_actions(root, actions)
    print(f"[backend] applied {changed} action(s).")

    # 3) Build/install (optional)
    ok_build = True
    if args.build:
        if platform in ("next-route-handlers", "node-express"):
            align_scripts_if_next(root)
            ok_build = npm_install(root)
        else:
            ok_build = pip_install(root)
        print(f"[backend] build/install: {'OK' if ok_build else 'FAILED'}")

    # 4) Smoke (optional)
    if args.smoke:
        port = args.port or _free_port(4025)
        ok_smoke = smoke_check(root, platform, args.start_cmd, port)
        if not ok_smoke:
            print("[backend] Smoke did not pass.", file=sys.stderr)
            return 6

    print("[backend] ✅ Backend generation complete.")
    return 0

if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)