#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
agent_heal_back.py — Backend-focused autonomous healer (compile + runtime).

Stacks:
  • Python: FastAPI, Flask, Django (auto-detect), generic pytest
  • Node: Express / Nest / generic node backend

Approach:
  1) Preflight (env + model probes)
  2) Index → Triage with o3 → Patch with gpt-5-codex (fallback o3)
  3) Safe apply (syntax/parse gates; backups)
  4) Install deps → Build (or Django mgmt) → Smoke-run (HTTP GET)
  5) Repeat up to --rounds

Models: o3 (planning), gpt-5-codex (patch). Only these two are used (codex falls back to o3).
Env:
  OPENAI_API_KEY=...
  OPENAI_PLAN_MODEL=o3
  OPENAI_CODE_MODEL=gpt-5-codex
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

# --- .env (optional)
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# --- OpenAI SDK
try:
    from openai import OpenAI  # >= 1.0
except Exception:
    OpenAI = None

# ============================ Tunables ============================

PLAN_MODEL = os.getenv("OPENAI_PLAN_MODEL", "o3")
CODE_MODEL = os.getenv("OPENAI_CODE_MODEL", "gpt-5-codex")
CODE_FALLBACK = "o3"  # still within constraint

REQ_TIMEOUT = float(os.getenv("OPENAI_TIMEOUT", "60"))
MAX_RETRIES = int(os.getenv("OPENAI_MAX_RETRIES", "1"))
MAX_OUTPUT_TOKENS = int(os.getenv("OPENAI_MAX_OUTPUT_TOKENS", "5500"))
MAX_INDEX_BYTES = int(os.getenv("HEAL_BACK_MAX_INDEX_BYTES", "140000"))
MAX_SNIPPET = int(os.getenv("HEAL_BACK_MAX_SNIPPET", "1600"))
DEFAULT_ROUNDS = 4

ENTERPRISE_RUBRIC = """
- Keep runtime minimal and secure; no eval; pin deps when adding.
- Prefer uvicorn/gunicorn for ASGI/WSGI; proper app import path.
- Django: safe migrations/collectstatic, DEBUG off in production.
- API a11y (status codes), health endpoints; avoid blocking calls on main thread.
""".strip()

# ============================ JSON Schemas ============================

PATCH_ACTION_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "actions": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["type"],
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": [
                            "overwrite_file",
                            "replace_text",
                            "insert_near",
                            "delete_range",
                            "update_json",
                            "ensure_import",
                            "rename_file",
                            "delete_file",
                            "update_requirements",
                        ],
                    },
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
                                "value": {},
                            },
                        },
                    },
                    "from": {"type": "string"},
                    "to": {"type": "string"},
                    "import": {"type": "string"},
                    "requirements": {
                        "type": "array",
                        "items": {"type": "string"}
                    },
                },
            },
        },
        "notes": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["actions"],
}

HEAL_SPEC_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "problem_summary": {"type": "string"},
        "priority_files": {"type": "array", "items": {"type": "string"}},
        "recommended_deps": {"type": "array", "items": {"type": "string"}},
        "strategies": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["problem_summary", "priority_files", "strategies"],
}

# ============================ Utilities ============================

def log(msg: str) -> None:
    print(f"[heal-back] {msg}")

def load_text(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""

def write_text(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text.replace("\r\n", "\n"), encoding="utf-8")
    log(f"wrote: {p}")

def run(cmd: List[str], cwd: Optional[str] = None, env: Optional[Dict[str, str]] = None) -> subprocess.CompletedProcess:
    log("$ " + " ".join(cmd))
    return subprocess.run(cmd, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)

def which(name: str) -> bool:
    return shutil.which(name) is not None

def safe_rel(root: Path, rel: str) -> Path:
    clean = (rel or "").strip().lstrip("/").replace("\\", "/")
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
        if rel.startswith((".git", ".venv", "__pycache__", ".pytest_cache", "node_modules", ".next")):
            continue
        if p.stat().st_size > 350_000:
            continue
        rows.append({"path": rel, "bytes": p.stat().st_size, "content_snippet": load_text(p)[:MAX_SNIPPET]})
    return rows

# ============================ OpenAI plumbing ============================

def make_client() -> OpenAI:
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY not set.")
    if OpenAI is None:
        raise RuntimeError("OpenAI SDK unavailable. pip install openai>=1.0")
    try:
        return OpenAI(api_key=key, timeout=REQ_TIMEOUT, max_retries=MAX_RETRIES)
    except TypeError:
        return OpenAI(api_key=key)

_client = None
def client() -> OpenAI:
    global _client
    if _client is None:
        _client = make_client()
    return _client

def _extract_text(resp: Any) -> str:
    t = getattr(resp, "output_text", None)
    if t:
        return t
    try:
        return resp.choices[0].message.content or ""
    except Exception:
        try:
            return json.dumps(resp.model_dump(), ensure_ascii=False)
        except Exception:
            return ""

def _responses_call(model: str, prompt: str, schema: Optional[Dict[str, Any]]) -> str:
    kwargs: Dict[str, Any] = {
        "model": model,
        "input": prompt if prompt.strip().endswith("No code fences.") else (prompt + "\nReturn STRICT JSON. No code fences."),
        "max_output_tokens": min(MAX_OUTPUT_TOKENS, 7000),
    }
    if schema:
        kwargs["response_format"] = {"type": "json_schema", "json_schema": {"name": "HealJSON", "schema": schema}}
    try:
        resp = client().responses.create(**kwargs)  # type: ignore
        return _extract_text(resp)
    except Exception:
        resp = client().chat.completions.create(model=model, messages=[
            {"role": "system", "content": "Return STRICT JSON. No code fences."},
            {"role": "user", "content": prompt},
        ])  # type: ignore
        return _extract_text(resp)

def _model_available(m: str) -> bool:
    try:
        _ = _responses_call(m, '{"probe":true}', None)
        return True
    except Exception:
        return False

def ask_json(model: str, prompt: str, schema: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    txt = _responses_call(model, prompt, schema)
    return salvage_json_object(txt)

# ============================ JSON salvage ============================

def salvage_json_object(s: str) -> Dict[str, Any]:
    s = s.strip()
    s = re.sub(r"^```(?:json|text|.*?)\s*", "", s, flags=re.I)
    s = re.sub(r"\s*```$", "", s)
    # fast path
    try:
        if s.startswith("{") and s.endswith("}"):
            return json.loads(s)
    except Exception:
        pass
    # brace-balance
    best = None; best_score = -1
    depth = 0; start = -1
    for i,ch in enumerate(s):
        if ch == "{":
            if depth == 0: start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start != -1:
                frag = s[start:i+1]
                try:
                    obj = json.loads(frag)
                    score = 0
                    if isinstance(obj, dict):
                        if "actions" in obj: score += 2
                        if "problem_summary" in obj: score += 1
                    if score > best_score:
                        best = obj; best_score = score
                except Exception:
                    pass
                start = -1
    if best is not None:
        return best
    # trailing comma fix
    try:
        s2 = re.sub(r",\s*([}\]])", r"\1", s)
        return json.loads(s2)
    except Exception:
        return {}

# ============================ Patch engine ============================

def _dotset(obj: Dict[str, Any], path: str, value: Any) -> Dict[str, Any]:
    cur = obj
    parts = [p for p in path.split(".") if p]
    for i,k in enumerate(parts):
        if i == len(parts)-1:
            cur[k] = value
        else:
            cur = cur.setdefault(k, {})
    return obj

def _dotdelete(obj: Dict[str, Any], path: str) -> Dict[str, Any]:
    cur = obj
    parts = [p for p in path.split(".") if p]
    for i,k in enumerate(parts):
        if i == len(parts)-1:
            cur.pop(k, None)
        else:
            cur = cur.get(k, {})
            if not isinstance(cur, dict): break
    return obj

def _deepmerge(dst: Any, src: Any) -> Any:
    if isinstance(dst, dict) and isinstance(src, dict):
        for k,v in src.items():
            dst[k] = _deepmerge(dst.get(k), v)
        return dst
    return src if src is not None else dst

def _syntax_check_python(paths: List[Path]) -> bool:
    ok = True
    for p in paths:
        if p.suffix.lower() != ".py": continue
        try:
            compile(load_text(p), str(p), "exec")
        except Exception as e:
            print(f"[heal-back] python syntax error in {p}: {e}")
            ok = False
    return ok

def _parse_gate_ts(root: Path, files: List[Path]) -> bool:
    if not which("npx"): return True
    ok = True
    for p in files:
        if p.suffix.lower() not in (".ts", ".tsx", ".js", ".jsx"): continue
        r = run(["npx", "--yes", "esbuild", str(p), "--bundle", "--platform=node", "--log-level=error", "--outfile=/dev/null"], cwd=str(root))
        if r.returncode != 0:
            ok = False
            print(r.stdout)
    return ok

def apply_actions(root: Path, actions: List[Dict[str, Any]]) -> int:
    backups: Dict[Path, str] = {}
    touched: List[Path] = []
    changed = 0

    def stage_write(path: Path, content: str):
        orig = path.exists() and load_text(path) or ""
        backups.setdefault(path, orig)
        write_text(path, content)
        if path not in touched: touched.append(path)

    for a in actions or []:
        t = a.get("type")
        if t == "overwrite_file":
            path = safe_rel(root, a.get("path", ""))
            stage_write(path, a.get("contents", ""))
            changed += 1

        elif t == "replace_text":
            path = safe_rel(root, a.get("path", ""))
            if not path.exists(): continue
            old = load_text(path)
            find = a.get("find", "")
            repl = a.get("replace", "")
            occ = (a.get("occurrence", "all") or "all").lower()
            new = old
            if occ == "first":
                new = old.replace(find, repl, 1)
            elif occ == "last":
                idx = old.rfind(find)
                if idx != -1: new = old[:idx] + repl + old[idx+len(find):]
            else:
                new = old.replace(find, repl)
            if new != old:
                stage_write(path, new); changed += 1

        elif t == "insert_near":
            path = safe_rel(root, a.get("path",""))
            if not path.exists(): continue
            old = load_text(path)
            anchor = a.get("anchor","")
            pos = (a.get("position","after") or "after").lower()
            ins = a.get("insert","")
            if anchor and anchor in old:
                if pos == "before": new = old.replace(anchor, ins + anchor, 1)
                elif pos == "replace": new = old.replace(anchor, ins, 1)
                else: new = old.replace(anchor, anchor + ins, 1)
                if new != old:
                    stage_write(path, new); changed += 1

        elif t == "delete_range":
            path = safe_rel(root, a.get("path",""))
            if not path.exists(): continue
            old = load_text(path)
            start = a.get("start_marker",""); end = a.get("end_marker","")
            if start and end:
                pat = re.escape(start) + r".*?" + re.escape(end)
                new = re.sub(pat, "", old, flags=re.S)
                if new != old:
                    stage_write(path, new); changed += 1

        elif t == "update_json":
            path = safe_rel(root, a.get("path",""))
            cur: Dict[str, Any] = {}
            if path.exists():
                try: cur = json.loads(load_text(path) or "{}")
                except Exception: cur = {}
            for op in a.get("json_ops", []) or []:
                opk = op.get("op"); jpath = op.get("path","")
                if opk == "set": cur = _dotset(cur, jpath, op.get("value"))
                elif opk == "delete": cur = _dotdelete(cur, jpath)
                elif opk == "merge":
                    parts = [p for p in jpath.split(".") if p]
                    ref = cur
                    for i,k in enumerate(parts):
                        if i == len(parts)-1:
                            ref[k] = _deepmerge(ref.get(k, {}), op.get("value") or {})
                        else:
                            ref = ref.setdefault(k, {})
                            if not isinstance(ref, dict): break
            stage_write(path, json.dumps(cur, indent=2)); changed += 1

        elif t == "ensure_import":
            path = safe_rel(root, a.get("path",""))
            if not path.exists(): continue
            imp = (a.get("import","") or "").strip()
            txt = load_text(path)
            if imp and imp not in txt:
                m = re.search(r"^import\s.*?$", txt, flags=re.M)
                new = (txt[:m.end()] + "\n" + imp + txt[m.end():]) if m else (imp + "\n" + txt)
                stage_write(path, new); changed += 1

        elif t == "rename_file":
            src = safe_rel(root, a.get("from","")); dst = safe_rel(root, a.get("to",""))
            if src.exists():
                backups.setdefault(src, load_text(src))
                dst.parent.mkdir(parents=True, exist_ok=True)
                src.replace(dst); touched.append(dst)
                log(f"renamed: {src} -> {dst}"); changed += 1

        elif t == "delete_file":
            path = safe_rel(root, a.get("path",""))
            if path.exists():
                backups.setdefault(path, load_text(path))
                path.unlink(); log(f"deleted: {path}"); changed += 1

        elif t == "update_requirements":
            # append unique lines to requirements.txt (pin if provided)
            reqp = safe_rel(root, a.get("path","requirements.txt") or "requirements.txt")
            cur = []
            if reqp.exists():
                cur = [L.strip() for L in load_text(reqp).splitlines()]
            want = [r.strip() for r in (a.get("requirements") or []) if r.strip()]
            add = []
            have_lower = {L.split("==")[0].strip().lower() for L in cur if L}
            for r in want:
                base = r.split("==")[0].split(">=")[0].split("~=")[0].strip().lower()
                if base and base not in have_lower:
                    add.append(r)
            if add:
                text = ("\n".join(cur) + ("\n" if cur else "")) + "\n".join(add) + "\n"
                stage_write(reqp, text); changed += 1

    # gates
    py_paths = [p for p in touched if p.suffix.lower() == ".py"]
    ts_paths = [p for p in touched if p.suffix.lower() in (".ts", ".tsx", ".js", ".jsx")]
    py_ok = _syntax_check_python(py_paths)
    ts_ok = _parse_gate_ts(root, ts_paths)
    if not (py_ok and ts_ok):
        # rollback
        for p,content in backups.items():
            write_text(p, content)
        log("parse gate failed; rolled back patch batch.")
        return 0
    return changed

# ============================ Detection ============================

@dataclass
class Project:
    kind: str                 # python-fastapi|python-flask|python-django|node|unknown
    root: Path
    py_interpreter: Optional[Path] = None
    venv_path: Optional[Path] = None
    start_cmd: Optional[str] = None
    health_paths: Tuple[str,...] = ("/health", "/api/health", "/")

def detect_backend(root: Path, override_start: Optional[str]) -> Project:
    files = list(root.rglob("*"))
    has_manage = any(p.name == "manage.py" for p in files)
    if has_manage:
        return Project(kind="python-django", root=root, start_cmd=override_start or "python manage.py runserver 127.0.0.1:{PORT}")

    # scan for fastapi / flask markers
    idx = list_files(root)
    blob = "\n".join(r.get("content_snippet","") for r in idx[:200])
    if re.search(r"\bfrom\s+fastapi\b|\bFastAPI\s*\(", blob):
        # guess module:app
        mod = "main:app"
        for cand in ["main.py", "app/main.py", "api/main.py", "src/main.py"]:
            if (root / cand).exists(): 
                if cand.endswith("main.py"): mod = cand[:-3].replace("/", ".") + ":app"
                break
        return Project(kind="python-fastapi", root=root,
                       start_cmd=override_start or f"uvicorn {mod} --port {{PORT}}")

    if re.search(r"\bfrom\s+flask\b|\bFlask\s*\(", blob):
        # guess FLASK_APP
        app_mod = "app"
        for cand in ["app.py", "wsgi.py", "src/app.py", "api/app.py", "main.py"]:
            if (root / cand).exists():
                app_mod = cand[:-3].replace("/", ".")
                break
        return Project(kind="python-flask", root=root,
                       start_cmd=override_start or f"python -m flask run --host 127.0.0.1 --port {{PORT}}",
        )

    # Node?
    if (root / "package.json").exists():
        return Project(kind="node", root=root, start_cmd=override_start or "npm run start -- -p {PORT}")

    return Project(kind="unknown", root=root, start_cmd=override_start or "")

# ============================ Python env / build ============================

def _python_cmds(proj: Project) -> Tuple[Path, Dict[str,str]]:
    # ensure .venv
    venv = proj.venv_path or (proj.root / ".venv")
    venv_python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    env = os.environ.copy()
    if not venv_python.exists():
        if which("uv"):
            run(["uv", "venv", str(venv)], cwd=str(proj.root))
        else:
            run([sys.executable, "-m", "venv", str(venv)], cwd=str(proj.root))
    # upgrade pip/setuptools/wheel
    run([str(venv_python), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"], cwd=str(proj.root))
    env["VIRTUAL_ENV"] = str(venv)
    env["PATH"] = str(venv_python.parent) + os.pathsep + env.get("PATH","")
    return venv_python, env

def py_install(proj: Project) -> Tuple[bool, str]:
    py, env = _python_cmds(proj)
    if (proj.root / "requirements.txt").exists():
        r = run([str(py), "-m", "pip", "install", "-r", "requirements.txt"], cwd=str(proj.root), env=env)
        print(r.stdout)
        if r.returncode != 0: return False, r.stdout
    elif (proj.root / "pyproject.toml").exists():
        # try pip first, then uv if present
        if which("uv"):
            r = run(["uv", "pip", "install", "-r", "pyproject.toml"], cwd=str(proj.root), env=env)
        else:
            r = run([str(py), "-m", "pip", "install", "."], cwd=str(proj.root), env=env)
        print(r.stdout)
        if r.returncode != 0: return False, r.stdout
    else:
        # no deps file—ok
        pass

    # framework-specific add-ons: ensure uvicorn for ASGI
    if proj.kind in ("python-fastapi",) and not which("uvicorn"):
        r = run([str(py), "-m", "pip", "install", "uvicorn[standard]==0.30.1"], cwd=str(proj.root), env=env)
        print(r.stdout)
    if proj.kind == "python-flask":
        # ensure flask CLI is present (flask package)
        r = run([str(py), "-m", "pip", "install", "flask>=2.3"], cwd=str(proj.root), env=env)
        print(r.stdout)
    if proj.kind == "python-django":
        # ensure django
        r = run([str(py), "-m", "pip", "install", "django>=4.2"], cwd=str(proj.root), env=env)
        print(r.stdout)
    return True, "installed"

def py_build(proj: Project) -> Tuple[bool, str]:
    py, env = _python_cmds(proj)
    if proj.kind == "python-django":
        # run migrations + collectstatic (best effort)
        if (proj.root / "manage.py").exists():
            r1 = run([str(py), "manage.py", "migrate", "--noinput"], cwd=str(proj.root), env=env)
            print(r1.stdout)
            r2 = run([str(py), "manage.py", "collectstatic", "--noinput"], cwd=str(proj.root), env=env)
            print(r2.stdout)
    # tests if present
    if (proj.root / "pytest.ini").exists() or any((proj.root / d).exists() for d in ("tests","test")):
        r = run([str(py), "-m", "pytest", "-q"], cwd=str(proj.root), env=env)
        print(r.stdout)
        return r.returncode == 0, r.stdout
    return True, "python: build ok"

def node_install_build(root: Path) -> Tuple[bool, str]:
    def npm_install() -> bool:
        for args in (
            ["npm", "install", "--no-audit", "--no-fund"],
            ["npm", "install", "--no-audit", "--no-fund", "--legacy-peer-deps"],
            ["npm", "install", "--no-audit", "--no-fund", "--force"],
        ):
            r = run(args, cwd=str(root)); print(r.stdout)
            if r.returncode == 0 and "ERR!" not in r.stdout: return True
        return False
    if not npm_install(): return False, "npm install failed"
    if (root / "package.json").exists():
        pj = json.loads(load_text(root/"package.json") or "{}")
        scripts = pj.get("scripts", {})
        if "build" in scripts:
            b = run(["npm", "run", "build"], cwd=str(root)); print(b.stdout)
            return b.returncode == 0 and "Failed to compile" not in b.stdout, b.stdout
    return True, "node: build ok"

# ============================ Smoke ============================

def _free_port(preferred: int=8080) -> int:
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

def _start_backend(proj: Project, port: int, extra_env: Optional[Dict[str,str]]=None) -> Tuple[subprocess.Popen, Dict[str,str]]:
    env = os.environ.copy()
    if proj.kind.startswith("python"):
        py, venv_env = _python_cmds(proj)
        env.update(venv_env)
        env.setdefault("PORT", str(port))
        if proj.kind == "python-flask":
            # attempt to set FLASK_APP from guess
            if "FLASK_APP" not in env:
                # best-guess: look for app.py or wsgi.py
                for cand in ["app.py","wsgi.py","main.py","api/app.py","src/app.py"]:
                    if (proj.root / cand).exists():
                        env["FLASK_APP"] = cand[:-3].replace("/", ".")
                        break
        cmd = ["bash","-lc", proj.start_cmd.format(PORT=port)] if os.name != "nt" else ["cmd","/c", proj.start_cmd.format(PORT=port)]
    else:  # node
        env.setdefault("PORT", str(port))
        cmd = ["bash","-lc", proj.start_cmd.format(PORT=port)] if os.name != "nt" else ["cmd","/c", proj.start_cmd.format(PORT=port)]
    if extra_env: env.update(extra_env)
    proc = subprocess.Popen(cmd, cwd=str(proj.root), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    return proc, env

def smoke(proj: Project, port: int, timeout: float=12.0) -> Tuple[bool, str]:
    proc, _ = _start_backend(proj, port)
    time.sleep(2.5)
    urls = [f"http://127.0.0.1:{port}{p}" for p in proj.health_paths]
    last_exc = None
    try:
        for u in urls:
            try:
                r = requests.get(u, timeout=5)
                if r.status_code < 500 and len(r.text) >= 1:
                    log(f"Smoke 200ish at {u}")
                    return True, f"OK {u}"
            except Exception as e:
                last_exc = e
                continue
        return False, f"no healthy response ({last_exc})"
    finally:
        try:
            proc.terminate(); proc.wait(timeout=4)
        except Exception:
            proc.kill()
        time.sleep(0.5)

# ============================ LLM: triage & patch ============================

def make_heal_spec(user_goal: str, logs: str, index: List[Dict[str, Any]]) -> Dict[str, Any]:
    idx = json.dumps(index, ensure_ascii=False)
    if len(idx) > MAX_INDEX_BYTES: idx = idx[:MAX_INDEX_BYTES]
    prompt = f"""
You are o3. Triage the backend failure and create a HealSpec.

Goal:
{user_goal}

Logs (truncated):
{logs[:50000]}

Repo index (path + snippet; truncated):
{idx}

Rubric:
{ENTERPRISE_RUBRIC}

Return STRICT JSON:
- problem_summary (string)
- priority_files[] (string)
- recommended_deps[] (string)  # only if essential
- strategies[] (string)
"""
    return ask_json(PLAN_MODEL, prompt, HEAL_SPEC_SCHEMA)

def patch_from_logs(heal_spec: Dict[str, Any], logs: str, index: List[Dict[str, Any]]) -> Dict[str, Any]:
    idx = json.dumps(index, ensure_ascii=False)
    if len(idx) > MAX_INDEX_BYTES: idx = idx[:MAX_INDEX_BYTES]
    prompt = f"""
You are a backend code surgeon. Produce STRICT JSON patch actions to FIX the issue(s).

HealSpec:
{json.dumps(heal_spec, indent=2)}

Logs (truncated):
{logs[:50000]}

Index (truncated):
{idx}

Rules:
- Minimal, safe diffs. Valid Python/Node syntax.
- If adding Python deps, use "update_requirements" action with concrete pins (e.g., fastapi==0.115.*).
- If Node backend, modify package.json via update_json (dependencies/devDependencies) and scripts if missing.
- Do NOT add secrets; use env variables with sensible defaults.
- No comments inside code files. No code fences.

Return {{ "actions": [...], "notes": [...] }} matching:
{json.dumps(PATCH_ACTION_SCHEMA, indent=2)}
"""
    model = CODE_MODEL if _model_available(CODE_MODEL) else CODE_FALLBACK
    return ask_json(model, prompt, PATCH_ACTION_SCHEMA)

# ============================ Main heal loop ============================

def build_phase(proj: Project) -> Tuple[bool, str]:
    if proj.kind.startswith("python"):
        ok_i, logs_i = py_install(proj)
        if not ok_i: return False, logs_i
        ok_b, logs_b = py_build(proj)
        return ok_b, logs_b
    elif proj.kind == "node":
        return node_install_build(proj.root)
    return False, "unknown project type"

def heal(root: Path, rounds: int, run_smoke: bool, override_start: Optional[str], override_install: Optional[str], port: Optional[int]) -> int:
    proj = detect_backend(root, override_start)
    if proj.kind == "unknown":
        log("Unknown backend type. Provide --start-cmd/--install-cmd or add recognizable files.")
    if override_install:
        log("Using custom install command.")
    last_logs = ""

    for i in range(1, rounds+1):
        log(f"=== HEAL BACK ROUND {i}/{rounds} ===")
        # Install/build
        if override_install:
            r = run(["bash","-lc", override_install], cwd=str(root))
            print(r.stdout)
            ok_build = (r.returncode == 0)
            last_logs = r.stdout
        else:
            ok_build, build_logs = build_phase(proj)
            last_logs = build_logs
        if ok_build:
            log("Build passed.")
            if run_smoke:
                p = port or _free_port(8080)
                ok_sm, sm_logs = smoke(proj, p)
                if ok_sm:
                    log("✅ Build + smoke passed.")
                    return 0
                else:
                    log("Smoke failed; triaging from runtime logs.")
                    last_logs = sm_logs
            else:
                log("✅ Build OK (no smoke requested).")
                return 0

        # Triage → Patch
        index = list_files(root)
        spec = make_heal_spec(
            user_goal="Fix compile/runtime issues so backend installs, builds (or migrates), and serves a 200 OK health/ root.",
            logs=last_logs,
            index=index,
        )
        print("[heal-back] HealSpec:", json.dumps(spec, indent=2))
        patch = patch_from_logs(spec, last_logs, index)
        actions = patch.get("actions", [])
        if not actions:
            # smaller index retry
            slim = index[: max(12, len(index)//4)]
            patch = patch_from_logs(spec, last_logs, slim)
            actions = patch.get("actions", [])
        if not actions:
            log("No actions returned; continuing to next round.")
            continue

        changed = apply_actions(root, actions)
        log(f"applied {changed} action(s).")

    log("❌ Healing rounds exhausted.")
    return 6

# ============================ CLI ============================

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Backend healer (o3 + gpt-5-codex).")
    ap.add_argument("--root", type=str, default=".", help="Project root.")
    ap.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS, help="Max healing rounds.")
    ap.add_argument("--smoke", action="store_true", help="Start server and GET /health,/api/health,/ .")
    ap.add_argument("--port", type=int, default=0, help="Preferred port for smoke (0 picks a free port).")
    ap.add_argument("--start-cmd", type=str, default=None, help="Override start command. You may use {PORT} token.")
    ap.add_argument("--install-cmd", type=str, default=None, help="Override install/build command.")
    return ap.parse_args()

def main() -> int:
    args = parse_args()
    root = Path(args.root).resolve()
    if not root.exists():
        print(f"Root not found: {root}", file=sys.stderr)
        return 2
    return heal(root, rounds=max(1, args.rounds), run_smoke=bool(args.smoke),
                override_start=args.start_cmd, override_install=args.install_cmd,
                port=(args.port or None))

if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)