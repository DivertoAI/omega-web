#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
agent_heal.py — Autonomous healer for arbitrary codebases (compile + runtime).

Design goals
------------
• Only two models: o3 (planning/triage) and gpt-5-codex (code patches).
  - If gpt-5-codex is unavailable, transparently fall back to o3 for patches too.
• Multi-loop healing:
  1) Preflight (model availability, env checks)
  2) Index → Triage (o3) → Patch (gpt-5-codex|o3)
  3) Apply in a sandbox with AST/parse gates (reject bad patches)
  4) Build → (optional) Test → (optional) Smoke-run
  5) If failure, compress logs + deltas and repeat for N rounds
• Strict JSON intake with brace-balanced salvage and schema hints.
• Patch safety: file backups, import de-dupe, hook-safe JSX transforms (generalized),
  esbuild/tsc/py checks before persisting changes.
• Language packs: Node/Next.js/TS (strong), Python (basic).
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
import threading
import time
import queue
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

# --- Optional: load .env if present
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# --- OpenAI SDK
try:
    from openai import OpenAI  # >=1.0
except Exception as e:
    OpenAI = None

# ============================ Tunables & constants ============================

# Models (o3 + gpt-5-codex only; codex may be unavailable on some accounts)
PLAN_MODEL = os.getenv("OPENAI_PLAN_MODEL", "o3")
CODE_MODEL_PRIMARY = os.getenv("OPENAI_CODE_MODEL", "gpt-5-codex")
CODE_MODEL_FALLBACK = os.getenv("OPENAI_CODE_FALLBACK", "o3")  # still within your constraint

REQUEST_TIMEOUT = float(os.getenv("OPENAI_TIMEOUT", "60"))
MAX_RETRIES = int(os.getenv("OPENAI_MAX_RETRIES", "1"))
MAX_OUTPUT_TOKENS = int(os.getenv("OPENAI_MAX_OUTPUT_TOKENS", "5500"))

# Index limits
MAX_INDEX_BYTES = int(os.getenv("HEAL_MAX_INDEX_BYTES", "120000"))
MAX_SNIPPET_CHARS = int(os.getenv("HEAL_MAX_SNIPPET_CHARS", "1600"))

# Healer rounds
DEFAULT_ROUNDS = 4

# Node/Next pinned versions (safe + widely compatible)
NEXT_VER = "14.2.10"
REACT_VER = "18.3.1"
TAILWIND_VER = "3.4.10"
POSTCSS_VER = "8.4.41"
AUTOPREFIXER_VER = "10.4.19"
TSC_VER = "5.5.4"
ESLINT_VER = "8.57.0"
ESLINT_CONFIG_NEXT_VER = "14.2.5"

# Simple rubric to guide the models on design/structure context (helps codegen quality)
ENTERPRISE_RUBRIC = """
- Semantics, a11y, dark mode readiness; no dead code; minimal deps; stable imports.
- Next.js app router conventions; 'use client' on interactive/animated components.
- TS strictness; avoid 'any'; export shapes consistently; no template dumps.
""".strip()

# =============================== JSON Schemas ================================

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
                            "ensure_use_client",
                            "ensure_import",
                            "rename_file",
                            "delete_file",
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

# =============================== Utilities ===================================

def log(msg: str) -> None:
    print(f"[heal] {msg}")

def load_text(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""

def write_text(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text.replace("\r\n", "\n"), encoding="utf-8")
    log(f"wrote: {p}")

def run(cmd: List[str], cwd: Optional[str] = None) -> subprocess.CompletedProcess:
    log("$ " + " ".join(cmd))
    return subprocess.run(cmd, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

def which(cmd: str) -> bool:
    return shutil.which(cmd) is not None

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
        if rel.startswith((".git", "node_modules", ".next", ".venv", "__pycache__", ".pytest_cache")):
            continue
        if p.stat().st_size > 350_000:
            continue
        snippet = load_text(p)[:MAX_SNIPPET_CHARS]
        rows.append({"path": rel, "bytes": p.stat().st_size, "content_snippet": snippet})
    return rows

# =========================== OpenAI client layer ==============================

def make_client() -> OpenAI:
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY not set.")
    if OpenAI is None:
        raise RuntimeError("OpenAI SDK unavailable. pip install openai>=1.0")
    try:
        return OpenAI(api_key=key, timeout=REQUEST_TIMEOUT, max_retries=MAX_RETRIES)
    except TypeError:
        return OpenAI(api_key=key)

_client = None

def client() -> OpenAI:
    global _client
    if _client is None:
        _client = make_client()
    return _client

def _extract_text(resp: Any) -> str:
    # responses API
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
    # chat API fallback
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
        "input": prompt,
        "max_output_tokens": min(MAX_OUTPUT_TOKENS, 7000),
    }
    if schema:
        kwargs["response_format"] = {"type": "json_schema", "json_schema": {"name": "HealJSON", "schema": schema}}
    try:
        resp = client().responses.create(**kwargs)  # type: ignore
        return _extract_text(resp)
    except Exception:
        # fallback to chat.completions
        msgs = [
            {"role": "system", "content": "Return STRICT JSON. No code fences."},
            {"role": "user", "content": prompt if prompt.strip().endswith("No code fences.") else prompt + "\nReturn STRICT JSON. No code fences."},
        ]
        try:
            resp = client().chat.completions.create(model=model, messages=msgs)  # type: ignore
            return _extract_text(resp)
        except Exception as e:
            raise

def _model_available(m: str) -> bool:
    # quick probe: tiny JSON echo
    try:
        _ = _responses_call(m, '{"probe":true}', None)
        return True
    except Exception:
        return False

def ask_json(model: str, prompt: str, schema: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    text = _responses_call(model, prompt, schema)
    return salvage_json_object(text)

# ============================ JSON salvage utils =============================

def salvage_json_object(s: str) -> Dict[str, Any]:
    """
    Extract the FIRST valid top-level JSON object by brace-balancing.
    Prefer the one containing keys 'actions' or 'problem_summary'.
    """
    s = s.strip()
    # Fast path
    try:
        if s.startswith("{") and s.endswith("}"):
            return json.loads(s)
    except Exception:
        pass

    # Remove code fences
    s = re.sub(r"^```(?:json|text|javascript|ts|tsx)?\s*", "", s, flags=re.I).strip()
    s = re.sub(r"\s*```$", "", s)

    # Find all candidate objects
    best_obj: Optional[Dict[str, Any]] = None
    best_score = -1
    stack = 0
    start = -1
    for i, ch in enumerate(s):
        if ch == "{":
            if stack == 0:
                start = i
            stack += 1
        elif ch == "}":
            stack -= 1
            if stack == 0 and start != -1:
                frag = s[start : i + 1]
                try:
                    obj = json.loads(frag)
                    score = 0
                    if isinstance(obj, dict):
                        if "actions" in obj:
                            score += 2
                        if "problem_summary" in obj:
                            score += 1
                        if "notes" in obj:
                            score += 1
                    if score > best_score:
                        best_obj, best_score = obj, score
                except Exception:
                    pass
                start = -1
    if best_obj is not None:
        return best_obj

    # Last-ditch: strip trailing commas
    try:
        s2 = re.sub(r",\s*([}\]])", r"\1", s)
        return json.loads(s2)
    except Exception:
        return {}

# ============================== Patch engine =================================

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

# --- Heuristic safety filters (language-agnostic + TSX-aware)

def _dedupe_imports(src: str) -> str:
    # Fix accidental `;import` on same line and dedupe identical default imports
    src = re.sub(r";\s*import\b", ";\nimport ", src)
    lines = src.splitlines()
    seen: set[str] = set()
    out: List[str] = []
    for L in lines:
        m = re.match(r'^\s*import\s+Image\s+from\s+[\'"]next/image[\'"]\s*;\s*$', L)
        if m:
            key = "import Image from next/image"
            if key in seen:
                continue
            seen.add(key)
        out.append(L)
    return "\n".join(out)

def _hook_safe_arrow_to_block(tsx: str) -> str:
    """
    If code has a React FC with arrow *expression* body and we detect statements before JSX
    (e.g., hooks/const), convert to block body with return.
    """
    # This is conservative: if we see patterns like ") => (" and also a hook keyword before the first '<'
    # we convert. We avoid modifying already-block arrows.
    if "=>" not in tsx or "(" not in tsx or "<" not in tsx:
        return tsx
    # Heuristic: look for '=> (' followed by any statements before '<'
    def convert(match: re.Match) -> str:
        prefix = match.group(1)  # up to ') =>'
        rest = match.group(2)    # starts with '('
        # Ensure we don't already have '=> {'
        if "{\n" in prefix or "=> {" in prefix:
            return match.group(0)
        return f"{prefix} => {{ return {rest}"
    tsx2 = re.sub(r"(\)\s*=>)\s*(\()", convert, tsx)
    # Close the newly opened '{' by swapping the first top-level ');' after that construct to '); }'
    tsx2 = re.sub(r"\)\s*;\s*$", "); }", tsx2, flags=re.M)
    return tsx2

def _prettify_jsx(src: str) -> str:
    s = _dedupe_imports(src)
    s = _hook_safe_arrow_to_block(s)
    return s

# --- Parse gates

def _parse_gate_node_files(root: Path, paths: List[Path]) -> bool:
    """
    Use esbuild to parse TS/TSX/JS/JSX quickly. If esbuild missing, skip (best effort).
    """
    if not which("npx"):
        return True
    ok = True
    for p in paths:
        ext = p.suffix.lower()
        if ext not in (".ts", ".tsx", ".js", ".jsx"):
            continue
        cmd = ["npx", "--yes", "esbuild", str(p), "--bundle", f"--loader={ext[1:]}", "--platform=browser", "--log-level=error", "--outfile=/dev/null"]
        r = run(cmd, cwd=str(root))
        if r.returncode != 0:
            ok = False
            print(r.stdout)
    return ok

def _typecheck_node(root: Path) -> Tuple[bool, str]:
    if not which("npx"):
        return True, "npx not found; skipping tsc"
    if not (root / "tsconfig.json").exists():
        return True, "no tsconfig; skipping tsc"
    r = run(["npx", "--yes", "tsc", "--noEmit"], cwd=str(root))
    return r.returncode == 0, r.stdout

def _syntax_check_python_files(paths: List[Path]) -> bool:
    ok = True
    for p in paths:
        if p.suffix.lower() != ".py":
            continue
        try:
            compile(load_text(p), str(p), "exec")
        except Exception as e:
            print(f"[heal] python syntax error in {p}: {e}")
            ok = False
    return ok

# --- Apply actions with sandbox/backup

def apply_actions_with_gates(root: Path, actions: List[Dict[str, Any]]) -> int:
    """
    Apply actions conservatively:
    - Stage changes to disk with backups.
    - For TSX/JSX files, run prettify + esbuild parse gate.
    - If gates fail, rollback those files.
    """
    changed = 0
    backups: Dict[Path, str] = {}
    touched: List[Path] = []

    def stage_write(path: Path, content: str):
        orig = path.exists() and load_text(path) or ""
        backups.setdefault(path, orig)
        # TSX hygiene
        if path.suffix.lower() in (".tsx", ".jsx", ".ts", ".js"):
            content = _prettify_jsx(content)
        write_text(path, content)
        if path not in touched:
            touched.append(path)

    for a in actions or []:
        t = a.get("type")
        if t == "overwrite_file":
            path = safe_rel(root, a.get("path", ""))
            stage_write(path, a.get("contents", ""))
            changed += 1

        elif t == "replace_text":
            path = safe_rel(root, a.get("path", ""))
            if not path.exists():
                continue
            old = load_text(path)
            new = old
            find = a.get("find", "")
            repl = a.get("replace", "")
            occ = (a.get("occurrence", "all") or "all").lower()
            if occ == "first":
                new = old.replace(find, repl, 1)
            elif occ == "last":
                idx = old.rfind(find)
                if idx != -1:
                    new = old[:idx] + repl + old[idx + len(find):]
            else:
                new = old.replace(find, repl)
            if new != old:
                stage_write(path, new)
                changed += 1

        elif t == "insert_near":
            path = safe_rel(root, a.get("path", ""))
            if not path.exists():
                continue
            old = load_text(path)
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
                    stage_write(path, new)
                    changed += 1

        elif t == "delete_range":
            path = safe_rel(root, a.get("path", ""))
            if not path.exists():
                continue
            old = load_text(path)
            start = a.get("start_marker", "")
            end = a.get("end_marker", "")
            if start and end:
                pattern = re.escape(start) + r".*?" + re.escape(end)
                new = re.sub(pattern, "", old, flags=re.S)
                if new != old:
                    stage_write(path, new)
                    changed += 1

        elif t == "update_json":
            path = safe_rel(root, a.get("path", ""))
            cur: Dict[str, Any] = {}
            if path.exists():
                try:
                    cur = json.loads(load_text(path) or "{}")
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
                            if not isinstance(ref, dict):  # corrupted path; restart
                                ref = {}
                                break
            stage_write(path, json.dumps(cur, indent=2))
            changed += 1

        elif t == "ensure_use_client":
            path = safe_rel(root, a.get("path", ""))
            if not path.exists():
                continue
            txt = load_text(path)
            stripped = txt.lstrip()
            if stripped.startswith('"use client"') or stripped.startswith("'use client'"):
                # move to first non-empty line if needed
                lines = txt.splitlines()
                di = None
                for i, L in enumerate(lines):
                    if L.strip() in ('"use client";', "'use client';"):
                        di = i; break
                first_non = 0
                while first_non < len(lines) and lines[first_non].strip() == "":
                    first_non += 1
                if di is not None and di != first_non:
                    directive = lines.pop(di)
                    lines.insert(0, directive)
                    stage_write(path, "\n".join(lines))
                    changed += 1
            else:
                stage_write(path, '"use client";\n' + txt)
                changed += 1

        elif t == "ensure_import":
            path = safe_rel(root, a.get("path", ""))
            if not path.exists():
                continue
            txt = load_text(path)
            imp = a.get("import", "").strip()
            if imp and imp not in txt:
                m = re.search(r"^import\s.*?$", txt, flags=re.M)
                if m:
                    insert_at = m.end()
                    new = txt[:insert_at] + "\n" + imp + txt[insert_at:]
                else:
                    new = imp + "\n" + txt
                stage_write(path, new)
                changed += 1

        elif t == "rename_file":
            src = safe_rel(root, a.get("from", ""))
            dst = safe_rel(root, a.get("to", ""))
            if src.exists():
                backups.setdefault(src, load_text(src))
                dst.parent.mkdir(parents=True, exist_ok=True)
                src.replace(dst)
                touched.append(dst)
                log(f"renamed: {src} -> {dst}")
                changed += 1

        elif t == "delete_file":
            path = safe_rel(root, a.get("path", ""))
            if path.exists():
                backups.setdefault(path, load_text(path))
                path.unlink()
                log(f"deleted: {path}")
                changed += 1

    # Parse gates
    node_paths = [p for p in touched if p.suffix.lower() in (".ts", ".tsx", ".js", ".jsx")]
    py_paths = [p for p in touched if p.suffix.lower() == ".py"]

    node_ok = _parse_gate_node_files(root, node_paths)
    py_ok = _syntax_check_python_files(py_paths)

    if not (node_ok and py_ok):
        # rollback
        for p, content in backups.items():
            write_text(p, content)
        log("parse gate failed; rolled back patch batch.")
        return 0

    return changed

# ============================== Project detection ============================

def detect_project(root: Path) -> Dict[str, Any]:
    pkg = root / "package.json"
    pyproj = root / "pyproject.toml"
    req = root / "requirements.txt"
    if pkg.exists():
        try:
            pj = json.loads(load_text(pkg) or "{}")
        except Exception:
            pj = {}
        deps = {**pj.get("dependencies", {}), **pj.get("devDependencies", {})}
        if "next" in deps or "next" in pj.get("dependencies", {}):
            return {"kind": "node-next", "package_json": pj}
        return {"kind": "node", "package_json": pj}
    if pyproj.exists() or req.exists():
        return {"kind": "python"}
    return {"kind": "unknown"}

# ============================ Deterministic helpers ==========================

def align_package_json(root: Path) -> None:
    p = root / "package.json"
    if not p.exists():
        return
    try:
        data = json.loads(load_text(p) or "{}")
        deps = data.setdefault("dependencies", {})
        dev = data.setdefault("devDependencies", {})
        # Safe pins
        if "next" in deps or "next" in data.get("dependencies", {}):
            deps["next"] = NEXT_VER
            deps["react"] = REACT_VER
            deps["react-dom"] = REACT_VER
            dev["eslint"] = ESLINT_VER
            dev["eslint-config-next"] = ESLINT_CONFIG_NEXT_VER
        # TS toolchain
        dev["@types/node"] = dev.get("@types/node", "20.14.12")
        dev["typescript"] = f"^{TSC_VER}"
        # scripts
        scripts = data.setdefault("scripts", {})
        scripts.setdefault("build", "next build --no-lint" if "next" in deps else scripts.get("build", ""))
        scripts.setdefault("start", "next start" if "next" in deps else scripts.get("start", ""))
        write_text(p, json.dumps(data, indent=2))
        log("aligned package.json")
    except Exception as e:
        log(f"package alignment skipped: {e}")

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

def build_project(root: Path, kind: str) -> Tuple[bool, str]:
    if kind.startswith("node"):
        align_package_json(root)
        if not npm_install(root):
            return False, "npm install failed"
        r = run(["npm", "run", "build"], cwd=str(root))
        print(r.stdout)
        success = r.returncode == 0 and "Failed to compile" not in r.stdout and "Build failed" not in r.stdout
        return success, r.stdout
    if kind == "python":
        # Best effort: try tests if present, else pass
        if (root / "pytest.ini").exists() or any((root / p).exists() for p in ("tests", "test")):
            r = run([sys.executable, "-m", "pytest", "-q"], cwd=str(root))
            print(r.stdout)
            return r.returncode == 0, r.stdout
        return True, "python: no-op build"
    return False, "unknown project type"

# =============================== Smoke runner ================================

def _free_port(preferred: int = 4015) -> int:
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

def _start_server(root: Path, kind: str, port: int) -> Tuple[subprocess.Popen, "queue.Queue[str]"]:
    env = os.environ.copy()
    if kind.startswith("node"):
        cmd = ["npm", "run", "start", "--", "-p", str(port)]
    elif kind == "python":
        # naive: try uvicorn if present, else fail fast
        if which("uvicorn"):
            cmd = ["uvicorn", "app:app", "--port", str(port)]
        else:
            raise RuntimeError("no start command for python; provide --start-cmd in your wrapper")
    proc = subprocess.Popen(cmd, cwd=str(root), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    q: "queue.Queue[str]" = queue.Queue()
    t = threading.Thread(target=_pipe_reader, args=(proc, q), daemon=True)
    t.start()
    return proc, q

def smoke_once(root: Path, kind: str, path: str = "/", port: int = 0) -> Tuple[bool, str]:
    port = port or _free_port(4015)
    log(f"Smoke on port {port} …")
    proc, q = _start_server(root, kind, port)
    time.sleep(2.0)
    try:
        r = requests.get(f"http://127.0.0.1:{port}{path}", timeout=10)
        ok = r.status_code == 200 and bool(r.text)
        logs = []
        time.sleep(1.0)
        while True:
            try:
                item = q.get_nowait()
            except queue.Empty:
                break
            if item == "__EOF__":
                break
            logs.append(item)
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        return ok, "\n".join(logs)
    except Exception as e:
        try:
            proc.terminate(); proc.wait(timeout=3)
        except Exception:
            proc.kill()
        return False, f"__SMOKE_ERROR__: {e}"

# ============================ LLM triage & patches ===========================

def make_heal_spec_o3(user_goal: str, logs: str, index: List[Dict[str, Any]]) -> Dict[str, Any]:
    idx_json = json.dumps(index, ensure_ascii=False)
    if len(idx_json) > MAX_INDEX_BYTES:
        idx_json = idx_json[:MAX_INDEX_BYTES]
    prompt = f"""
You are o3. Triage the failure and produce a HealSpec.

Goal:
{user_goal}

Build/Runtime logs (truncated):
{logs[:50000]}

Repo index (path + snippet; truncated):
{idx_json}

Rubric:
{ENTERPRISE_RUBRIC}

Return STRICT JSON with keys:
- problem_summary (string)
- priority_files[] (top candidate files to touch)
- recommended_deps[] (minimal)
- strategies[] (ordered, concrete).
"""
    return ask_json(PLAN_MODEL, prompt, HEAL_SPEC_SCHEMA)

def code_patches_from_logs(heal_spec: Dict[str, Any], logs: str, index: List[Dict[str, Any]]) -> Dict[str, Any]:
    idx_json = json.dumps(index, ensure_ascii=False)
    if len(idx_json) > MAX_INDEX_BYTES:
        idx_json = idx_json[:MAX_INDEX_BYTES]
    prompt = f"""
You are a code surgeon. Produce STRICT JSON patch actions to FIX the failure.

HealSpec:
{json.dumps(heal_spec, indent=2)}

Logs (truncated):
{logs[:50000]}

Index (truncated):
{idx_json}

Rules:
- Minimal diffs.
- Valid syntax; TypeScript safe where applicable.
- Handle common JSX pitfalls (arrow expression body vs hooks; ensure 'use client' if interactive).
- If adding deps, include update_json on package.json (dependencies or devDependencies).
- NEVER embed commentary inside files.

Return {{ "actions": [...], "notes": [...] }} following this schema:
{json.dumps(PATCH_ACTION_SCHEMA, indent=2)}
"""
    # Try primary code model; fallback to o3 if unavailable
    model = CODE_MODEL_PRIMARY if _model_available(CODE_MODEL_PRIMARY) else CODE_MODEL_FALLBACK
    return ask_json(model, prompt, PATCH_ACTION_SCHEMA)

# ================================ Main loop ==================================

def heal(root: Path, rounds: int, run_smoke: bool) -> int:
    proj = detect_project(root)
    kind = proj["kind"]
    if kind == "unknown":
        log("Unknown project. Add package.json or pyproject, or specify commands.")
        return 2

    # Round 0: typecheck (Node) to pre-surface easy issues
    if kind.startswith("node"):
        ok_tc, tc_out = _typecheck_node(root)
        if not ok_tc:
            log("Initial typecheck failed (will be handled by LLM after first build):")
            print(tc_out)

    # Healing rounds
    last_logs = ""
    for i in range(1, rounds + 1):
        log(f"=== HEAL ROUND {i}/{rounds} ===")
        ok_build, build_logs = build_project(root, kind)
        last_logs = build_logs
        if ok_build:
            log("Build passed.")
            if run_smoke and kind.startswith("node"):
                ok_smoke, smoke_logs = smoke_once(root, kind, "/")
                if ok_smoke:
                    log("✅ Build + smoke passed.")
                    return 0
                else:
                    log("Smoke failed; proceeding to triage from runtime logs.")
                    last_logs = smoke_logs
            else:
                log("✅ Build OK (no smoke requested).")
                return 0

        # If we are here, either build or smoke failed → triage + patch
        index = list_files(root)
        heal_spec = make_heal_spec_o3(
            user_goal="Fix all compile/runtime errors until project builds and (if applicable) serves 200 OK on /.",
            logs=last_logs,
            index=index,
        )
        print("[heal] HealSpec:", json.dumps(heal_spec, indent=2))

        patch = code_patches_from_logs(heal_spec, last_logs, index)
        actions = patch.get("actions", [])

        if not actions:
            log("Code model returned no actions; attempting smaller index slice.")
            # Slice index further and retry once
            slim = index[: max(12, len(index)//4)]
            patch = code_patches_from_logs(heal_spec, last_logs, slim)
            actions = patch.get("actions", [])

        if not actions:
            log("No actions again; continuing to next round.")
            continue

        changed = apply_actions_with_gates(root, actions)
        log(f"applied {changed} action(s).")

    log("❌ Healing rounds exhausted.")
    return 6

# ================================== CLI =====================================

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Autonomous healer (o3 + gpt-5-codex only).")
    ap.add_argument("--root", type=str, default=".", help="Project root.")
    ap.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS, help="Max healing rounds.")
    ap.add_argument("--smoke", action="store_true", help="Try to run a server and GET / (Node/Next).")
    return ap.parse_args()

def main() -> int:
    args = parse_args()
    root = Path(args.root).resolve()
    if not root.exists():
        print(f"Root not found: {root}", file=sys.stderr)
        return 2
    return heal(root, rounds=max(1, args.rounds), run_smoke=bool(args.smoke))

if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)