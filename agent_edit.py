#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
agent_edit.py — AI-first editor for an existing Next.js + TS + Tailwind site.

What this agent does
--------------------
1) Reads your edit prompt (CLI or interactive).
2) Gathers a lightweight index of your project (paths + small snippets).
3) Uses a planning model (o3 by default) to produce an EditSpec: goals, constraints,
   quality rubric, and a terse plan of record.
4) Sends the EditSpec + file index to a codegen model (gpt-5-codex by default) to produce
   STRICT JSON patch actions (no hard-coded templates).
5) Applies patches safely, with dry-run support.
6) Optionally installs deps, builds, and on failures asks the codegen model for fix patches.
7) (Optional) Smoke-runs the production server and tries deterministic repairs.

Environment
-----------
export OPENAI_API_KEY=...
export OPENAI_PLAN_MODEL=o3
export OPENAI_CODE_MODEL=gpt-5-codex

Usage
-----
python3 agent_edit.py --root ./project_root --prompt "Your changes..." --build --smoke
python3 agent_edit.py --root . --prompt-file edits.md --dry-run
python3 agent_edit.py  # will interactively ask for --root and --prompt

Notes
-----
• AI-first: no canned templates. The planning step (o3) creates a single source of truth spec.
• Patches are minimal: overwrite file, replace text, insert near anchor, update JSON, etc.
• Strict JSON coercion & salvage parsing to reduce LLM formatting drift.
"""

import argparse
import base64
import json
import os
import queue
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import requests
from dotenv import load_dotenv

# OpenAI new-style SDK
try:
    from openai import OpenAI  # type: ignore
except Exception:
    OpenAI = None  # type: ignore


# -------------------- Defaults & constants --------------------
NEXT_VER = "14.2.10"
REACT_VER = "18.3.1"
TAILWIND_VER = "3.4.10"
POSTCSS_VER = "8.4.41"
AUTOPREFIXER_VER = "10.4.19"
FRAMER_VER = "11.2.6"
ZOD_VER = "3.23.8"
LUCIDE_VER = "0.441.0"
TW_ANIMATE_VER = "1.0.7"

TSC_VER = "5.5.4"
ESLINT_VER = "8.57.0"
ESLINT_CONFIG_NEXT_VER = "14.2.5"
PLAYWRIGHT_VER = "1.47.2"
VITEST_VER = "2.0.5"
TYPES_NODE_VER = "20.14.12"
TYPES_REACT_VER = "18.3.3"
TYPES_REACT_DOM_VER = "18.3.0"

MAX_INDEX_BYTES = 120_000
MAX_FILE_SNIPPET = 4000

# Enterprise UI rubric (summarized, used in planning prompt)
ENTERPRISE_UI_RUBRIC = """
- Home sections: sticky header + mega hero (badge, H1/H2, 2 CTAs), trust logos, 6-feature grid (lucide-react),
  "How it works" steps, pricing (3 tiers), testimonials, FAQ, contact form, footer with nav + social.
- Polish: max-w-screen-xl, generous spacing (py-24), text scale (h1 text-5xl md:text-6xl), rounded-2xl, soft shadows, subtle gradients.
- Motion: tasteful framer-motion, reduced-motion safe.
- Dark mode ready, accessible (semantic landmarks, focus-visible rings).
- Testability: data-testid on sections.
- Performance: next/image, avoid bloat.
"""

# Patch Action schema (what gpt-5-codex must output)
PATCH_ACTION_SCHEMA = {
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
                                "path": {"type": "string"},  # dot.path.syntax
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

# Edit Spec schema (o3 planning)
EDIT_SPEC_SCHEMA = {
    "type": "object",
    "required": ["objectives", "acceptance", "style_prefs"],
    "properties": {
        "objectives": {"type": "array", "items": {"type": "string"}},
        "acceptance": {
            "type": "object",
            "properties": {
                "must_build": {"type": "boolean"},
                "smoke_sections": {"type": "array", "items": {"type": "string"}},
                "lighthouse_hint": {"type": "string"},
            },
        },
        "style_prefs": {
            "type": "object",
            "properties": {
                "tone": {"type": "string"},
                "palette": {"type": "string"},
                "motion": {"type": "string"},
                "a11y": {"type": "string"},
            },
        },
        "notes": {"type": "array", "items": {"type": "string"}},
    },
}


# -------------------- Utility helpers --------------------
def load_text(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""


def write_text(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text.replace("\r\n", "\n"), encoding="utf-8")
    print(f"[edit] wrote: {p}")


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
        if rel.startswith("node_modules") or rel.startswith(".next"):
            continue
        if p.stat().st_size > 250_000:
            continue
        rows.append(
            {
                "path": rel,
                "bytes": p.stat().st_size,
                "content_snippet": load_text(p)[:MAX_FILE_SNIPPET],
            }
        )
    return rows


def coerce_json(s: str) -> Dict[str, Any]:
    s = s.strip()
    s = re.sub(r"^```(?:json|text|.*?)\s*", "", s, flags=re.I)
    s = re.sub(r"\s*```$", "", s)
    start, end = s.find("{"), s.rfind("}")
    if start != -1 and end != -1:
        s = s[start : end + 1]
    try:
        return json.loads(s or "{}")
    except Exception:
        s2 = re.sub(r",\s*([}\]])", r"\1", s)
        return json.loads(s2 or "{}")


def which(cmd: str) -> bool:
    return shutil.which(cmd) is not None


def run(cmd: List[str], cwd: Optional[str] = None) -> subprocess.CompletedProcess:
    print(f"[edit] $ {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def npm_install_strategies(root: Path) -> Tuple[bool, str]:
    for args in [
        ["npm", "install", "--no-audit", "--no-fund"],
        ["npm", "install", "--no-audit", "--no-fund", "--legacy-peer-deps"],
        ["npm", "install", "--no-audit", "--no-fund", "--force"],
    ]:
        r = run(args, cwd=str(root))
        print(r.stdout)
        if r.returncode == 0 and "ERR!" not in r.stdout:
            return True, " ".join(args)
    return False, "npm install (all strategies failed)"


# -------------------- OpenAI plumbing --------------------
load_dotenv()
API_KEY = os.getenv("OPENAI_API_KEY")
if not API_KEY:
    raise RuntimeError("OPENAI_API_KEY not set.")

if OpenAI is None:
    raise RuntimeError("OpenAI SDK not available. `pip install openai` (>=1.0).")

client = OpenAI(api_key=API_KEY)

PLAN_MODELS = [os.getenv("OPENAI_PLAN_MODEL", "o3"), "gpt-5", "gpt-4o", "gpt-4o-mini"]
CODE_MODELS = [os.getenv("OPENAI_CODE_MODEL", "gpt-5-codex"), "gpt-5", "gpt-4o", "gpt-4o-mini"]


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
    kwargs: Dict[str, Any] = {"model": model, "input": prompt}
    try:
        if response_format is not None:
            kwargs["response_format"] = response_format
        kwargs["max_output_tokens"] = max_output_tokens
        resp = client.responses.create(**kwargs)  # type: ignore
        return _extract_text(resp)
    except TypeError:
        try:
            resp = client.responses.create(model=model, input=prompt)  # type: ignore
            return _extract_text(resp)
        except Exception:
            return _chat_call(model, prompt, json_mode=False)


def _chat_call(model: str, prompt: str, json_mode: bool) -> str:
    msgs = [
        {"role": "system", "content": "You are an expert senior full-stack engineer. Always return STRICT JSON."},
        {"role": "user", "content": prompt if prompt.strip().lower().endswith("json.") else (prompt.strip() + "\nReturn STRICT JSON only. No code fences.")},
    ]
    try:
        kwargs: Dict[str, Any] = {"model": model, "messages": msgs}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        resp = client.chat.completions.create(**kwargs)  # type: ignore
        return resp.choices[0].message.content or ""
    except TypeError:
        resp = client.chat.completions.create(model=model, messages=msgs)  # type: ignore
        return resp.choices[0].message.content or ""


def _try_models(prompt: str, response_format: Optional[Dict[str, Any]], candidates: List[str], max_output_tokens: int = 6000) -> str:
    last = None
    for m in candidates:
        try:
            print(f"[edit] using model '{m}'")
            if hasattr(client, "responses"):
                return _responses_call(m, prompt, response_format, max_output_tokens)
            return _chat_call(m, prompt, json_mode=bool(response_format))
        except Exception as e:
            last = e
            print(f"[edit] model '{m}' failed ({e.__class__.__name__}); trying next…")
    raise RuntimeError(f"All models failed. Last error: {last}")


def ask_json(prompt: str, schema: Optional[Dict[str, Any]], prefer: List[str], max_tokens: int = 6000) -> Dict[str, Any]:
    if "Return STRICT JSON" not in prompt:
        prompt = prompt.rstrip() + "\nReturn STRICT JSON only. No code fences."
    rf = {"type": "json_schema", "json_schema": {"name": "EditJSON", "schema": schema}} if schema else {"type": "json_object"}

    try:
        text = _try_models(prompt, rf, prefer, max_output_tokens=max_tokens)
    except Exception:
        text = _try_models(prompt, None, prefer, max_output_tokens=max_tokens)

    # If non-JSON-ish, try again with code models
    if "{" not in text or "}" not in text:
        strict = prompt + "\nRespond with ONLY one JSON object."
        try:
            text = _try_models(strict, {"type": "json_object"}, CODE_MODELS, max_output_tokens=max_tokens)
        except Exception:
            text = _try_models(strict, None, CODE_MODELS, max_output_tokens=max_tokens)

    return coerce_json(text)


# -------------------- Planning & patch generation --------------------
def make_edit_spec(user_prompt: str, file_index: List[Dict[str, Any]]) -> Dict[str, Any]:
    idx_json = json.dumps(file_index[:200], ensure_ascii=False)
    if len(idx_json) > MAX_INDEX_BYTES:
        slim = []
        total = 0
        for row in file_index:
            row2 = dict(row)
            row2["content_snippet"] = (row2.get("content_snippet") or "")[:600]
            slim.append(row2)
            total = len(json.dumps(slim, ensure_ascii=False))
            if total > MAX_INDEX_BYTES:
                break
        idx_json = json.dumps(slim, ensure_ascii=False)

    prompt = f"""
You are a product/UX/eng triad in one ("AI-first" editor). Produce an EditSpec for a Next.js + TS + Tailwind project.

User request (free-form):
{user_prompt}

Constraints & context:
- The site is already built. We must EDIT, not rebuild from a template.
- Prefer minimal, targeted diffs. Avoid dead code and bloat.
- Keep enterprise UX rubric in mind:
{ENTERPRISE_UI_RUBRIC}
- Respect TypeScript. Avoid introducing untyped any when possible.
- Avoid adding dependencies unless truly needed. If needed, list them in acceptance.

Project file index (truncated; path + first snippet):
{idx_json}

Return JSON with keys: objectives[], acceptance{{must_build, smoke_sections[], lighthouse_hint}}, style_prefs{{tone,palette,motion,a11y}}, notes[].
"""
    return ask_json(prompt, EDIT_SPEC_SCHEMA, PLAN_MODELS, max_tokens=1800)


def generate_patch_actions(edit_spec: Dict[str, Any], file_index: List[Dict[str, Any]]) -> Dict[str, Any]:
    idx = json.dumps(file_index, ensure_ascii=False)
    if len(idx) > MAX_INDEX_BYTES:
        idx = idx[:MAX_INDEX_BYTES]

    prompt = f"""
You are gpt-5-codex: produce STRICT JSON patch actions to edit an existing Next.js + TS + Tailwind repo.

EditSpec (single source of truth):
{json.dumps(edit_spec, indent=2)}

Repo index (paths + snippet; truncated):
{idx}

Rules:
- Output actions that are minimal but sufficient.
- Prefer "replace_text" or "insert_near" for small edits; "overwrite_file" only when necessary.
- For JSON, use "update_json" with json_ops using dot.path syntax (e.g., dependencies.tailwindcss).
- Keep imports valid; if a component uses interactivity or framer-motion, include an "ensure_use_client" action.
- Never write commentary inside files.
- Do not invent non-existent binary files; if creating images, skip.
- If adding deps, include an "update_json" into package.json and mention in notes.

Action types:
- overwrite_file: {{type, path, contents}}
- replace_text: {{type, path, find, replace, occurrence: "first"|"last"|"all"}}
- insert_near: {{type, path, anchor, position: "before"|"after"|"replace", insert}}
- delete_range: {{type, path, start_marker, end_marker}}
- update_json: {{type, path, json_ops: [{{op: "set"|"delete"|"merge", path: "a.b.c", value: ...}}]}}
- ensure_use_client: {{type, path}}  # ensure 'use client' is first non-empty line
- ensure_import: {{type, path, import}} # ensure the exact import line exists once
- rename_file: {{type, from, to}}
- delete_file: {{type, path}}

Return STRICT JSON with: {{ "actions": [...], "notes": [...] }}.
"""
    return ask_json(prompt, PATCH_ACTION_SCHEMA, CODE_MODELS, max_tokens=7000)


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


def apply_actions(root: Path, actions: List[Dict[str, Any]], dry_run: bool = False) -> List[str]:
    changes: List[str] = []
    for a in actions or []:
        t = a.get("type")
        if t == "overwrite_file":
            path = safe_rel(root, a.get("path", ""))
            if not path:
                continue
            if dry_run:
                changes.append(f"overwrite_file -> {path}")
                continue
            write_text(path, a.get("contents", ""))

        elif t == "replace_text":
            path = safe_rel(root, a.get("path", ""))
            if not path.exists():
                continue
            old = load_text(path)
            find = a.get("find", "")
            repl = a.get("replace", "")
            occ = (a.get("occurrence", "all") or "all").lower()
            new = old
            if occ == "first":
                new = old.replace(find, repl, 1)
            elif occ == "last":
                idx = old.rfind(find)
                if idx != -1:
                    new = old[:idx] + repl + old[idx + len(find) :]
            else:
                new = old.replace(find, repl)
            if new != old:
                if dry_run:
                    changes.append(f"replace_text -> {path}")
                else:
                    write_text(path, new)

        elif t == "insert_near":
            path = safe_rel(root, a.get("path", ""))
            if not path.exists():
                continue
            old = load_text(path)
            anchor = a.get("anchor", "")
            pos = (a.get("position", "after") or "after").lower()
            insert = a.get("insert", "")
            if anchor and anchor in old:
                if pos == "before":
                    new = old.replace(anchor, insert + anchor, 1)
                elif pos == "replace":
                    new = old.replace(anchor, insert, 1)
                else:
                    new = old.replace(anchor, anchor + insert, 1)
                if new != old:
                    if dry_run:
                        changes.append(f"insert_near -> {path}")
                    else:
                        write_text(path, new)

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
                    if dry_run:
                        changes.append(f"delete_range -> {path}")
                    else:
                        write_text(path, new)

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
                            if not isinstance(ref, dict):
                                ref = {}
                                break
            if dry_run:
                changes.append(f"update_json -> {path}")
            else:
                write_text(path, json.dumps(cur, indent=2))

        elif t == "ensure_use_client":
            path = safe_rel(root, a.get("path", ""))
            if not path.exists():
                continue
            txt = load_text(path)
            stripped = txt.lstrip()
            if stripped.startswith('"use client"') or stripped.startswith("'use client'"):
                lines = txt.splitlines()
                dir_idx = None
                for i, L in enumerate(lines):
                    if L.strip() in ('"use client";', "'use client';"):
                        dir_idx = i
                        break
                first_non_blank = 0
                while first_non_blank < len(lines) and lines[first_non_blank].strip() == "":
                    first_non_blank += 1
                if dir_idx is not None and dir_idx != first_non_blank:
                    directive = lines.pop(dir_idx)
                    lines.insert(0, directive)
                    new = "\n".join(lines)
                    if dry_run:
                        changes.append(f"ensure_use_client(move) -> {path}")
                    else:
                        write_text(path, new)
            else:
                new = '"use client";\n' + txt
                if dry_run:
                    changes.append(f"ensure_use_client(add) -> {path}")
                else:
                    write_text(path, new)

        elif t == "ensure_import":
            path = safe_rel(root, a.get("path", ""))
            if not path.exists():
                continue
            txt = load_text(path)
            imp = a.get("import", "").strip()
            if imp and imp not in txt:
                non_blank = re.search(r"\S", txt)
                idx = non_blank.start() if non_blank else 0
                if txt[idx:].startswith('"use client";') or txt[idx:].startswith("'use client';"):
                    nl = txt.find("\n", idx)
                    if nl != -1:
                        new = txt[: nl+1] + imp + "\n" + txt[nl+1:]
                    else:
                        new = txt + "\n" + imp
                else:
                    m = re.search(r"^import\s.*?$", txt, flags=re.M)
                    if m:
                        insert_at = m.end()
                        new = txt[: insert_at] + "\n" + imp + txt[insert_at:]
                    else:
                        new = imp + "\n" + txt
                if dry_run:
                    changes.append(f"ensure_import -> {path}")
                else:
                    write_text(path, new)

        elif t == "rename_file":
            src = safe_rel(root, a.get("from", ""))
            dst = safe_rel(root, a.get("to", ""))
            if dry_run:
                changes.append(f"rename_file {src} -> {dst}")
            else:
                if src.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    src.replace(dst)
                    print(f"[edit] renamed: {src} -> {dst}")

        elif t == "delete_file":
            path = safe_rel(root, a.get("path", ""))
            if dry_run:
                changes.append(f"delete_file -> {path}")
            else:
                if path.exists():
                    path.unlink()
                    print(f"[edit] deleted: {path}")

    return changes


# -------------------- Build & self-heal (optional) --------------------
def align_package_json(root: Path) -> None:
    p = root / "package.json"
    if not p.exists():
        return
    try:
        data = json.loads(load_text(p) or "{}")
        deps = data.setdefault("dependencies", {})
        dev = data.setdefault("devDependencies", {})
        deps["next"] = NEXT_VER
        deps["react"] = REACT_VER
        deps["react-dom"] = REACT_VER
        deps["tailwindcss"] = f"^{TAILWIND_VER}"
        deps["postcss"] = f"^{POSTCSS_VER}"
        deps["autoprefixer"] = f"^{AUTOPREFIXER_VER}"
        deps["@tailwindcss/forms"] = "^0.5.7"
        deps["@tailwindcss/typography"] = "^0.5.10"
        deps["tailwindcss-animate"] = f"^{TW_ANIMATE_VER}"
        deps["zod"] = f"^{ZOD_VER}"
        deps["framer-motion"] = f"^{FRAMER_VER}"
        deps["lucide-react"] = f"^{LUCIDE_VER}"

        dev["typescript"] = f"^{TSC_VER}"
        dev["@types/node"] = f"^{TYPES_NODE_VER}"
        dev["@types/react"] = f"^{TYPES_REACT_VER}"
        dev["@types/react-dom"] = f"^{TYPES_REACT_DOM_VER}"
        dev["eslint"] = ESLINT_VER
        dev["eslint-config-next"] = ESLINT_CONFIG_NEXT_VER
        dev["@typescript-eslint/parser"] = "^7.18.0"
        dev["@typescript-eslint/eslint-plugin"] = "^7.18.0"
        dev["prettier"] = "^3.3.3"
        dev["@playwright/test"] = f"^{PLAYWRIGHT_VER}"
        dev["vitest"] = f"^{VITEST_VER}"

        scripts = data.setdefault("scripts", {})
        scripts.setdefault("dev", "next dev")
        scripts.setdefault("build", "next build --no-lint")
        scripts.setdefault("start", "next start")
        scripts.setdefault("test", "vitest run")

        p.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print("[edit] aligned package.json core deps")
    except Exception as e:
        print(f"[edit] package alignment skipped: {e}")


def build_project(root: Path) -> Tuple[bool, str]:
    align_package_json(root)
    ok, method = npm_install_strategies(root)
    if not ok:
        return False, "npm install failed"
    b = run(["npm", "run", "build"], cwd=str(root))
    print(b.stdout)
    success = b.returncode == 0 and "Failed to compile" not in b.stdout and "Build failed" not in b.stdout
    return success, b.stdout


def get_fix_actions(root: Path, logs: str) -> List[Dict[str, Any]]:
    index = list_files(root)
    prompt = f"""
Our Next.js build failed or ESLint/types crashed. Provide minimal full-file replacements (STRICT JSON).

<<<LOGS>>>
{logs}
<<<END>>>

File index (path + first 4k chars each, truncated):
{json.dumps(index, ensure_ascii=False)[:MAX_INDEX_BYTES]}

Return: {{ "actions": [...], "notes": [...] }} using Patch Action schema (see earlier).
"""
    resp = ask_json(prompt, PATCH_ACTION_SCHEMA, CODE_MODELS, max_tokens=6000)
    actions = resp.get("actions", [])
    if not actions:
        print("[edit] code model returned no fix actions.")
    return actions


def smoke(root: Path, rounds: int = 2) -> bool:
    port = _free_port()
    for i in range(1, rounds + 1):
        print(f"[edit] Smoke run (round {i}) on port {port}…")
        proc, q = _start_server(root, port)
        time.sleep(2.0)
        status, html = _fetch(f"http://127.0.0.1:{port}/", 10)
        time.sleep(1.0)
        logs = _drain(q)
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

        if status == 200 and html:
            print("[edit] Smoke 200 OK.")
            return True

        joined = "\n".join(logs) + "\n" + (html or "")
        if "The \"use client\" directive must be placed before" in joined:
            fixed = False
            for p in (root / "app").rglob("*.tsx"):
                txt = load_text(p)
                if ("from 'framer-motion'" in txt or "from \"framer-motion\"" in txt or "onClick=" in txt or "useState(" in txt) and not txt.lstrip().startswith(('"use client"', "'use client'")):
                    write_text(p, '"use client";\n' + txt)
                    fixed = True
            if fixed:
                print("[edit] Applied 'use client' fix. Rebuilding…")
                ok, logs2 = build_project(root)
                if ok:
                    continue
    return False


# -------------------- CLI --------------------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="AI-first editor for an existing Next.js project.")
    ap.add_argument("--root", type=str, help="Path to the project root (contains package.json).")
    ap.add_argument("--prompt", type=str, help="Edit instructions.")
    ap.add_argument("--prompt-file", type=str, help="File containing the prompt.")
    ap.add_argument("--dry-run", action="store_true", help="Show changes without writing.")
    ap.add_argument("--build", action="store_true", help="Run npm install + build after edits.")
    ap.add_argument("--smoke", action="store_true", help="Run a brief production smoke test after build.")
    return ap.parse_args()


def main() -> int:
    args = parse_args()

    root = Path(args.root or ".").resolve()
    if not (root / "package.json").exists():
        if not args.root:
            root = Path(input("Project root (path with package.json):\n> ").strip()).resolve()
        if not (root / "package.json").exists():
            print("Could not find package.json in provided root.", file=sys.stderr)
            return 2

    if args.prompt_file and not args.prompt:
        try:
            args.prompt = Path(args.prompt_file).read_text(encoding="utf-8")
        except Exception:
            pass
    if not args.prompt:
        args.prompt = input("What would you like to change?\n> ").strip()
    if not args.prompt:
        print("Prompt is required.", file=sys.stderr)
        return 3

    index = list_files(root)
    print(f"[edit] indexed {len(index)} file(s)")

    spec = make_edit_spec(args.prompt, index)
    print("[edit] EditSpec ready.")

    patch = generate_patch_actions(spec, index)
    actions = patch.get("actions", [])
    if not actions:
        print("[edit] No actions produced by model.", file=sys.stderr)
        return 4

    # 4) Apply (or dry-run)
    if args.dry_run:
        changes = apply_actions(root, actions, dry_run=True)
        print("\n[edit] Dry-run summary:")
        for c in changes:
            print(" -", c)
        return 0
    if not args.build:
        changes = apply_actions(root, actions, dry_run=False)

    # 5) Build (optional)
    if args.build:
        from tempfile import TemporaryDirectory
        temp_tmp = TemporaryDirectory()
        temp_dir = Path(temp_tmp.name)
        try:
            shutil.copytree(root, temp_dir, ignore=shutil.ignore_patterns('node_modules', '.next', '.git'), dirs_exist_ok=True)
        except Exception as e:
            print(f"[edit] Warning: could not fully copy project for staging: {e}")

        apply_actions(temp_dir, actions, dry_run=False)
        image_import_actions = []
        for p in temp_dir.rglob("*.tsx"):
            txt = load_text(p)
            if "<Image" in txt and "import Image" not in txt:
                rel = str(p.relative_to(temp_dir))
                image_import_actions.append({"type": "ensure_import", "path": rel, "import": "import Image from 'next/image';"})
        if image_import_actions:
            apply_actions(temp_dir, image_import_actions, dry_run=False)

        ok, logs = build_project(temp_dir)
        fix_actions = []
        attempts = 0
        while not ok and attempts < 3:
            print("[edit] Build failed in staging. Attempting to fix...")
            new_actions = get_fix_actions(temp_dir, logs)
            if not new_actions:
                break
            fix_actions.extend(new_actions)
            apply_actions(temp_dir, new_actions, dry_run=False)
            ok, logs = build_project(temp_dir)
            attempts += 1
        if not ok:
            print("[edit] Build still failing after fixes on staging.", file=sys.stderr)
            return 5

        apply_actions(root, actions, dry_run=False)
        image_import_actions_root = []
        for p in root.rglob("*.tsx"):
            txt = load_text(p)
            if "<Image" in txt and "import Image" not in txt:
                rel = str(p.relative_to(root))
                image_import_actions_root.append({"type": "ensure_import", "path": rel, "import": "import Image from 'next/image';"})
        if image_import_actions_root:
            apply_actions(root, image_import_actions_root, dry_run=False)
        if fix_actions:
            apply_actions(root, fix_actions, dry_run=False)

    # 6) Smoke (optional)
    if args.smoke:
        if not smoke(root, rounds=2):
            print("[edit] Smoke did not pass.", file=sys.stderr)
            return 6

    print("[edit] ✅ Done.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)