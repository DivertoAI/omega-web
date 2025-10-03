#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
agent_graphic.py — AI-first graphic agent:
- Reads an existing Next.js + TS + Tailwind project
- Plans image needs (slots) with o3
- Finds copyright-free web candidates (optional stock APIs) and/or generates with OpenAI
- Ranks and picks best candidate per slot using gpt-5-codex (fallbacks included)
- Writes assets to /public/graphics/* and patches components/pages to use them
- Adds alt text + a11y, ensures Image import, and keeps everything local by default

Studio compatibility
--------------------
Matches agent_studio.py flags:
  --quality {draft,standard,high}
  --write                 (enables writing; inverse of --dry-run)
  --update-usage          (writes public/graphics/USAGE.json summary)

Other flags (kept):
  --root, --prompt, --dry-run, --build, --smoke, --max-candidates
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import hashlib
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from dotenv import load_dotenv

# Optional: Pillow for conversion (graceful if missing)
try:
    from PIL import Image  # type: ignore
except Exception:
    Image = None  # type: ignore

# OpenAI SDK (new-style)
try:
    from openai import OpenAI  # type: ignore
except Exception:
    OpenAI = None  # type: ignore

# -------------------- Config --------------------
load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")
if not API_KEY:
    raise RuntimeError("OPENAI_API_KEY not set.")

if OpenAI is None:
    raise RuntimeError("OpenAI SDK not available. `pip install openai` (>=1.0).")

client = OpenAI(api_key=API_KEY)

PLAN_MODELS = [os.getenv("OPENAI_PLAN_MODEL", "o3"), "gpt-5", "gpt-4o", "gpt-4o-mini"]
CODE_MODELS = [os.getenv("OPENAI_CODE_MODEL", "gpt-5-codex"), "gpt-5", "gpt-4o", "gpt-4o-mini"]
IMAGE_MODEL = os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-1")

# Optional stock sources (degrade gracefully if missing)
UNSPLASH_KEY = os.getenv("UNSPLASH_ACCESS_KEY")
PEXELS_KEY = os.getenv("PEXELS_API_KEY")
PIXABAY_KEY = os.getenv("PIXABAY_API_KEY")

MAX_INDEX_BYTES = 130_000
MAX_SNIPPET = 4000

HERO_SIZE = (1600, 900)
BANNER_SIZE = (1400, 740)
CARD_SIZE = (800, 600)
ICON_SIZE = (256, 256)
LOGO_SIZE = (1024, 1024)

# -------------------- Dataclasses --------------------
@dataclass
class ImageSlot:
    slot_id: str
    path: str
    anchor: str
    placement: str           # "before" | "after" | "replace" | "auto"
    kind: str                # "photo" | "illustration" | "icon" | "logo"
    out_file: str            # public path, e.g. public/graphics/hero.jpg
    width: int
    height: int
    alt_hint: str
    priority: int = 50
    section_id: Optional[str] = None
    notes: Optional[str] = None

@dataclass
class ImageCandidate:
    source: str                # "generated" | "unsplash" | "pexels" | "pixabay"
    url: Optional[str]
    local_path: Optional[Path]
    license: str               # "cc0","unsplash","pexels","pixabay","generated"
    author: Optional[str]
    prompt: Optional[str]
    width: int
    height: int
    score: float = 0.0
    alt_text: Optional[str] = None
    mime: str = "image/jpeg"


# -------------------- IO helpers --------------------
def read_text(p: Path) -> str:
    try:
        return p.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return ""


def write_text(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text.replace("\r\n", "\n"), encoding="utf-8")
    print(f"[graphic] wrote: {p}")


def write_bytes(p: Path, data: bytes) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    print(f"[graphic] wrote: {p}")


def safe_rel(root: Path, candidate: str) -> Path:
    clean = candidate.strip().lstrip("/").replace("\\", "/")
    out = (root / clean).resolve()
    if not str(out).startswith(str(root.resolve())):
        out = (root / re.sub(r"[^a-zA-Z0-9._/-]+", "_", clean)).resolve()
    return out


def run(cmd: List[str], cwd: Optional[str] = None) -> subprocess.CompletedProcess:
    print(f"[graphic] $ {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


# -------------------- Repo scan --------------------
def list_repo_files(root: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = str(p.relative_to(root))
        if rel.startswith(("node_modules", ".next")):
            continue
        if p.stat().st_size > 250_000:
            continue
        rows.append({"path": rel, "bytes": p.stat().st_size, "content_snippet": read_text(p)[:MAX_SNIPPET]})
    return rows


# -------------------- OpenAI plumbing --------------------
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
        {"role": "system", "content": "You are a senior UX+frontend engineer and art director. Always return STRICT JSON."},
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
            print(f"[graphic] using model '{m}'")
            if hasattr(client, "responses"):
                return _responses_call(m, prompt, response_format, max_output_tokens)
            return _chat_call(m, prompt, json_mode=bool(response_format))
        except Exception as e:
            last = e
            print(f"[graphic] model '{m}' failed ({e.__class__.__name__}); trying next…")
    raise RuntimeError(f"All models failed. Last error: {last}")


def coerce_json(text: str) -> Dict[str, Any]:
    s = text.strip()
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


def ask_json(prompt: str, schema: Optional[Dict[str, Any]], prefer: List[str], max_tokens: int = 6000) -> Dict[str, Any]:
    if "Return STRICT JSON" not in prompt:
        prompt = prompt.rstrip() + "\nReturn STRICT JSON only. No code fences."
    rf = {"type": "json_schema", "json_schema": {"name": "GraphicsJSON", "schema": schema}} if schema else {"type": "json_object"}
    try:
        text = _try_models(prompt, rf, prefer, max_output_tokens=max_tokens)
    except Exception:
        text = _try_models(prompt, None, prefer, max_output_tokens=max_tokens)

    if "{" not in text or "}" not in text:
        strict = prompt + "\nRespond with ONLY one JSON object."
        try:
            text = _try_models(strict, {"type": "json_object"}, CODE_MODELS, max_output_tokens=max_tokens)
        except Exception:
            text = _try_models(strict, None, CODE_MODELS, max_output_tokens=max_tokens)
    return coerce_json(text)


# -------------------- Planning --------------------
GRAPHIC_PLAN_SCHEMA = {
    "type": "object",
    "required": ["slots"],
    "properties": {
        "slots": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["slot_id", "kind", "anchor_hint", "alt_hint", "size", "out_file", "preferred_source", "prompt"],
                "properties": {
                    "slot_id": {"type": "string"},
                    "section_id": {"type": "string"},
                    "kind": {"type": "string", "enum": ["photo", "illustration", "icon", "logo"]},
                    "anchor_hint": {"type": "string"},
                    "placement": {"type": "string", "enum": ["before", "after", "replace", "auto"]},
                    "alt_hint": {"type": "string"},
                    "size": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
                    "out_file": {"type": "string"},
                    "preferred_source": {"type": "string", "enum": ["generated", "stock", "auto"]},
                    "prompt": {"type": "string"},
                    "priority": {"type": "integer"},
                },
            },
        },
        "notes": {"type": "array", "items": {"type": "string"}},
        "style": {"type": "object"},
    },
}

def make_graphic_plan(user_prompt: str, repo_index: List[Dict[str, Any]]) -> Dict[str, Any]:
    idx = json.dumps(repo_index[:200], ensure_ascii=False)
    if len(idx) > MAX_INDEX_BYTES:
        idx = idx[:MAX_INDEX_BYTES]

    rubric = """
Design intent:
- Prefer bright, clean clinical look for healthcare/medicine apps (unless prompt suggests differently).
- Hero: wide cinematic feel (1600x900), compositional focus area for text contrast.
- Sections: tasteful visuals that support content, not overwhelm; avoid generic abstract blobs.
- Accessibility: descriptive alt text; no text-in-image critical content.
- Legal: only CC0-like or provider-permitted stock; or generate. Keep local copies; write credits.
"""

    prompt = f"""
You are art director + front-end architect. Plan image slots for an existing Next.js + TS + Tailwind site.

User prompt (vibe/intents):
{user_prompt}

Rubric:
{rubric}

Repo index (path + snippet; truncated):
{idx}

Rules:
- Identify common sections: hero, trust, features, how, pricing, testimonials, contact (and others if present).
- For each slot, provide: slot_id, section_id (if any), kind (photo|illustration|icon|logo), anchor_hint (string present in file), placement (before|after|replace|auto), alt_hint, size [w,h], out_file (under public/graphics/...), preferred_source (generated|stock|auto), prompt, priority.
- Sizes: hero 1600x900; banners 1400x740; cards 800x600; icons 256x256; logos 1024x1024.
Return STRICT JSON with: slots[], notes[], style{{}}.
"""
    return ask_json(prompt, GRAPHIC_PLAN_SCHEMA, PLAN_MODELS, max_tokens=2300)


# -------------------- Stock search --------------------
def fetch_unsplash(query: str, limit: int = 4) -> List[Dict[str, Any]]:
    if not UNSPLASH_KEY:
        return []
    url = "https://api.unsplash.com/search/photos"
    params = {"query": query, "per_page": str(limit), "orientation": "landscape"}
    headers = {"Authorization": f"Client-ID {UNSPLASH_KEY}"}
    try:
        r = requests.get(url, params=params, headers=headers, timeout=30)
        r.raise_for_status()
        data = r.json()
        out: List[Dict[str, Any]] = []
        for it in data.get("results", []) or []:
            out.append({
                "url": it.get("urls", {}).get("regular") or it.get("urls", {}).get("full"),
                "author": (it.get("user", {}) or {}).get("name"),
                "width": it.get("width"),
                "height": it.get("height"),
                "license": "unsplash",
            })
        return out
    except Exception as e:
        print(f"[graphic] Unsplash search failed: {e}")
        return []


def fetch_pexels(query: str, limit: int = 4) -> List[Dict[str, Any]]:
    if not PEXELS_KEY:
        return []
    url = "https://api.pexels.com/v1/search"
    params = {"query": query, "per_page": str(limit)}
    headers = {"Authorization": PEXELS_KEY}
    try:
        r = requests.get(url, params=params, headers=headers, timeout=30)
        r.raise_for_status()
        data = r.json()
        out: List[Dict[str, Any]] = []
        for it in data.get("photos", []) or []:
            src = (it.get("src") or {}).get("large2x") or (it.get("src") or {}).get("original")
            out.append({
                "url": src,
                "author": (it.get("photographer") or None),
                "width": it.get("width"),
                "height": it.get("height"),
                "license": "pexels",
            })
        return out
    except Exception as e:
        print(f"[graphic] Pexels search failed: {e}")
        return []


def fetch_pixabay(query: str, limit: int = 4) -> List[Dict[str, Any]]:
    if not PIXABAY_KEY:
        return []
    url = "https://pixabay.com/api/"
    params = {"key": PIXABAY_KEY, "q": query, "image_type": "photo", "per_page": str(limit), "safesearch": "true"}
    try:
        r = requests.get(url, params=params, timeout=30)
        r.raise_for_status()
        data = r.json()
        out: List[Dict[str, Any]] = []
        for it in data.get("hits", []) or []:
            out.append({
                "url": it.get("largeImageURL"),
                "author": it.get("user"),
                "width": it.get("imageWidth"),
                "height": it.get("imageHeight"),
                "license": "pixabay",
            })
        return out
    except Exception as e:
        print(f"[graphic] Pixabay search failed: {e}")
        return []


def download_to(path: Path, url: str) -> Optional[Path]:
    try:
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        data = r.content
        ext = ".jpg"
        if Image is not None:
            try:
                im = Image.open(io.BytesIO(data)).convert("RGB")
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=88, optimize=True)
                data = buf.getvalue()
                ext = ".jpg"
            except Exception:
                pass
        if not path.name.lower().endswith(ext):
            path = path.with_suffix(ext)
        write_bytes(path, data)
        return path
    except Exception as e:
        print(f"[graphic] download failed: {e}")
        return None


# -------------------- Generation --------------------
def generate_image(prompt: str, out_path: Path, size: Tuple[int, int], transparent: bool = False) -> Optional[Path]:
    """Robust wrapper around images.generate with graceful fallbacks."""
    try:
        w, h = size
        size_str = f"{w}x{h}"

        # Build kwargs with best-effort transparency handling
        kwargs: Dict[str, Any] = {"model": IMAGE_MODEL, "prompt": prompt, "size": size_str, "n": 1}

        # Try background="transparent" first (supported by newer SDKs)
        if transparent:
            kwargs["background"] = "transparent"

        try:
            resp = client.images.generate(**kwargs)  # type: ignore
        except TypeError:
            # Retry without background for older SDKs
            kwargs.pop("background", None)
            resp = client.images.generate(**kwargs)  # type: ignore

        item = resp.data[0]
        b64 = getattr(item, "b64_json", None)
        url = getattr(item, "url", None)
        if b64:
            data = base64.b64decode(b64)
            # Prefer PNG if transparent requested
            ext = ".png" if transparent else ".jpg"
            if Image is not None and not transparent:
                try:
                    im = Image.open(io.BytesIO(data)).convert("RGB")
                    buf = io.BytesIO()
                    im.save(buf, format="JPEG", quality=88, optimize=True)
                    data = buf.getvalue()
                    ext = ".jpg"
                except Exception:
                    pass
            if not out_path.name.lower().endswith(ext):
                out_path = out_path.with_suffix(ext)
            write_bytes(out_path, data)
            return out_path
        if url:
            return download_to(out_path, url)
        raise RuntimeError("No b64_json or url in image response.")
    except Exception as e:
        print(f"[graphic] image generation failed: {e}")
        return None


# -------------------- Candidate ranking --------------------
RANK_SCHEMA = {
    "type": "object",
    "required": ["choice", "alt_text"],
    "properties": {
        "choice": {"type": "integer"},
        "alt_text": {"type": "string"},
        "notes": {"type": "array", "items": {"type": "string"}},
    },
}

def rank_candidates(slot: ImageSlot, prompt_hint: str, candidates: List[ImageCandidate]) -> Tuple[int, str]:
    cjson = []
    for c in candidates:
        cjson.append({
            "source": c.source,
            "width": c.width,
            "height": c.height,
            "license": c.license,
            "author": c.author,
            "local_path": str(c.local_path) if c.local_path else None,
            "url": c.url,
        })
    plan = {
        "slot": dataclasses.asdict(slot),
        "prompt_hint": prompt_hint,
        "candidates": cjson,
        "rules": [
            "Prefer exact or larger sizes; avoid heavy upscales.",
            "Avoid potential license risk; prefer generated or clearly free stock.",
            "Pick the most on-brand option for healthcare trust & clarity.",
            "Provide succinct, descriptive alt text (no 'image of', no SEO stuffing).",
        ],
    }
    prompt = f"""
You are a creative director choosing 1 image for a UI slot. Return STRICT JSON with index 'choice' and 'alt_text'.

{json.dumps(plan, indent=2)}
"""
    try:
        resp = ask_json(prompt, RANK_SCHEMA, CODE_MODELS, max_tokens=1200)
        idx = int(resp.get("choice", 0))
        alt = resp.get("alt_text", "").strip() or slot.alt_hint
        if not (0 <= idx < len(candidates)):
            idx = 0
        return idx, alt
    except Exception:
        best = max(range(len(candidates)), key=lambda i: candidates[i].width * candidates[i].height)
        return best, slot.alt_hint


# -------------------- Patching TSX --------------------
def ensure_import_image(txt: str) -> str:
    if re.search(r'^\s*import\s+Image\s+from\s+[\'"]next/image[\'"]', txt, flags=re.M):
        return txt
    # insert after first import line
    m = re.search(r"^import\s.*?$", txt, flags=re.M)
    if m:
        pos = m.end()
        return txt[:pos] + '\nimport Image from "next/image";' + txt[pos:]
    return 'import Image from "next/image";\n' + txt


def insert_near(txt: str, anchor: str, insertion: str, placement: str) -> str:
    if anchor not in txt:
        return txt
    if placement == "before":
        return txt.replace(anchor, insertion + "\n" + anchor, 1)
    elif placement == "replace":
        return txt.replace(anchor, insertion, 1)
    else:
        # after or auto
        return txt.replace(anchor, anchor + "\n" + insertion, 1)


def patch_file_for_image(root: Path, rel_path: str, slot: ImageSlot, public_rel: str, alt: str, dry_run: bool = False) -> bool:
    p = root / rel_path
    if not p.exists():
        return False
    txt = read_text(p)
    new = ensure_import_image(txt)
    class_name = "w-full rounded-2xl shadow-md ring-1 ring-black/5 object-cover"
    jsx = f'<Image src="{public_rel}" alt="{alt}" width={slot.width} height={slot.height} className="{class_name}" priority={str(slot.slot_id=="hero").lower()} />'
    new = insert_near(new, slot.anchor, jsx, slot.placement if slot.placement in ("before", "after", "replace") else "after")
    if new != txt:
        if dry_run:
            print(f"[graphic] would patch: {p}")
            return True
        write_text(p, new)
        return True
    return False


# -------------------- Applying assets --------------------
def save_credits(root: Path, notes: List[str]) -> None:
    if not notes:
        return
    credits = root / "public" / "graphics" / "CREDITS.md"
    text = "# Image Credits\n\n" + "\n".join(f"- {n}" for n in notes) + "\n"
    write_text(credits, text)


def save_usage(root: Path, summary: Dict[str, Any]) -> None:
    usage = root / "public" / "graphics" / "USAGE.json"
    usage.parent.mkdir(parents=True, exist_ok=True)
    existing: Dict[str, Any] = {}
    try:
        if usage.exists():
            existing = json.loads(usage.read_text(encoding="utf-8") or "{}")
    except Exception:
        existing = {}
    # append session
    sessions = existing.get("sessions", [])
    sessions.append(summary)
    existing["sessions"] = sessions
    usage.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"[graphic] wrote: {usage}")


# -------------------- Build & Smoke (optional) --------------------
def align_package_json(root: Path) -> None:
    p = root / "package.json"
    if not p.exists():
        return
    try:
        data = json.loads(p.read_text(encoding="utf-8") or "{}")
        scripts = data.setdefault("scripts", {})
        scripts.setdefault("build", "next build --no-lint")
        scripts.setdefault("start", "next start")
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception:
        pass


def npm_install_build(root: Path) -> Tuple[bool, str]:
    align_package_json(root)
    for args in [
        ["npm", "install", "--no-audit", "--no-fund"],
        ["npm", "install", "--no-audit", "--no-fund", "--legacy-peer-deps"],
        ["npm", "install", "--no-audit", "--no-fund", "--force"],
    ]:
        r = run(args, cwd=str(root))
        print(r.stdout)
        if r.returncode == 0 and "ERR!" not in r.stdout:
            b = run(["npm", "run", "build"], cwd=str(root))
            print(b.stdout)
            ok = b.returncode == 0 and "Failed to compile" not in b.stdout and "Build failed" not in b.stdout
            return ok, b.stdout
    return False, "npm install failed"


def _free_port(preferred: int = 4021) -> int:
    try:
        import socket as sk
        with sk.socket(sk.AF_INET, sk.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", preferred))
            return preferred
    except Exception:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        return port


def smoke(root: Path, rounds: int = 2) -> bool:
    port = _free_port()
    for i in range(1, rounds + 1):
        print(f"[graphic] Smoke run (round {i}) on port {port}…")
        proc = subprocess.Popen(["npm", "run", "start", "--", "-p", str(port)], cwd=str(root), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        time.sleep(2.0)
        try:
            r = requests.get(f"http://127.0.0.1:{port}/", timeout=10)
            ok = r.status_code == 200 and len(r.text) > 0
        except Exception:
            ok = False
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        if ok:
            print("[graphic] Smoke 200 OK.")
            return True
    return False


# -------------------- Main flow --------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="AI-first graphic agent that sources or generates images and injects them creatively.")
    ap.add_argument("--root", type=str, default=".", help="Project root containing package.json")
    ap.add_argument("--prompt", type=str, required=False, help="Brand/visual direction (e.g., 'clean healthcare, bright daylight')")

    # Studio-compat flags
    ap.add_argument("--quality", choices=["draft", "standard", "high"], default="standard",
                    help="Candidate breadth / effort. draft=fast, high=thorough.")
    ap.add_argument("--write", action="store_true", help="Actually write files (alias for disabling --dry-run).")
    ap.add_argument("--update-usage", action="store_true", help="Append a usage/session summary to public/graphics/USAGE.json")

    # Legacy / direct flags
    ap.add_argument("--dry-run", action="store_true", help="Show what would be changed, but do not write files")
    ap.add_argument("--build", action="store_true", help="Run npm install + build after edits")
    ap.add_argument("--smoke", action="store_true", help="Run a quick production smoke after build")
    ap.add_argument("--max-candidates", type=int, default=0, help="Override max stock candidates per provider (0 = auto by quality)")

    args = ap.parse_args()

    # Map studio flags -> behavior
    if args.write:
        args.dry_run = False
    # quality -> max candidates default
    quality_to_candidates = {"draft": 2, "standard": 4, "high": 8}
    auto_max_cand = quality_to_candidates.get(args.quality, 4)
    if args.max_candidates <= 0:
        args.max_candidates = auto_max_cand

    root = Path(args.root).resolve()
    if not (root / "package.json").exists():
        print("Could not find package.json in provided root.", file=sys.stderr)
        return 2

    user_prompt = args.prompt or "Clean, modern, trustworthy healthcare visuals; human-friendly; natural light; clinical clarity."

    # 1) Index project
    index = list_repo_files(root)
    print(f"[graphic] indexed {len(index)} file(s)")

    # 2) Plan image slots
    plan = make_graphic_plan(user_prompt, index)
    slots_raw = plan.get("slots", []) or []
    if not slots_raw:
        print("[graphic] No planned slots returned; nothing to do.")
        # still write empty usage if requested
        if args.update_usage:
            save_usage(root, {"timestamp": datetime.utcnow().isoformat() + "Z", "prompt": user_prompt, "result": "no-slots"})
        return 0

    # Normalize slots -> ImageSlot list and resolve target files
    slots: List[ImageSlot] = []
    for s in slots_raw:
        anchor = s.get("anchor_hint", "")
        placement = s.get("placement", "after") or "after"
        out_file = s.get("out_file", f"public/graphics/{s.get('slot_id','slot')}.jpg")
        kind = s.get("kind", "photo")
        size = s.get("size", [800, 600])
        alt_hint = s.get("alt_hint", "Decorative image")
        section_id = s.get("section_id")
        priority = int(s.get("priority", 50))
        target_path = None

        for row in index:
            if anchor and anchor in (row.get("content_snippet") or ""):
                target_path = row["path"]
                break
        if target_path is None:
            for candidate in ["app/page.tsx", "components/home/home-content.tsx", "components/sections/Hero.tsx"]:
                if (root / candidate).exists():
                    target_path = candidate
                    break
        if target_path is None:
            continue

        slots.append(
            ImageSlot(
                slot_id=s.get("slot_id", "slot"),
                path=target_path,
                anchor=anchor or 'data-testid="hero"',
                placement=placement,
                kind=kind,
                out_file=out_file,
                width=int(size[0]),
                height=int(size[1]),
                alt_hint=alt_hint,
                priority=priority,
                section_id=section_id,
            )
        )

    # 3) For each slot: collect candidates (stock + generated)
    changed_any = False
    credit_notes: List[str] = []
    usage_entries: List[Dict[str, Any]] = []

    for slot in sorted(slots, key=lambda x: x.priority):
        print(f"[graphic] slot: {slot.slot_id} -> {slot.path} @ {slot.anchor}")
        candidates: List[ImageCandidate] = []

        maxc = max(1, int(args.max_candidates))
        q = plan.get("style", {}).get("keyword", "") or ""
        search_query = (q + " " + slot.alt_hint + " " + user_prompt).strip()

        if UNSPLASH_KEY:
            for it in fetch_unsplash(search_query, limit=maxc):
                local_path = safe_rel(root, slot.out_file)
                h = hashlib.sha1((it["url"] or "").encode("utf-8")).hexdigest()[:8]
                local_path = local_path.with_name(f"{local_path.stem}_unsplash_{h}{local_path.suffix or '.jpg'}")
                saved = None if args.dry_run else download_to(local_path, it["url"])
                if saved:
                    candidates.append(ImageCandidate(
                        source="unsplash", url=it["url"], local_path=saved, license="unsplash",
                        author=it.get("author"), prompt=None, width=int(it.get("width") or slot.width), height=int(it.get("height") or slot.height)
                    ))
                    credit_notes.append(f"Unsplash: {it.get('author','Unknown')} — {it.get('url')}")
        if PEXELS_KEY:
            for it in fetch_pexels(search_query, limit=maxc):
                local_path = safe_rel(root, slot.out_file)
                h = hashlib.sha1((it["url"] or "").encode("utf-8")).hexdigest()[:8]
                local_path = local_path.with_name(f"{local_path.stem}_pexels_{h}{local_path.suffix or '.jpg'}")
                saved = None if args.dry_run else download_to(local_path, it["url"])
                if saved:
                    candidates.append(ImageCandidate(
                        source="pexels", url=it["url"], local_path=saved, license="pexels",
                        author=it.get("author"), prompt=None, width=int(it.get("width") or slot.width), height=int(it.get("height") or slot.height)
                    ))
                    credit_notes.append(f"Pexels: {it.get('author','Unknown')} — {it.get('url')}")
        if PIXABAY_KEY:
            for it in fetch_pixabay(search_query, limit=maxc):
                local_path = safe_rel(root, slot.out_file)
                h = hashlib.sha1((it["url"] or "").encode("utf-8")).hexdigest()[:8]
                local_path = local_path.with_name(f"{local_path.stem}_pixabay_{h}{local_path.suffix or '.jpg'}")
                saved = None if args.dry_run else download_to(local_path, it["url"])
                if saved:
                    candidates.append(ImageCandidate(
                        source="pixabay", url=it["url"], local_path=saved, license="pixabay",
                        author=it.get("author"), prompt=None, width=int(it.get("width") or slot.width), height=int(it.get("height") or slot.height)
                    ))
                    credit_notes.append(f"Pixabay: {it.get('author','Unknown')} — {it.get('url')}")

        # Generated candidate (always available)
        gen_prompt = plan.get("style", {}).get("gen_style", "") or ""
        full_prompt = f"{slot.kind} for {slot.slot_id} section, {slot.alt_hint}. Visual direction: {user_prompt}. {gen_prompt}".strip()
        gen_path = safe_rel(root, slot.out_file).with_name(Path(slot.out_file).stem + "_gen.jpg")
        if args.dry_run:
            candidates.append(ImageCandidate(
                source="generated", url=None, local_path=gen_path, license="generated",
                author=None, prompt=full_prompt, width=slot.width, height=slot.height
            ))
        else:
            gsaved = generate_image(full_prompt, gen_path, (slot.width, slot.height), transparent=(slot.kind in ("icon", "logo")))
            if gsaved:
                candidates.append(ImageCandidate(
                    source="generated", url=None, local_path=gsaved, license="generated",
                    author=None, prompt=full_prompt, width=slot.width, height=slot.height
                ))

        if not candidates:
            print("[graphic] No candidates produced for this slot; skipping.")
            continue

        # Rank & pick
        choice_idx, alt_text = rank_candidates(slot, full_prompt, candidates)
        chosen = candidates[choice_idx]
        if alt_text:
            chosen.alt_text = alt_text

        # Public relative path
        if chosen.local_path is None:
            public_rel = "/" + str(Path(slot.out_file).with_name(Path(slot.out_file).stem + ("_gen" if chosen.source == "generated" else "") + ".jpg")).lstrip("public/").replace("\\", "/")
        else:
            try:
                rel_from_root = chosen.local_path.relative_to(root)
            except Exception:
                rel_from_root = Path("public/graphics/" + chosen.local_path.name)
            public_rel = "/" + (str(rel_from_root)[len("public/"):] if str(rel_from_root).startswith("public/") else str(rel_from_root)).replace("\\", "/")

        # Patch files
        ok = patch_file_for_image(root, slot.path, slot, public_rel, chosen.alt_text or slot.alt_hint, dry_run=args.dry_run)
        if ok:
            changed_any = True

        # Usage entry
        usage_entries.append({
            "slot_id": slot.slot_id,
            "path": slot.path,
            "public_src": public_rel,
            "source": chosen.source,
            "license": chosen.license,
            "author": chosen.author,
            "alt": chosen.alt_text or slot.alt_hint,
            "prompt": chosen.prompt,
            "width": chosen.width,
            "height": chosen.height,
        })

    # Credits
    if not args.dry_run and credit_notes:
        save_credits(root, credit_notes)

    # Usage summary
    if args.update_usage:
        save_usage(root, {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "prompt": user_prompt,
            "quality": args.quality,
            "entries": usage_entries,
        })

    # Optional build & smoke
    if args.build:
        ok, logs = npm_install_build(root)
        if not ok:
            print("[graphic] Build failed. See logs above.", file=sys.stderr)
            return 5
        if args.smoke and not smoke(root, rounds=2):
            print("[graphic] Smoke did not pass.", file=sys.stderr)
            return 6

    print("[graphic] ✅ Done." if changed_any or args.dry_run else "[graphic] No changes were necessary.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)