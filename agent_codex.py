#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
agent_codex.py — unattended, industry-grade website builder from a single prompt (AI-first, no hard-coded templates).

Pipeline
--------
1) Plan: use 'o3' (or fallbacks) to produce brand, palette, image prompts.
2) Scaffold: use 'gpt-5-codex' (or fallbacks) to output a full Next.js App Router + TS + Tailwind project.
3) Quality Gate (AI contract): before installing/building, analyze repo for required SSR sections.
   If missing, call Codex again with a strict CONTRACT prompt to patch files (no canned markup).
4) Install + Build with pinned versions and resilient npm strategies.
5) Runtime smoke test: start the prod server, fetch '/', verify SSR sections in raw HTML.
   If missing, re-run the CONTRACT patch with server HTML context; rebuild; retest.
6) Deterministic auto-repairs for common Next issues (no markup injection).
7) Exit only when both build + runtime HTML contract pass.

Env (optional)
--------------
export OPENAI_API_KEY=...
export OPENAI_MODEL=gpt-5-codex
export OPENAI_IMAGE_MODEL=gpt-image-1
export CODEX_UI_TIER=pro
export CODEX_SECTIONS_MIN=8
"""

import os, re, json, base64, shutil, subprocess, sys, time, threading, queue, socket
from typing import Optional, Dict, Any, List, Tuple
from pathlib import Path
from datetime import datetime

import requests
from dotenv import load_dotenv

# OpenAI client
try:
    from openai import OpenAI  # type: ignore
except Exception:
    OpenAI = None  # type: ignore


# -------------------- Versions (peer-safe pins) --------------------
NEXT_VER = "14.2.10"
REACT_VER = "18.3.1"
TSC_VER = "5.5.4"
ESLINT_VER = "8.57.0"
ESLINT_CONFIG_NEXT_VER = "14.2.5"
TAILWIND_VER = "3.4.10"
POSTCSS_VER = "8.4.41"
AUTOPREFIXER_VER = "10.4.19"
FRAMER_VER = "11.2.6"
ZOD_VER = "3.23.8"
PLAYWRIGHT_VER = "1.47.2"
VITEST_VER = "2.0.5"
TYPES_NODE_VER = "20.14.12"
TYPES_REACT_VER = "18.3.3"
TYPES_REACT_DOM_VER = "18.3.0"
LUCIDE_VER = "0.441.0"
TW_ANIMATE_VER = "1.0.7"

# Section contract (AI-enforced; never hard-coded)
KEY_SECTION_IDS = [
    "hero","trust","features","how","pricing","testimonials","faq","contact","footer"
]
KEY_TESTIDS = [f'data-testid="{sid}"' for sid in KEY_SECTION_IDS]

# -------------------- Setup --------------------
load_dotenv()
API_KEY = os.getenv("OPENAI_API_KEY")
if not API_KEY:
    raise RuntimeError("OPENAI_API_KEY not set.")

PLAN_MODEL_PRIMARY = "o3"
CODE_MODEL_PRIMARY = os.getenv("OPENAI_MODEL", "gpt-5-codex")
PLAN_FALLBACK_MODELS: List[str] = [PLAN_MODEL_PRIMARY, "gpt-5", "gpt-4o", "gpt-4o-mini"]
CODE_FALLBACK_MODELS: List[str] = [CODE_MODEL_PRIMARY, "gpt-5", "gpt-4o", "gpt-4o-mini"]

IMAGE_MODEL = os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-1")
UI_TIER = os.getenv("CODEX_UI_TIER", "pro").lower().strip() or "pro"
MIN_SECTIONS = int(os.getenv("CODEX_SECTIONS_MIN", "8"))

if OpenAI is None:
    raise RuntimeError("OpenAI SDK not available. `pip install openai` (>=1.0)")
client = OpenAI(api_key=API_KEY)

# -------------------- Shell helpers --------------------
def which(cmd: str) -> bool:
    return shutil.which(cmd) is not None

def run(cmd: List[str], cwd: Optional[str] = None, check: bool = False) -> subprocess.CompletedProcess:
    print(f"[codex] $ {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=cwd, check=check, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

def ensure_dir(p: Path): p.mkdir(parents=True, exist_ok=True)
def write_bytes(path: Path, data: bytes): ensure_dir(path.parent); path.write_bytes(data); print(f"[codex] wrote: {path}")
def write_text(path: Path, text: str): ensure_dir(path.parent); path.write_text(text.replace("\r\n","\n"), encoding="utf-8"); print(f"[codex] wrote: {path}")

def safe_rel_path(root: Path, candidate: str) -> Path:
    clean = candidate.strip().lstrip("/").replace("\\", "/")
    p = (root / clean).resolve()
    if not str(p).startswith(str(root.resolve())):
        p = (root / re.sub(r"[^a-zA-Z0-9._/-]+","_", clean)).resolve()
    return p

# -------------------- JSON helpers --------------------
def strip_fences(s: str) -> str:
    s = s.strip()
    s = re.sub(r"^```(?:json|javascript|ts|tsx|text)?\s*", "", s, flags=re.I)
    s = re.sub(r"\s*```$", "", s)
    return s.strip()

def parse_json(s: str) -> Dict[str, Any]:
    s = strip_fences(s)
    start, end = s.find("{"), s.rfind("}")
    if start != -1 and end != -1: s = s[start:end+1]
    try:
        return json.loads(s or "{}")
    except json.JSONDecodeError:
        s2 = re.sub(r",\s*([}\]])", r"\1", s)
        return json.loads(s2 or "{}")

def list_files(root: Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for p in root.rglob("*"):
        if not p.is_file(): continue
        rel = str(p.relative_to(root))
        if rel.startswith("node_modules") or rel.startswith(".next"): continue
        if p.stat().st_size > 250_000: continue
        try: content = p.read_text(encoding="utf-8", errors="ignore")
        except Exception: content = ""
        out.append({"path": rel, "bytes": p.stat().st_size, "content_snippet": content[:4000]})
    return out

# -------------------- Image gen --------------------
def gen_image(prompt: str, out_path: Path, size="1024x1024") -> bool:
    try:
        resp = client.images.generate(model=IMAGE_MODEL, prompt=prompt, size=size, n=1)  # type: ignore
        item = resp.data[0]
        b64 = getattr(item, "b64_json", None); url = getattr(item, "url", None)
        if b64:
            write_bytes(out_path, base64.b64decode(b64)); return True
        if url:
            r = requests.get(url, timeout=60); r.raise_for_status()
            write_bytes(out_path, r.content); return True
        raise RuntimeError("No b64_json or url in image response.")
    except Exception as e:
        print(f"[codex] image generation failed: {e}"); return False

# -------------------- OpenAI wrappers --------------------
def _extract_text_from_responses(resp: Any) -> str:
    t = getattr(resp, "output_text", None)
    if t: return t
    try:
        parts = []
        for blk in getattr(resp, "output", []) or []:
            for c in getattr(blk, "content", []) or []:
                if getattr(c, "type", "") == "output_text":
                    parts.append(getattr(c, "text", ""))
        if parts: return "".join(parts)
    except Exception: pass
    try: return json.dumps(resp.model_dump() if hasattr(resp, "model_dump") else {}, ensure_ascii=False)
    except Exception: return ""

def _responses_call(model: str, prompt: str, response_format: Optional[Dict[str, Any]], max_output_tokens: Optional[int]) -> str:
    base_kwargs = {"model": model, "input": prompt}
    try:
        kwargs = dict(base_kwargs)
        if response_format is not None: kwargs["response_format"] = response_format
        if max_output_tokens is not None: kwargs["max_output_tokens"] = max_output_tokens
        resp = client.responses.create(**kwargs)  # type: ignore
        return _extract_text_from_responses(resp)
    except TypeError:
        try:
            resp = client.responses.create(**base_kwargs)  # type: ignore
            return _extract_text_from_responses(resp)
        except Exception:
            return _chat_call(model, prompt, json_mode=False)

def _chat_call(model: str, prompt: str, json_mode: bool) -> str:
    msgs = [
        {"role": "system","content":"You are OpenAI Codex, a senior full-stack engineer. Always return STRICT JSON."},
        {"role": "user","content": prompt if prompt.strip().lower().endswith("json.") else (prompt.strip()+"\nReturn STRICT JSON only. No code fences.")},
    ]
    try:
        kwargs: Dict[str, Any] = {"model": model, "messages": msgs}
        if json_mode: kwargs["response_format"] = {"type": "json_object"}  # may fail on older SDKs
        resp = client.chat.completions.create(**kwargs)  # type: ignore
        return (resp.choices[0].message.content or "")
    except TypeError:
        resp = client.chat.completions.create(model=model, messages=msgs)  # type: ignore
        return (resp.choices[0].message.content or "")

def _try_with_models(prompt: str, response_format: Optional[Dict[str, Any]], candidates: List[str], max_output_tokens: int = 6000) -> str:
    last = None
    for m in candidates:
        try:
            print(f"[codex] using model '{m}'")
            if hasattr(client, "responses"):
                return _responses_call(m, prompt, response_format, max_output_tokens)
            return _chat_call(m, prompt, json_mode=bool(response_format))
        except Exception as e:
            last = e; print(f"[codex] model '{m}' failed ({e.__class__.__name__}); trying next…")
    raise RuntimeError(f"All models failed. Last error: {last}")

def call_json_with_models(prompt: str, schema: Optional[Dict[str, Any]], prefer_models: List[str], max_tokens: int = 6000) -> Dict[str, Any]:
    if "Return STRICT JSON" not in prompt:
        prompt = prompt.rstrip() + "\nReturn STRICT JSON only. No code fences."
    rf = {"type":"json_schema","json_schema":{"name":"CodexJSON","schema":schema}} if schema else {"type":"json_object"}
    def looks_json(s: str) -> bool: return bool(s) and ("{" in s and "}" in s)
    try: text = _try_with_models(prompt, rf, prefer_models, max_output_tokens=max_tokens)
    except Exception: text = _try_with_models(prompt, None, prefer_models, max_output_tokens=max_tokens)
    if not looks_json(text):
        strict = prompt + "\nRespond with ONLY a single JSON object."
        try: text = _try_with_models(strict, {"type":"json_object"}, CODE_FALLBACK_MODELS, max_output_tokens=max_tokens)
        except Exception: text = _try_with_models(strict, None, CODE_FALLBACK_MODELS, max_output_tokens=max_tokens)
    return parse_json(text)

# -------------------- Prompts & Schemas --------------------
SYSTEM_REQS = """
Core constraints:
- Next.js App Router + TypeScript
- Tailwind + @tailwindcss/forms + @tailwindcss/typography + tailwindcss-animate
- Framer Motion (client components only when needed)
- TS alias "@/..." (baseUrl ".", paths {"@/*":["*"]})
- /api/contact with Zod ({name,email,message}) returning JSON
- i18n messages (en, hi) selected by ?lang=
- Metadata in layout, robots.ts, sitemap.ts
- Security headers via next.config.mjs headers()
- ESLint 8 + eslint-config-next 14 compatible
- No commentary in file contents
""".strip()

ENTERPRISE_UI_RUBRIC = """
Design/UX requirements:
- Sections: sticky header + hero, trust logos, 6-feature grid (lucide-react icons), "How it works", pricing (3 tiers), testimonials (3+), FAQ, contact form, footer with nav + social.
- Visual polish: max-w-screen-xl, py-24, h1 text-5xl md:text-6xl, rounded-2xl, soft shadows, subtle gradients, proper focus states.
- Motion: tasteful fade/slide (reduced motion safe).
- Dark mode: media-aware, good contrast.
- Accessibility: semantic landmarks, aria labels, focus-visible rings.
- Testability: add data-testid on each major section (hero, trust, features, how, pricing, testimonials, faq, contact, footer).
- Performance: use next/image appropriately; avoid bloat.
- Content: concise and domain-specific.
""".strip()

PLAN_SCHEMA = {
  "type":"object","required":["brand","tagline","palette","image_prompts"],
  "properties":{
    "brand":{"type":"string"},
    "tagline":{"type":"string"},
    "palette":{"type":"object","required":["bg","fg","primary","accent"],
      "properties":{"bg":{"type":"string"},"fg":{"type":"string"},"primary":{"type":"string"},"accent":{"type":"string"}}},
    "image_prompts":{"type":"array","items":{"type":"string"},"minItems":1,"maxItems":4},
    "notes":{"type":"array","items":{"type":"string"}}
  }
}

SCAFFOLD_SCHEMA = {
  "type":"object","required":["files"],
  "properties":{
    "files":{"type":"array","minItems":12,"items":{"type":"object","required":["path","contents"],
      "properties":{"path":{"type":"string"},"contents":{"type":"string"}}}},
    "images":{"type":"array","items":{"type":"object","required":["path","prompt"],
      "properties":{"path":{"type":"string"},"prompt":{"type":"string"}}}},
    "npm_install":{"type":"array","items":{"type":"string"}}
  }
}

PATCH_SCHEMA = {
  "type":"object",
  "properties":{
    "files":{"type":"array","items":{"type":"object","required":["path","contents"],
      "properties":{"path":{"type":"string"},"contents":{"type":"string"}}}},
    "notes":{"type":"array","items":{"type":"string"}}
  }
}

# -------------------- AI tasks --------------------
def plan_from_brief(brief: str) -> Dict[str, Any]:
    prompt = f"""
You are an expert product strategist and brand designer.
Produce a compact plan JSON.

Brief:
{brief}

Return JSON with: brand, tagline, palette (bg, fg, primary, accent), image_prompts (<=4), notes.
"""
    return call_json_with_models(prompt, PLAN_SCHEMA, PLAN_FALLBACK_MODELS, max_tokens=1500)

def scaffold_from_plan(brief: str, plan: Dict[str, Any]) -> Dict[str, Any]:
    must_files = [
        "package.json","next.config.mjs","tsconfig.json","postcss.config.mjs","tailwind.config.mjs","next-env.d.ts",
        "app/layout.tsx","app/page.tsx","app/robots.ts","app/sitemap.ts","app/api/contact/route.ts","app/globals.css",
        "components/ui/button.tsx","components/ui/card.tsx","components/ui/badge.tsx","components/ui/accordion.tsx",
        "components/ui/input.tsx","components/ui/textarea.tsx","components/ui/label.tsx",
        "lib/utils.ts","i18n/messages.ts",".eslintrc.json",".prettierrc",
        "playwright.config.ts","tests/unit/utils.test.tsx","tests/e2e/home.spec.ts","vercel.json",".github/workflows/ci.yml"
    ]
    prompt = f"""
You are a professional code generator.

Brief:
{brief}

Plan:
{json.dumps(plan, indent=2)}

{SYSTEM_REQS}

UI tier: {"Enterprise" if UI_TIER=="pro" else "Basic"}
Rubric:
{ENTERPRISE_UI_RUBRIC}

Generate STRICT JSON with:
- files: array of {{ path, contents }}. MUST include at least: {", ".join(must_files)}.
  • app/page.tsx should implement rubric sections and data-testid markers.
  • Use lucide-react icons and shadcn-style primitives (components/ui/*).
  • Tailwind config derives tokens from plan.palette; enable tailwindcss-animate.
  • app/globals.css: sensible base + dark mode variables.
- images: optional array for hero/features.
- npm_install: optional extra packages.

Rules:
- Valid TS/TSX; no TODO placeholders.
- Depend ONLY on packages included in package.json.
- No commentary outside code.
"""
    candidates = CODE_FALLBACK_MODELS + [m for m in PLAN_FALLBACK_MODELS if m not in CODE_FALLBACK_MODELS]
    return call_json_with_models(prompt, SCAFFOLD_SCHEMA, candidates, max_tokens=8000)

def codex_fix(build_or_server_log: str, file_index: List[Dict[str, Any]]) -> Dict[str, Any]:
    prompt = f"""
Our Next.js build failed or server crashed. Provide minimal full-file replacements only for files that need changes.

<<<LOG>>>
{build_or_server_log}
<<<END>>>

File index (path + first 4k chars each):
{json.dumps(file_index, ensure_ascii=False)[:120000]}

Return JSON: {{ "files": [{{path, contents}}], "notes": [...] }}
"""
    return call_json_with_models(prompt, PATCH_SCHEMA, CODE_FALLBACK_MODELS, max_tokens=7000)

def contract_text(brand: str, plan: Dict[str, Any]) -> str:
    return f"""
ACCEPTANCE CONTRACT (must be satisfied via code patches; do NOT return prose):
- The home route (app/page.tsx) MUST server-render (SSG/SSR) nine major sections with EXACT data-testid values:
  {", ".join(KEY_SECTION_IDS)}  → use data-testid="{KEY_SECTION_IDS[0]}", ... accordingly.
- The section containers and their headings MUST be present in the initial HTML response for GET /, without relying on client-side rendering.
- It's OK to delegate micro-interactions to client components (framer-motion), but the section wrappers must not be gated by 'use client' at the page root.
- Preserve Next.js App Router + TypeScript, Tailwind, shadcn-style primitives, lucide-react icons, i18n, /api/contact (zod), and security/meta files.
- Content must be polished and domain-appropriate for "{brand}" (per plan). No placeholder lorem.
- Keep deps coherent; avoid adding packages that aren't in package.json (update it if truly required).
- Return STRICT JSON with a minimal set of file replacements to achieve this. No commentary.

Plan (for tone/content alignment):
{json.dumps(plan, indent=2)}
""".strip()

def codex_enforce_contract(contract: str,
                           file_index: List[Dict[str, Any]],
                           html_snippet: str = "",
                           build_log: str = "") -> Dict[str, Any]:
    prompt = f"""
Enforce the CONTRACT by patching files. Use minimal full-file replacements. Do not add commentary.

<<<CONTRACT>>>
{contract}
<<<END CONTRACT>>>

Optional runtime context (helps to correct SSR gaps):
HTML_SNIPPET:
{html_snippet[:2000]}

BUILD_OR_SERVER_LOG:
{build_log[:2000]}

File index (path + first 4k chars each):
{json.dumps(file_index, ensure_ascii=False)[:120000]}

Return JSON: {{ "files": [{{"path": "...", "contents": "..."}}], "notes": [...] }}
"""
    return call_json_with_models(prompt, PATCH_SCHEMA, CODE_FALLBACK_MODELS, max_tokens=8000)

def codex_elevate_ui(brief: str, plan: Dict[str, Any], files_subset: Dict[str, str]) -> Dict[str, Any]:
    prompt = f"""
Elevate the UI quality per rubric. Patch only the provided files. No commentary.

Rubric:
{ENTERPRISE_UI_RUBRIC}

Brief:
{brief}

Plan:
{json.dumps(plan, indent=2)}

Files to improve (path -> content):
{json.dumps(files_subset, ensure_ascii=False)[:110000]}

Return JSON: {{ "files": [{{path, contents}}], "notes": [...] }}
"""
    return call_json_with_models(prompt, PATCH_SCHEMA, CODE_FALLBACK_MODELS, max_tokens=8000)

# -------------------- Package alignment --------------------
def _ensure_map(d: Dict[str, Any], k: str) -> Dict[str, Any]:
    if k not in d or not isinstance(d[k], dict): d[k] = {}
    return d[k]

def align_next_stack(pkg: Dict[str, Any]) -> Dict[str, Any]:
    deps = _ensure_map(pkg,"dependencies"); dev = _ensure_map(pkg,"devDependencies")
    deps["next"] = NEXT_VER; deps["react"] = REACT_VER; deps["react-dom"] = REACT_VER
    deps["tailwindcss"] = f"^{TAILWIND_VER}"; deps["postcss"] = f"^{POSTCSS_VER}"; deps["autoprefixer"] = f"^{AUTOPREFIXER_VER}"
    deps["@tailwindcss/forms"] = "^0.5.7"; deps["@tailwindcss/typography"] = "^0.5.10"
    deps["tailwindcss-animate"] = f"^{TW_ANIMATE_VER}"
    deps["zod"] = f"^{ZOD_VER}"; deps["framer-motion"] = f"^{FRAMER_VER}"; deps["lucide-react"] = f"^{LUCIDE_VER}"
    deps["clsx"] = deps.get("clsx", "^2.1.1"); deps["tailwind-merge"] = deps.get("tailwind-merge","^2.5.2")
    dev["typescript"] = f"^{TSC_VER}"; dev["@types/node"]=f"^{TYPES_NODE_VER}"; dev["@types/react"]=f"^{TYPES_REACT_VER}"; dev["@types/react-dom"]=f"^{TYPES_REACT_DOM_VER}"
    dev["eslint"]=ESLINT_VER; dev["eslint-config-next"]=ESLINT_CONFIG_NEXT_VER
    dev["@typescript-eslint/parser"]="^7.18.0"; dev["@typescript-eslint/eslint-plugin"]="^7.18.0"
    dev["prettier"]="^3.3.3"; dev["@playwright/test"]=f"^{PLAYWRIGHT_VER}"; dev["vitest"]=f"^{VITEST_VER}"
    scripts = _ensure_map(pkg,"scripts")
    scripts["dev"]="next dev"
    scripts["build"]="next build --no-lint"    # avoids ESLint config crashes from model variance
    scripts["start"]="next start"
    scripts["test"]="vitest run"; scripts["e2e"]="playwright test"
    pkg["type"]="module"; return pkg

def sanitize_package_json(root: Path):
    p = root / "package.json"
    if not p.exists(): return
    try:
        data = json.loads(p.read_text(encoding="utf-8") or "{}")
        for sect in ("dependencies","devDependencies","peerDependencies","optionalDependencies"):
            if sect in data and isinstance(data[sect], dict):
                fixed={}
                for k,v in data[sect].items():
                    if isinstance(v,str) and v.startswith("^^"): fixed[k]="^"+v.lstrip("^")
                    else: fixed[k]=v
                data[sect]=fixed
        data = align_next_stack(data)
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print("[codex] aligned & sanitized package.json")
    except Exception as e:
        print(f"[codex] package sanitize skipped ({e})")

# -------------------- Guards / Heuristics --------------------
def ensure_tsconfig_paths(root: Path):
    ts_p = root / "tsconfig.json"
    if not ts_p.exists(): return
    try:
        ts = json.loads(ts_p.read_text(encoding="utf-8") or "{}")
        compiler = ts.get("compilerOptions", {}) or {}
        compiler["baseUrl"] = "."
        paths = compiler.get("paths") or {}; paths["@/*"] = ["*"]; compiler["paths"] = paths
        types = compiler.get("types", [])
        if "next/core-web-vitals" in types: compiler["types"] = [t for t in types if t != "next/core-web-vitals"]
        ts["compilerOptions"] = compiler
        ts_p.write_text(json.dumps(ts, indent=2), encoding="utf-8")
        print("[codex] ensured tsconfig baseUrl & @/* and removed core-web-vitals types")
    except Exception as e:
        print(f"[codex] tsconfig patch skipped ({e})")

def ensure_layout_imports_css(root: Path):
    layout = root / "app" / "layout.tsx"
    if not layout.exists(): return
    try:
        t = layout.read_text(encoding="utf-8")
        if 'import "./globals.css"' not in t and "globals.css" not in t:
            t = t.replace("export const metadata", 'import "./globals.css"\n\nexport const metadata')
            layout.write_text(t, encoding="utf-8")
            print("[codex] injected import './globals.css' into app/layout.tsx")
    except Exception as e:
        print(f"[codex] layout.css import skipped ({e})")

def ensure_app_globals_css(root: Path):
    css = root / "app" / "globals.css"
    if not css.exists():
        write_text(css, "@tailwind base;\n@tailwind components;\n@tailwind utilities;\n")

def _read(path: Path) -> str:
    try: return path.read_text(encoding="utf-8", errors="ignore")
    except Exception: return ""

def analyze_home_quality(root: Path) -> Dict[str, Any]:
    # Scan all .tsx for markers (AI-first: no local injection)
    blob = ""
    for folder in ["app","components"]:
        base = root / folder
        if base.exists():
            for p in base.rglob("*.tsx"):
                blob += _read(p) + "\n"
    present = {tid: (tid in blob) for tid in KEY_TESTIDS}
    sections = sum(1 for v in present.values() if v)
    has_lucide = ("from \"lucide-react\"" in blob) or ("from 'lucide-react'" in blob)
    has_motion = ("from \"framer-motion\"" in blob) or ("from 'framer-motion'" in blob)
    has_tokens = ("rounded-2xl" in blob) or ("max-w-screen-xl" in blob) or ("shadow" in blob)
    score = sections + int(has_lucide) + int(has_motion) + int(has_tokens)
    looks_basic = sections < MIN_SECTIONS or not (has_lucide and has_motion and has_tokens)
    return {"sections":sections,"present":present,"score":score,"looks_basic":looks_basic}

def enforce_use_client_first(root: Path) -> int:
    changed = 0
    candidates = list((root / "app").rglob("*.tsx")) + list((root / "components").rglob("*.tsx"))
    for p in candidates:
        try: t = p.read_text(encoding="utf-8")
        except Exception: continue
        needs = ('from "framer-motion"' in t) or ("from 'framer-motion'" in t) or ("useState" in t) or ("onClick=" in t) or ("onSubmit=" in t)
        if not needs: continue
        stripped = t.lstrip()
        if stripped.startswith('"use client"') or stripped.startswith("'use client'"):
            lines = t.splitlines()
            dir_idx = None
            for i,L in enumerate(lines):
                if L.strip() in ('"use client";',"'use client';"): dir_idx=i; break
            first_non_blank=0
            while first_non_blank<len(lines) and lines[first_non_blank].strip()=="": first_non_blank+=1
            if dir_idx is not None and dir_idx!=first_non_blank:
                directive=lines.pop(dir_idx); lines.insert(0,directive)
                t2="\n".join(lines)
                if t2!=t: p.write_text(t2, encoding="utf-8"); changed+=1
            continue
        t2 = f'"use client";\n{t}'; p.write_text(t2, encoding="utf-8"); changed+=1
    if changed: print(f"[codex] enforced 'use client' on {changed} file(s)")
    return changed

def fix_motion_variants(root: Path) -> bool:
    f = root / "components" / "sections" / "motion.tsx"
    if not f.exists(): return False
    src = f.read_text(encoding="utf-8")
    has_named = ("export const fadeIn" in src) or ("export const slideUp" in src) or ("export const stagger" in src)
    has_default = "export default" in src
    if has_default or not has_named:
        new_src = '''"use client";
import type { Variants } from "framer-motion";
export const fadeIn: Variants = { hidden:{opacity:0}, show:{opacity:1, transition:{duration:0.6, ease:"easeOut"}} };
export const slideUp: Variants = { hidden:{opacity:0, y:24}, show:{opacity:1, y:0, transition:{duration:0.6, ease:"easeOut"}} };
export const stagger = (staggerChildren=0.12, delayChildren=0): Variants => ({ hidden:{}, show:{ transition:{ staggerChildren, delayChildren } } });
'''
        f.write_text(new_src, encoding="utf-8"); print("[codex] rewrote components/sections/motion.tsx to named exports"); return True
    return False

def rewrite_motion_imports(root: Path) -> int:
    changed=0
    targets = list((root/"app").rglob("*.tsx"))+list((root/"components").rglob("*.tsx"))
    for p in targets:
        try: t = p.read_text(encoding="utf-8")
        except Exception: continue
        if "@/components/sections/motion" not in t: continue
        t2 = re.sub(r'import\s+[^,{][^}]*\s+from\s+[\'"]@/components/sections/motion[\'"]\s*;',
                    'import { fadeIn, slideUp, stagger } from "@/components/sections/motion";', t)
        t2 = re.sub(r'import\s+\*\s+as\s+\w+\s+from\s+[\'"]@/components/sections/motion[\'"]\s*;',
                    'import { fadeIn, slideUp, stagger } from "@/components/sections/motion";', t2)
        t2 = re.sub(r'([A-Za-z_][A-Za-z0-9_]*)\.(fadeIn|slideUp|stagger)\b', r'\2', t2)
        if t2!=t: p.write_text(t2, encoding="utf-8"); print(f"[codex] rewrote motion imports in {p}"); changed+=1
    return changed

def ensure_dep_installed(root: Path, pkg: str) -> bool:
    res = run(["npm","ls",pkg,"--depth=0"], cwd=str(root))
    if res.returncode!=0 or "missing" in res.stdout or "(empty)" in res.stdout:
        out = run(["npm","install",pkg,"--no-audit","--no-fund","--legacy-peer-deps"], cwd=str(root))
        print(out.stdout); return True
    return False

def auto_repair_from_logs(root: Path, html: str, logs: List[str]) -> bool:
    joined = "\n".join(logs) + "\n" + (html or "")
    changed = False
    if re.search(r"#default#(fadeIn|slideUp|stagger)", joined):
        ch1 = fix_motion_variants(root); ch2 = rewrite_motion_imports(root); changed = ch1 or ch2 or changed
    if 'The "use client" directive must be placed before other expressions' in joined:
        if enforce_use_client_first(root) > 0: changed=True
    m = re.search(r"Module not found: Can't resolve '([^']+)'", joined)
    if m:
        pkg = m.group(1).strip()
        if pkg in ("@radix-ui/react-slot","tailwind-merge","clsx"):
            if ensure_dep_installed(root, pkg): changed=True
    return changed

# -------------------- NPM install strategies --------------------
def npm_install_with_strategies(root: Path) -> Tuple[bool, str]:
    for args in [
        ["npm","install","--no-audit","--no-fund"],
        ["npm","install","--no-audit","--no-fund","--legacy-peer-deps"],
        ["npm","install","--no-audit","--no-fund","--force"],
    ]:
        res = run(args, cwd=str(root)); print(res.stdout)
        if res.returncode==0 and "ERR!" not in res.stdout: return True, " ".join(args)
    return False, "npm install (all strategies failed)"

# -------------------- Runtime smoke --------------------
def _find_free_port(preferred: int = 4011) -> int:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", preferred)); return preferred
    except OSError:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM); s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]; s.close(); return port

def _popen_stream_reader(proc: subprocess.Popen, outq: "queue.Queue[str]") -> None:
    try:
        for line in iter(proc.stdout.readline, ""):
            if not line: break
            outq.put(line.rstrip("\n"))
    except Exception: pass
    finally: outq.put("__PROC_STREAM_EOF__")

def start_next_server(root: Path, port: int) -> Tuple[subprocess.Popen, "queue.Queue[str]"]:
    env = os.environ.copy()
    cmd = ["npm","run","start","--","-p",str(port)]
    proc = subprocess.Popen(cmd, cwd=str(root), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    q: "queue.Queue[str]" = queue.Queue()
    t = threading.Thread(target=_popen_stream_reader, args=(proc,q), daemon=True); t.start()
    return proc, q

def stop_next_server(proc: subprocess.Popen):
    try:
        proc.terminate()
        try: proc.wait(timeout=8)
        except subprocess.TimeoutExpired: proc.kill()
    except Exception: pass

def _drain_logs(q: "queue.Queue[str]", limit: int = 400) -> List[str]:
    lines: List[str] = []
    while True:
        try: item = q.get_nowait()
        except queue.Empty: break
        if item == "__PROC_STREAM_EOF__": break
        lines.append(item)
    return lines[-limit:]

def fetch(url: str, timeout: float = 8.0) -> Tuple[int, str]:
    try:
        r = requests.get(url, timeout=timeout); return r.status_code, r.text
    except Exception as e:
        return 0, f"__REQUEST_ERROR__: {e}"

def smoke_and_heal(root: Path, brief: str, plan: Dict[str, Any], max_rounds: int = 3) -> bool:
    port = _find_free_port(4011)
    for round_idx in range(1, max_rounds+1):
        print(f"[codex] Smoke run (round {round_idx}) on port {port}…")
        proc, logq = start_next_server(root, port)
        url = f"http://127.0.0.1:{port}/"
        time.sleep(2.0)
        status, html = fetch(url, timeout=10)
        time.sleep(1.0); logs = _drain_logs(logq); stop_next_server(proc)

        if status == 200:
            # Contract: check for SSR markers in raw HTML
            present = sum(1 for tid in KEY_TESTIDS if tid in (html or ""))
            if present >= MIN_SECTIONS:
                print("[codex] Smoke passed: 200 OK and SSR sections present."); return True
            print("[codex] 200 OK but SSR markers missing — enforcing contract with AI patch…")
            contract = contract_text(plan.get("brand","Brand"), plan)
            fix = codex_enforce_contract(contract, list_files(root), html_snippet=html or "", build_log="\n".join(logs))
            patched = 0
            for f in fix.get("files", []) or []:
                write_text(safe_rel_path(root, f.get("path","")), f.get("contents","")); patched += 1
            if patched:
                sanitize_package_json(root); npm_install_with_strategies(root)
                b = run(["npm","run","build"], cwd=str(root)); print(b.stdout)
                if b.returncode != 0: continue
                # Loop will restart server
                continue
            else:
                print("[codex] Contract patch returned no changes.")
        # Try deterministic fixes first
        if auto_repair_from_logs(root, html or "", logs):
            print("[codex] Applied deterministic fixes -> reinstall & rebuild…")
            sanitize_package_json(root); npm_install_with_strategies(root)
            b = run(["npm","run","build"], cwd=str(root)); print(b.stdout)
            if b.returncode != 0: continue
            continue

        # LLM-driven general patch (fallback)
        print("[codex] Asking Codex to patch based on server output…")
        fix = codex_fix(("SERVER_LOGS:\n"+"\n".join(logs)+"\n\nHTML_SNIPPET:\n"+(html or "")[:2000]), list_files(root))
        patched = 0
        for f in fix.get("files", []) or []:
            write_text(safe_rel_path(root, f.get("path","")), f.get("contents","")); patched += 1
        if patched:
            sanitize_package_json(root); npm_install_with_strategies(root)
            b = run(["npm","run","build"], cwd=str(root)); print(b.stdout)
            if b.returncode != 0: continue
        else:
            print("[codex] LLM returned no patches.")
    return False

# -------------------- UI Elevation (AI) --------------------
def elevate_ui_if_needed(root: Path, brief: str, plan: Dict[str, Any]) -> bool:
    q = analyze_home_quality(root)
    if not q.get("looks_basic", True):
        print("[codex] UI quality OK."); return False
    print(f"[codex] UI looks basic (sections={q['sections']}, score={q['score']}). Running AI elevate pass…")
    targets: Dict[str,str] = {}
    for rel in [
        "app/page.tsx","components/site/header.tsx","components/site/footer.tsx",
        "components/ui/button.tsx","components/ui/card.tsx","components/ui/badge.tsx",
        "components/ui/accordion.tsx","components/ui/input.tsx","components/ui/textarea.tsx","components/ui/label.tsx",
        "tailwind.config.mjs","app/layout.tsx"
    ]:
        p = root / rel
        if p.exists(): targets[rel] = _read(p)
    if not targets:
        print("[codex] No targets available for elevate pass."); return False
    patch = codex_elevate_ui(brief, plan, targets)
    changed = 0
    for f in patch.get("files", []) or []:
        write_text(safe_rel_path(root, f.get("path","")), f.get("contents","")); changed += 1
    if changed: print(f"[codex] Elevate pass updated {changed} file(s)."); return True
    print("[codex] Elevate pass returned no changes."); return False

# -------------------- Pre-build contract enforcement --------------------
def prebuild_contract_gate(root: Path, plan: Dict[str, Any], max_rounds: int = 2) -> None:
    # If markers are missing in code (not runtime), ask Codex to patch BEFORE install/build.
    for r in range(max_rounds):
        q = analyze_home_quality(root)
        if q["sections"] >= MIN_SECTIONS:
            print("[codex] Contract gate passed at source level."); return
        print(f"[codex] Contract gate missing sections (found={q['sections']}, need={MIN_SECTIONS}). AI patch round {r+1}…")
        contract = contract_text(plan.get("brand","Brand"), plan)
        fix = codex_enforce_contract(contract, list_files(root))
        patched = 0
        for f in fix.get("files", []) or []:
            write_text(safe_rel_path(root, f.get("path","")), f.get("contents","")); patched += 1
        if patched == 0:
            print("[codex] Contract patch returned no changes at source level.")
            break

# -------------------- Main flow --------------------
def main() -> int:
    brief = input("Short brief (e.g., 'Instapharm medicine delivery app'):\n> ").strip()
    if not brief:
        print("Brief cannot be empty.", file=sys.stderr); return 2

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ROOT = Path(f"codex_site_{ts}"); ensure_dir(ROOT)
    print(f"[codex] project: {ROOT}")

    # 1) PLAN
    plan = plan_from_brief(brief)
    brand = plan.get("brand","Brand")
    prompts = plan.get("image_prompts", []) or []
    print(f"[codex] plan brand: {brand}")

    # 2) SCAFFOLD
    scaffold = scaffold_from_plan(brief, plan)
    files = scaffold.get("files", []) or []
    images = scaffold.get("images", []) or []
    extra_install = scaffold.get("npm_install", []) or []
    if not files:
        print("[codex] LLM returned no files — aborting.", file=sys.stderr); return 3

    for f in files:
        rel = f.get("path","").strip(); content=f.get("contents","")
        if not rel: continue
        write_text(safe_rel_path(ROOT, rel), content)

    ensure_app_globals_css(ROOT); ensure_layout_imports_css(ROOT); ensure_tsconfig_paths(ROOT)
    sanitize_package_json(ROOT)

    # 2.5) Images
    pub_dir = ROOT / "public"; ensure_dir(pub_dir)
    if images:
        for img in images:
            rel = (img.get("path","") or "public/hero.png").strip()
            out = safe_rel_path(ROOT, rel)
            if not str(out).startswith(str(pub_dir)): out = pub_dir / Path(rel).name
            prompt = img.get("prompt", f"{brand} hero"); gen_image(prompt, out)
    else:
        for name, pmt in zip(["hero.png","feature1.png","feature2.png","feature3.png"],
                             (prompts + [f"{brand} hero", f"{brand} feature 1", f"{brand} feature 2", f"{brand} feature 3"])[:4]):
            gen_image(pmt, pub_dir / name)

    # Deterministic pre-build hardening (safe; no UI templates)
    fix_motion_variants(ROOT); rewrite_motion_imports(ROOT); enforce_use_client_first(ROOT)

    # 3) Pre-build AI contract gate (no hard-coded skeleton)
    prebuild_contract_gate(ROOT, plan, max_rounds=2)

    # 4) Install
    if not which("npm"):
        print(f"[codex] npm not found. Next:\n  cd {ROOT}\n  npm install\n  npm run dev")
        return 0
    print("[codex] Installing dependencies…")
    ok, method = npm_install_with_strategies(ROOT)
    if not ok:
        print("[codex] NPM install failed; retrying after re-align.")
        sanitize_package_json(ROOT); ok, method = npm_install_with_strategies(ROOT)
    if not ok:
        print("[codex] Cannot install dependencies.", file=sys.stderr); return 4
    print(f"[codex] deps installed via: {method}")

    for pkg in extra_install:
        out2 = run(["npm","install",pkg,"--no-audit","--no-fund","--legacy-peer-deps"], cwd=str(ROOT))
        print(out2.stdout)

    # 5) Build
    print("[codex] Building…")
    b = run(["npm","run","build"], cwd=str(ROOT)); print(b.stdout)
    success = b.returncode == 0 and "Failed to compile" not in b.stdout and "Build failed" not in b.stdout
    if not success and "next: command not found" in b.stdout:
        print("[codex] next CLI not found; attempting npx fallback…")
        b = run(["npx","--yes",f"next@{NEXT_VER}","build","--no-lint"], cwd=str(ROOT)); print(b.stdout)
        success = b.returncode == 0 and "Failed to compile" not in b.stdout and "Build failed" not in b.stdout

    # 6) Self-heal builds (AI patch rounds)
    attempts = 0
    while not success and attempts < 3:
        attempts += 1
        print(f"[codex] Build failed — AI patch round {attempts}…")
        fix = codex_fix(b.stdout, list_files(ROOT))
        patched = 0
        for f in fix.get("files", []) or []:
            write_text(safe_rel_path(ROOT, f.get("path","")), f.get("contents","")); patched += 1
        if patched == 0:
            # Also attempt contract patch in case failure due to SSR structure
            contract = contract_text(brand, plan)
            fix2 = codex_enforce_contract(contract, list_files(ROOT), build_log=b.stdout)
            for f in fix2.get("files", []) or []:
                write_text(safe_rel_path(ROOT, f.get("path","")), f.get("contents","")); patched += 1
        if patched:
            sanitize_package_json(ROOT); npm_install_with_strategies(ROOT)
            b = run(["npm","run","build"], cwd=str(ROOT)); print(b.stdout)
            success = b.returncode == 0 and "Failed to compile" not in b.stdout and "Build failed" not in b.stdout
        else:
            print("[codex] AI returned no patches."); break

    if not success:
        ensure_tsconfig_paths(ROOT); ensure_app_globals_css(ROOT)
        print("[codex] Final rebuild attempt…")
        b = run(["npm","run","build"], cwd=str(ROOT)); print(b.stdout)
        success = b.returncode == 0 and "Failed to compile" not in b.stdout and "Build failed" not in b.stdout
    if not success:
        print("\n[codex] ❌ Build still failing. See logs above."); return 5

    # 7) UI Elevation (optional, then rebuild if changed)
    changed = elevate_ui_if_needed(ROOT, brief, plan)
    if changed:
        sanitize_package_json(ROOT); npm_install_with_strategies(ROOT)
        b = run(["npm","run","build"], cwd=str(ROOT)); print(b.stdout)
        if b.returncode != 0:
            print("\n[codex] ❌ Build failed after UI elevate."); return 5

    # 8) Runtime smoke + AI contract enforcement
    if smoke_and_heal(ROOT, brief, plan, max_rounds=3):
        print("\n[codex] ✅ Ready: build + runtime smoke passed.")
        print(f"[codex] Run dev server:\n  cd {ROOT}\n  npm run dev")
        return 0

    print("\n[codex] ❌ Runtime smoke failed after auto-repairs.")
    return 6

# -------------------- Entry --------------------
if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)