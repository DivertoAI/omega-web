#!/usr/bin/env python3
"""
Agent Next Pro — self-building Next.js generator (no prewritten templates)
USING OpenAI Agents (Assistants API). Requests GPT-5 by default but *automatically
falls back* to a supported model (gpt-4o) when GPT-5 isn’t available for Agents.

Workflow:
1) Agent plans from your brief (JSON).
2) Agent returns ALL project files as JSON (no local templates).
3) Script writes files, generates images, installs deps, builds.
4) If build fails, script sends logs + file index back to the agent for patches and retries.

Stability/Self-healing improvements in this edition:
- Assistants fallback: if model=GPT-5 unsupported for Agents, auto-use gpt-4o.
- Uses response_format JSON with Agents so outputs are machine-parsable.
- package.json sanitizer: fixes invalid semver (e.g., "^^1.33.0"), injects required deps/scripts,
  removes risky extras (contentlayer), and pins sane versions.
- TS/TSX normalizer: fixes accidental double curlies (`{{` / `}}`) in generated files.
- Robust npm install: uses --no-audit --no-fund, retries with cache clean on failure,
  sensible timeouts to avoid “stuck” situations.

Required:
  export OPENAI_API_KEY=...

Optional:
  export OPENAI_MODEL=gpt-5
  export OPENAI_IMAGE_MODEL=gpt-image-1

Run:
  python3 agent_next_pro.py
"""

import os, re, json, base64, shutil, subprocess, sys, time, signal
from pathlib import Path
from datetime import datetime

import requests
from dotenv import load_dotenv
from openai import OpenAI

# ------------- Setup -------------
load_dotenv()
API_KEY = os.getenv("OPENAI_API_KEY")
if not API_KEY:
    raise RuntimeError("OPENAI_API_KEY not set in env or .env")

PREF_MODEL = os.getenv("OPENAI_MODEL", "gpt-5")         # will gracefully fallback if unsupported in Agents
IMAGE_MODEL = os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-1")

client = OpenAI(api_key=API_KEY)

# ------------- Utils -------------
def which(cmd: str) -> bool:
    return shutil.which(cmd) is not None

def run(cmd, cwd=None, timeout=None, check=False, env=None):
    """Run a command and capture output, with optional timeout (seconds)."""
    print(f"[agent:pro] $ {' '.join(cmd)}")
    try:
        return subprocess.run(
            cmd,
            cwd=cwd,
            check=check,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            env=env,
        )
    except subprocess.TimeoutExpired as e:
        print(f"[agent:pro] ⏱️ command timed out after {timeout}s: {' '.join(cmd)}")
        # Try to kill any subtree if possible (best-effort)
        try:
            if e.stdout:
                print(e.stdout)
        finally:
            return subprocess.CompletedProcess(cmd, returncode=124, stdout=e.stdout or "")

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def write_bytes(path: Path, data: bytes):
    ensure_dir(path.parent)
    path.write_bytes(data)
    print(f"[agent:pro] wrote: {path}")

def write_text(path: Path, text: str):
    ensure_dir(path.parent)
    text = text.replace("\r\n", "\n")
    path.write_text(text, encoding="utf-8")
    print(f"[agent:pro] wrote: {path}")

def strip_fences(s: str) -> str:
    s = s.strip()
    s = re.sub(r"^```(?:json|javascript|ts|tsx|text)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```$", "", s)
    return s.strip()

def parse_json(s: str) -> dict:
    s = strip_fences(s)
    start, end = s.find("{"), s.rfind("}")
    if start != -1 and end != -1:
        s = s[start:end+1]
    return json.loads(s)

def list_files(root: Path) -> list:
    files = []
    for p in root.rglob("*"):
        if p.is_file():
            rel = str(p.relative_to(root))
            if rel.startswith("node_modules") or rel.startswith(".next"):
                continue
            if p.stat().st_size > 200_000:
                continue
            try:
                content = p.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                content = ""
            files.append({"path": rel, "bytes": p.stat().st_size, "content_snippet": content[:4000]})
    return files

def gen_image(prompt: str, out_path: Path, size: str = "1024x1024") -> bool:
    try:
        resp = client.images.generate(model=IMAGE_MODEL, prompt=prompt, size=size, n=1)
        item = resp.data[0]
        b64 = getattr(item, "b64_json", None)
        url = getattr(item, "url", None)
        if b64:
            write_bytes(out_path, base64.b64decode(b64)); return True
        if url:
            r = requests.get(url, timeout=60); r.raise_for_status()
            write_bytes(out_path, r.content); return True
        raise RuntimeError("No b64_json or url in image response.")
    except Exception as e:
        print(f"[agent:pro] image generation failed: {e}")
        return False

# ------------- File Normalizers -------------
SAFE_VERSION_PINS = {
    # core
    "next": "latest",
    "react": "18.3.1",
    "react-dom": "18.3.1",
    "typescript": "5.4.5",
    # tooling
    "eslint": "8.57.0",
    "eslint-config-next": "latest",
    "tailwindcss": "3.4.10",
    "postcss": "8.4.38",
    "autoprefixer": "10.4.19",
    "@types/node": "20.11.30",
    "@types/react": "18.2.66",
    "@types/react-dom": "18.2.22",
    "@tailwindcss/forms": "0.5.7",
    "@tailwindcss/typography": "0.5.13",
    # tests
    "vitest": "2.0.5",
    "jsdom": "25.0.1",
    "@testing-library/react": "16.0.0",
    "@testing-library/jest-dom": "6.4.8",
    "@playwright/test": "1.47.2",
    # misc
    "clsx": "2.1.1",
    "tailwind-merge": "2.5.2",
    "framer-motion": "11.2.6",
    "zod": "3.23.8",
    "lucide-react": "0.452.0",
}

BAD_PACKAGES = {"contentlayer", "next-contentlayer", "@contentlayer/core", "markdown-wasm"}

def _norm_semver(v: str) -> str:
    if not isinstance(v, str): return "latest"
    v = v.strip()
    v = v.replace("^^", "^").replace("~~", "~")
    if v.startswith(("git+", "file:", "http://", "https://")):  # allow non-semver
        return v
    if re.match(r"^[~^]?\d+\.\d+(\.\d+)?$", v):
        return v
    return SAFE_VERSION_PINS.get(v, "latest")  # fallback or keep if known key was mistakenly in value

def sanitize_package_json(path: Path):
    if not path.exists(): return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return
    deps = data.get("dependencies", {}) or {}
    dev = data.get("devDependencies", {}) or {}
    # remove problematic packages entirely
    for bad in BAD_PACKAGES:
        deps.pop(bad, None)
        dev.pop(bad, None)
    # ensure essentials
    for k, v in [("next","latest"), ("react","18.3.1"), ("react-dom","18.3.1")]:
        if k not in deps:
            deps[k] = v
    # normalize all versions + pin known tools
    for bucket in (deps, dev):
        for k in list(bucket.keys()):
            pinned = SAFE_VERSION_PINS.get(k)
            bucket[k] = pinned if pinned else _norm_semver(bucket[k])
    data["dependencies"] = deps
    data["devDependencies"] = dev
    # scripts
    scripts = data.get("scripts", {}) or {}
    scripts.setdefault("dev","next dev")
    scripts.setdefault("build","next build")
    scripts.setdefault("start","next start")
    scripts.setdefault("lint","next lint")
    scripts.setdefault("type-check","tsc --noEmit")
    scripts.setdefault("test","vitest run")
    scripts.setdefault("test:ui","vitest")
    scripts.setdefault("test:e2e","playwright test")
    data["scripts"] = scripts
    # name/version/private
    data.setdefault("version","1.0.0")
    data.setdefault("private", True)
    if "name" not in data or not data["name"]:
        data["name"] = "next-pro"
    # write back
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print("[agent:pro] sanitized package.json")

def normalize_tsx_curly(root: Path):
    changed = 0
    for p in root.rglob("*.tsx"):
        try:
            txt = p.read_text(encoding="utf-8")
        except Exception:
            continue
        fixed = txt.replace("{{", "{").replace("}}", "}")
        if fixed != txt:
            p.write_text(fixed, encoding="utf-8")
            changed += 1
    if changed:
        print(f"[agent:pro] normalized curly braces in {changed} TSX file(s)")

def ensure_tsconfig_paths(root: Path):
    ts = root / "tsconfig.json"
    if not ts.exists(): return
    try:
        data = json.loads(ts.read_text(encoding="utf-8"))
        co = data.setdefault("compilerOptions", {})
        co.setdefault("baseUrl",".")
        paths = co.setdefault("paths", {})
        if "@/*" not in paths:
            paths["@/*"] = ["./*"]
            ts.write_text(json.dumps(data, indent=2), encoding="utf-8")
            print("[agent:pro] added tsconfig paths alias @/*")
    except Exception:
        pass

# ------------- Agents (Assistants API) helpers -------------
_ASSISTANT_ID = None
_ASSISTANT_MODEL = None

def _create_or_get_assistant() -> str:
    global _ASSISTANT_ID, _ASSISTANT_MODEL
    if _ASSISTANT_ID:
        return _ASSISTANT_ID

    preferred = PREF_MODEL
    try:
        assistant = client.beta.assistants.create(
            model=preferred,
            name="Next Pro Builder",
            instructions=(
                "You are a senior Next.js/Tailwind/TypeScript engineer. "
                "When asked for a plan/scaffold/patch, return STRICT JSON only. "
                "Never wrap in code fences, never include commentary outside JSON."
            ),
        )
        _ASSISTANT_ID = assistant.id
        _ASSISTANT_MODEL = preferred
        return _ASSISTANT_ID
    except Exception as e:
        # Fallback to a supported Agents model
        fallback = "gpt-4o"
        print(f"[agent:pro] assistants model '{preferred}' unsupported; using '{fallback}' instead.")
        assistant = client.beta.assistants.create(
            model=fallback,
            name="Next Pro Builder",
            instructions=(
                "You are a senior Next.js/Tailwind/TypeScript engineer. "
                "When asked for a plan/scaffold/patch, return STRICT JSON only. "
                "Never wrap in code fences, never include commentary outside JSON."
            ),
        )
        _ASSISTANT_ID = assistant.id
        _ASSISTANT_MODEL = fallback
        return _ASSISTANT_ID

def agent_json(prompt: str) -> dict:
    """Send a prompt to the Assistant and parse JSON from its final message."""
    assistant_id = _create_or_get_assistant()
    # NOTE: Assistants API is deprecated, but kept here because you explicitly asked for agents.
    thread = client.beta.threads.create()
    client.beta.threads.messages.create(
        thread_id=thread.id,
        role="user",
        content=prompt,
    )
    run_obj = client.beta.threads.runs.create(
        thread_id=thread.id,
        assistant_id=assistant_id,
        response_format={"type": "json_object"},
    )

    # Poll synchronously
    while True:
        run_obj = client.beta.threads.runs.retrieve(thread_id=thread.id, run_id=run_obj.id)
        if run_obj.status in ("completed", "failed", "cancelled", "expired"):
            break
        if run_obj.status == "requires_action":
            raise RuntimeError("Agent requested tool action unexpectedly.")
        time.sleep(0.6)

    if run_obj.status != "completed":
        raise RuntimeError(f"Agent run did not complete: {run_obj.status}")

    msgs = client.beta.threads.messages.list(thread_id=thread.id, order="desc", limit=1)
    if not msgs.data:
        raise RuntimeError("Agent returned no messages.")
    parts = msgs.data[0].content
    text = ""
    for p in parts:
        if getattr(p, "type", "") == "text" and hasattr(p, "text") and p.text:
            text += p.text.value
    if not text:
        raise RuntimeError("Agent returned no text content.")
    try:
        return parse_json(text)
    except Exception as e:
        raise RuntimeError(f"Could not parse agent JSON: {e}\nRaw:\n{text[:1200]}")

# ------------- Agent prompts -------------
SYSTEM_REQUIREMENTS = """
Constraints / expectations:
- Next.js App Router + TypeScript.
- Tailwind + @tailwindcss/forms + @tailwindcss/typography.
- Framer Motion animations via a client-only component (avoid SSR issues).
- Use TS path alias "@/..." via tsconfig paths and baseUrl ".".
- API /api/contact with Zod schema; only validate and return JSON.
- i18n: messages in en and hi, selected by ?lang= query param.
- SEO metadata via exported `metadata` in layout; OG/Twitter images use /public/hero.png.
- robots.ts + sitemap.ts per Next's MetadataRoute types.
- Security headers in next.config.mjs (headers()).
- Keep deps minimal; avoid contentlayer/markdown-wasm/etc.
- Do NOT include any commentary in file contents. Production-quality code only.
""".strip()

def plan_from_brief(brief: str) -> dict:
    prompt = f"""
Given this product brief:

{brief}

Return STRICT JSON with:
- brand: short product/app name
- tagline: one-sentence value prop
- palette: {{ "bg":"#0b0f1a","fg":"#e6eefc","primary":"#3b82f6","accent":"#22d3ee" }} (tweak if needed)
- image_prompts: array of up to 4 prompts (hero first) for AI images
- notes: short list of key differentiators
JSON only.
""".strip()
    return agent_json(prompt)

def scaffold_files(brief: str, plan: dict) -> dict:
    must_files = [
        "package.json",
        "next.config.mjs",
        "tsconfig.json",
        "postcss.config.mjs",
        "tailwind.config.mjs",
        "next-env.d.ts",
        "styles/globals.css",
        "app/layout.tsx",
        "app/page.tsx",
        "app/robots.ts",
        "app/sitemap.ts",
        "app/api/contact/route.ts",
        "components/ui/button.tsx",
        "components/ui/card.tsx",
        "components/ui/badge.tsx",
        "lib/utils.ts",
        "i18n/messages.ts",
        ".eslintrc.json",
        ".prettierrc",
        "playwright.config.ts",
        "tests/unit/utils.test.tsx",
        "tests/e2e/home.spec.ts",
        "vercel.json",
        ".github/workflows/ci.yml"
    ]
    prompt = f"""
Brief:
{brief}

Plan (JSON):
{json.dumps(plan, indent=2)}

{SYSTEM_REQUIREMENTS}

Generate STRICT JSON with keys:
- files: array of objects: {{ "path": "<relative path>", "contents": "<file text>" }}
  * MUST include, at minimum, these paths:
    - {", ".join(must_files)}
  * You may include more files if helpful (e.g., small UI primitives, animations bridge).
- images: optional array of objects: {{ "path": "<public/..png>", "prompt": "<image prompt>" }}
  * If omitted, assume hero at public/hero.png and 3 features at public/feature1.png..3
- npm_install: optional array of extra packages to install (besides those in package.json)
Rules:
- JSON only (no fences, no commentary).
- Ensure valid TS/TSX (avoid curly brace escaping mistakes).
""".strip()
    return agent_json(prompt)

def llm_fix(build_log: str, file_index: list) -> dict:
    index_text = json.dumps(file_index, ensure_ascii=False)[:120000]
    prompt = f"""
Our Next.js build failed. Here is the combined build log:

<<<BUILD_LOG_START>>>
{build_log}
<<<BUILD_LOG_END>>>

Here is an index of files (path + first 4k chars):

<<<FILE_INDEX_START>>>
{index_text}
<<<FILE_INDEX_END>>>

Return STRICT JSON with:
- files: optional array of full replacements: {{ "path": "<relative path>", "contents": "<full file text>" }}
- notes: brief bullet points describing fixes
Rules:
- Provide complete file contents (not diffs).
- Only include files you want to replace.
- No commentary outside JSON.
""".strip()
    return agent_json(prompt)

# ------------- Main flow -------------
if __name__ == "__main__":
    brief = input("Short brief (e.g., 'Instapharm medicine delivery app'):\n> ").strip()
    if not brief:
        raise RuntimeError("Brief cannot be empty.")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ROOT = Path(f"next_pro_{ts}")
    ensure_dir(ROOT)

    print(f"[agent:pro] project: {ROOT}")

    # 1) Plan (agent)
    plan = plan_from_brief(brief)
    brand = plan.get("brand", "Brand")
    image_prompts = plan.get("image_prompts", [])
    print(f"[agent:pro] plan brand: {brand}")

    # 2) Scaffold (agent returns all files)
    scaffold = scaffold_files(brief, plan)
    files = scaffold.get("files", [])
    images = scaffold.get("images", [])
    extra_install = scaffold.get("npm_install", [])

    if not files:
        raise SystemExit("[agent:pro] No files returned by the agent. Aborting.")

    # 3) Write files
    for f in files:
        path = ROOT / f["path"]
        write_text(path, f["contents"])

    # 3b) Normalize generated sources (pre-install safety nets)
    sanitize_package_json(ROOT / "package.json")
    ensure_tsconfig_paths(ROOT)
    normalize_tsx_curly(ROOT)

    # 4) Images
    if images:
        for img in images:
            out = ROOT / img["path"]
            prompt = img.get("prompt", f"{brand} hero")
            gen_image(prompt, out)
    else:
        ensure_dir(ROOT / "public")
        # fall back to plan prompts if provided
        defaults = (image_prompts[:4] + [
            f"{brand} product hero", f"{brand} feature illustration 1",
            f"{brand} feature illustration 2", f"{brand} feature illustration 3"
        ])[:4]
        names = ["hero.png", "feature1.png", "feature2.png", "feature3.png"]
        for pmt, name in zip(defaults, names):
            gen_image(pmt, ROOT / f"public/{name}")

    # 5) npm install (robust)
    if not which("npm"):
        print(f"[agent:pro] npm not found. Next steps:\n  cd {ROOT}\n  npm install\n  npm run dev")
        sys.exit(0)

    print("[agent:pro] Installing dependencies…")
    env = os.environ.copy()
    env.setdefault("CI", "1")
    r = run(["npm","install","--no-audit","--no-fund"], cwd=str(ROOT), timeout=900, env=env)
    print(r.stdout)
    if r.returncode != 0:
        print("[agent:pro] npm install failed — retrying after cache clean…")
        run(["npm","cache","clean","--force"], cwd=str(ROOT), timeout=120, env=env)
        r2 = run(["npm","install","--no-audit","--no-fund","--loglevel=warn"], cwd=str(ROOT), timeout=900, env=env)
        print(r2.stdout)
        if r2.returncode != 0:
            raise SystemExit("[agent:pro] npm install failed again. See log above.")

    for pkg in extra_install or []:
        rr = run(["npm","install", pkg, "--no-audit","--no-fund"], cwd=str(ROOT), timeout=600, env=env)
        print(rr.stdout)

    # 6) Build
    print("[agent:pro] Building…")
    b = run(["npm","run","build"], cwd=str(ROOT), timeout=900, env=env)
    print(b.stdout)
    success = b.returncode == 0

    # 7) Self-heal (up to 2 rounds)
    attempts = 0
    while not success and attempts < 2:
        attempts += 1
        print(f"[agent:pro] Build failed — attempting agent patch round {attempts}…")
        index = list_files(ROOT)
        fix = llm_fix(b.stdout, index)
        patched = 0
        for f in fix.get("files", []):
            path = ROOT / f["path"]
            write_text(path, f["contents"])
            patched += 1
        if patched == 0:
            print("[agent:pro] Agent returned no patches; stopping.")
            break
        # Re-normalize after patches
        sanitize_package_json(ROOT / "package.json")
        ensure_tsconfig_paths(ROOT)
        normalize_tsx_curly(ROOT)

        print("[agent:pro] Re-installing after patches…")
        r2 = run(["npm","install","--no-audit","--no-fund"], cwd=str(ROOT), timeout=900, env=env)
        print(r2.stdout)
        if r2.returncode != 0:
            print("[agent:pro] npm install failed post-patch; retrying once…")
            run(["npm","cache","clean","--force"], cwd=str(ROOT), timeout=120, env=env)
            r3 = run(["npm","install","--no-audit","--no-fund"], cwd=str(ROOT), timeout=900, env=env)
            print(r3.stdout)

        print("[agent:pro] Rebuilding…")
        b = run(["npm","run","build"], cwd=str(ROOT), timeout=900, env=env)
        print(b.stdout)
        success = b.returncode == 0

    if success:
        print(f"\n[agent:pro] ✅ Build succeeded.")
        print(f"[agent:pro] Run dev server:\n  cd {ROOT}\n  npm run dev")
    else:
        raise SystemExit("\n[agent:pro] ❌ Build still failing after automated fixes. See logs above.")