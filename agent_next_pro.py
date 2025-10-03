#!/usr/bin/env python3
"""
Agent Next Pro — self-building Next.js generator (no prewritten templates)
USING OpenAI Agents (Assistants API). Will try model = gpt-5, but will
auto-fallback to a supported Assistants model if needed (e.g. gpt-4o).

Workflow:
1) Agent plans from your brief (JSON).
2) Agent returns ALL project files as JSON (no local templates).
3) Script writes files, generates images, installs deps, builds.
4) If build fails, script sends logs + file index back to the agent for patches and retries.

Required:
  export OPENAI_API_KEY=...

Optional:
  export OPENAI_MODEL=gpt-5          # your desired model for the Assistant (will fallback if unsupported)
  export OPENAI_IMAGE_MODEL=gpt-image-1

Run:
  python3 agent_next_pro.py
"""

import os, re, json, base64, shutil, subprocess, sys, time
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

# Ask for GPT-5 by default (per your request), but we'll gracefully fallback if Assistants API rejects it.
PREFERRED_MODEL = os.getenv("OPENAI_MODEL", "gpt-5")
ASSISTANTS_FALLBACKS = ["gpt-4o", "gpt-4o-mini"]  # tried if preferred fails
IMAGE_MODEL = os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-1")

client = OpenAI(api_key=API_KEY)

def which(cmd: str) -> bool:
    return shutil.which(cmd) is not None

def run(cmd, cwd=None, check=False):
    print(f"[agent:pro] $ {' '.join(cmd)}")
    return subprocess.run(cmd, cwd=cwd, check=check, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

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

# ------------- Agents (Assistants API) helpers -------------
_ASSISTANT_ID = None
_ASSISTANT_MODEL_USED = None  # track which model we actually used after fallback

def _create_or_get_assistant() -> str:
    """Create an Assistant using the preferred model, falling back if Assistants API rejects it."""
    global _ASSISTANT_ID, _ASSISTANT_MODEL_USED
    if _ASSISTANT_ID:
        return _ASSISTANT_ID

    models_to_try = [PREFERRED_MODEL] + [m for m in ASSISTANTS_FALLBACKS if m != PREFERRED_MODEL]
    last_err = None
    for m in models_to_try:
        try:
            assistant = client.beta.assistants.create(
                model=m,
                name="Next Pro Builder",
                instructions=(
                    "You are a senior Next.js/Tailwind/TypeScript engineer. "
                    "When asked for a plan/scaffold/patch, return STRICT JSON only. "
                    "Never wrap in code fences, never include commentary outside JSON."
                ),
                tools=[],
            )
            _ASSISTANT_ID = assistant.id
            _ASSISTANT_MODEL_USED = m
            if m != PREFERRED_MODEL:
                print(f"[agent:pro] assistants model '{PREFERRED_MODEL}' unsupported; using '{m}' instead.")
            else:
                print(f"[agent:pro] assistants model: {m}")
            return _ASSISTANT_ID
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"Could not create assistant with any model ({models_to_try}). Last error: {last_err}")

def agent_json(prompt: str) -> dict:
    """Send a prompt to the Assistant and parse JSON from its final message."""
    assistant_id = _create_or_get_assistant()
    thread = client.beta.threads.create()
    client.beta.threads.messages.create(
        thread_id=thread.id,
        role="user",
        content=prompt,
    )
    run_obj = client.beta.threads.runs.create(
        thread_id=thread.id,
        assistant_id=assistant_id,
        response_format={"type": "json_object"},  # request strict JSON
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
        raise RuntimeError(f"Could not parse agent JSON: {e}\nRaw:\n{text[:1000]}")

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
- Ensure it builds on Next.js 14+.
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

    # 4) Images
    if images:
        for img in images:
            out = ROOT / img["path"]
            prompt = img.get("prompt", f"{brand} hero")
            gen_image(prompt, out)
    else:
        ensure_dir(ROOT / "public")
        # fall back to plan prompts if provided
        defaults = image_prompts[:4] + [
            f"{brand} product hero", f"{brand} feature illustration 1",
            f"{brand} feature illustration 2", f"{brand} feature illustration 3"
        ]
        names = ["hero.png", "feature1.png", "feature2.png", "feature3.png"]
        for pmt, name in zip(defaults, names):
            gen_image(pmt, ROOT / f"public/{name}")

    # 5) npm install
    if not which("npm"):
        print(f"[agent:pro] npm not found. Next steps:\n  cd {ROOT}\n  npm install\n  npm run dev")
        sys.exit(0)

    print("[agent:pro] Installing dependencies…")
    r = run(["npm","install"], cwd=str(ROOT))
    print(r.stdout)

    for pkg in extra_install:
        rr = run(["npm","install", pkg], cwd=str(ROOT))
        print(rr.stdout)

    # 6) Build
    print("[agent:pro] Building…")
    b = run(["npm","run","build"], cwd=str(ROOT))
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
        print("[agent:pro] Re-installing after patches…")
        r2 = run(["npm","install"], cwd=str(ROOT))
        print(r2.stdout)
        print("[agent:pro] Rebuilding…")
        b = run(["npm","run","build"], cwd=str(ROOT))
        print(b.stdout)
        success = b.returncode == 0

    if success:
        print(f"\n[agent:pro] ✅ Build succeeded.")
        print(f"[agent:pro] Run dev server:\n  cd {ROOT}\n  npm run dev")
    else:
        raise SystemExit("\n[agent:pro] ❌ Build still failing after automated fixes. See logs above.")