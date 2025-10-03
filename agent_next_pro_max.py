#!/usr/bin/env python3
"""
Agent Next Pro — self-building Next.js generator (no local templates)
Agentic workflow that is SDK-version tolerant + Runtime Doctor.

Flow:
1) Plan JSON from brief
2) Scaffold: agent returns ALL project files as JSON (no templates here)
3) Write files, generate images, npm install, build
4) Build self-heal: send logs + file index back for patch JSON, apply, retry
5) **Runtime Doctor (new):** start dev server, probe routes, collect 500/redbox logs,
   ask model for patches, apply, restart, re-probe (max 2 rounds)

Env:
  export OPENAI_API_KEY=...
  # Preferred models (auto-fallback order):
  export OPENAI_MODEL=gpt-5
  export OPENAI_IMAGE_MODEL=gpt-image-1
  # Toggle runtime doctor (default: 1)
  export RUNTIME_DOCTOR=1
  # Port for dev server (default: 3000)
  export PORT=3000

Run:
  python3 agent_next_pro_max.py
"""

import os, re, json, base64, shutil, subprocess, sys, time, threading, queue, signal
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, List, Tuple

import requests
from dotenv import load_dotenv
from openai import OpenAI

# -------------------- Setup --------------------
load_dotenv()
API_KEY = os.getenv("OPENAI_API_KEY")
if not API_KEY:
    raise RuntimeError("OPENAI_API_KEY not set in env or .env")

PREFERRED_MODELS: List[str] = [
    os.getenv("OPENAI_MODEL", "gpt-5"),
    "o3",
    "gpt-4o",
    "gpt-4o-mini",
]

IMAGE_MODEL = os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-1")
RUNTIME_DOCTOR_ENABLED = os.getenv("RUNTIME_DOCTOR", "1") != "0"
DEFAULT_PORT = int(os.getenv("PORT", "3000"))

client = OpenAI(api_key=API_KEY)

def which(cmd: str) -> bool:
    return shutil.which(cmd) is not None

def run(cmd, cwd=None, check=False):
    print(f"[agent:max] $ {' '.join(cmd)}")
    return subprocess.run(
        cmd, cwd=cwd, check=check, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def write_bytes(path: Path, data: bytes):
    ensure_dir(path.parent)
    path.write_bytes(data)
    print(f"[agent:max] wrote: {path}")

def write_text(path: Path, text: str):
    ensure_dir(path.parent)
    text = text.replace("\r\n", "\n")
    path.write_text(text, encoding="utf-8")
    print(f"[agent:max] wrote: {path}")

def strip_fences(s: str) -> str:
    s = s.strip()
    s = re.sub(r"^```(?:json|javascript|ts|tsx|text)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```$", "", s)
    return s.strip()

def parse_json(s: str) -> Dict[str, Any]:
    s = strip_fences(s)
    start, end = s.find("{"), s.rfind("}")
    if start != -1 and end != -1:
        s = s[start:end+1]
    return json.loads(s)

def list_files(root: Path, include_large: bool = False) -> List[Dict[str, Any]]:
    files: List[Dict[str, Any]] = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = str(p.relative_to(root))
        if rel.startswith("node_modules") or rel.startswith(".next"):
            continue
        if not include_large and p.stat().st_size > 200_000:
            continue
        try:
            content = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            content = ""
        files.append({"path": rel, "bytes": p.stat().st_size, "content_snippet": content[:4000]})
    return files

def list_tsx_focus(root: Path) -> List[Dict[str, Any]]:
    """Smaller index focusing on app/ and components/ TS/TSX files for runtime fixes."""
    focus: List[Dict[str, Any]] = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = str(p.relative_to(root))
        if not (rel.startswith("app/") or rel.startswith("components/")):
            continue
        if not (rel.endswith(".tsx") or rel.endswith(".ts")):
            continue
        if p.stat().st_size > 300_000:
            continue
        try:
            content = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            content = ""
        focus.append({"path": rel, "bytes": p.stat().st_size, "content_snippet": content[:4000]})
    return focus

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
        print(f"[agent:max] image generation failed: {e}")
        return False

# -------------------- Low-level OpenAI wrappers --------------------
def _extract_text_from_responses(resp: Any) -> str:
    text = getattr(resp, "output_text", None)
    if text:
        return text
    try:
        parts = []
        for block in getattr(resp, "output", []) or []:
            for c in getattr(block, "content", []) or []:
                if getattr(c, "type", "") == "output_text":
                    parts.append(getattr(c, "text", ""))
        return "".join(parts)
    except Exception:
        pass
    try:
        return json.dumps(resp.model_dump() if hasattr(resp, "model_dump") else {}, ensure_ascii=False)  # type: ignore
    except Exception:
        return ""

def _responses_call(model: str, prompt: str, response_format: Optional[Dict[str, Any]], max_output_tokens: Optional[int]) -> str:
    try:
        kwargs: Dict[str, Any] = {"model": model, "input": prompt}
        if response_format is not None:
            kwargs["response_format"] = response_format
        if max_output_tokens is not None:
            # Older SDKs use 'max_output_tokens'; some have 'max_tokens'
            kwargs["max_output_tokens"] = max_output_tokens
        resp = client.responses.create(**kwargs)  # type: ignore
        return _extract_text_from_responses(resp)
    except TypeError:
        # Fall back
        resp = client.responses.create(model=model, input=prompt)  # type: ignore
        return _extract_text_from_responses(resp)

def _chat_call(model: str, prompt: str, use_json_mode: bool) -> str:
    msgs = [
        {"role": "system", "content": "You are a senior Next.js/Tailwind/TypeScript engineer. Always answer with STRICT JSON only."},
        {"role": "user", "content": prompt},
    ]
    try:
        kwargs: Dict[str, Any] = {"model": model, "messages": msgs}
        if use_json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        resp = client.chat.completions.create(**kwargs)
        return resp.choices[0].message.content or ""
    except Exception:
        if use_json_mode:
            resp = client.chat.completions.create(model=model, messages=msgs)
            return resp.choices[0].message.content or ""
        raise

def _try_models(prompt: str, response_format: Optional[Dict[str, Any]], max_output_tokens: int = 4000) -> str:
    last_err = None
    for m in PREFERRED_MODELS:
        try:
            print(f"[agent:max] using model '{m}'")
            if hasattr(client, "responses"):
                return _responses_call(m, prompt, response_format, max_output_tokens)
            text = _chat_call(m, prompt, use_json_mode=bool(response_format))
            return text
        except Exception as e:
            last_err = e
            print(f"[agent:max] model '{m}' failed ({e.__class__.__name__}); trying next…")
            continue
    raise RuntimeError(f"All models failed. Last error: {last_err}")

def responses_json(prompt: str, schema: Optional[Dict[str, Any]] = None, max_tokens: int = 4000) -> Dict[str, Any]:
    if schema:
        rf = {"type": "json_schema", "json_schema": {"name": "AgentJSON", "schema": schema}}
    else:
        rf = {"type": "json_object"}
    text = _try_models(prompt, rf, max_output_tokens=max_tokens)
    if not text:
        text = _try_models(prompt + "\n\nReturn JSON only. No commentary.", None, max_output_tokens=max_tokens)
    try:
        return parse_json(text)
    except Exception as e:
        raise RuntimeError(f"Could not parse JSON from model output: {e}\nRaw:\n{text[:1500]}")

# -------------------- Agent prompts + schemas --------------------
SYSTEM_REQUIREMENTS = """
Constraints:
- Next.js App Router + TypeScript
- Tailwind + @tailwindcss/forms + @tailwindcss/typography
- Framer Motion via client-only component
- TS path alias "@/..." via tsconfig baseUrl "."
- API /api/contact (Zod) validating { name, email, message }, return JSON only
- i18n messages (en, hi) selected by ?lang=
- Metadata in layout (OG/Twitter image at /public/hero.png), robots.ts, sitemap.ts
- Security headers via next.config.mjs
- Keep deps minimal (no contentlayer)
- ESLint: if you reference @typescript-eslint rules, include the plugin + parser in devDependencies and config
- NO commentary in file contents
""".strip()

PLAN_SCHEMA: Dict[str, Any] = {
  "type": "object",
  "required": ["brand", "tagline", "palette", "image_prompts"],
  "properties": {
    "brand": {"type": "string"},
    "tagline": {"type": "string"},
    "palette": {
      "type": "object",
      "properties": {
        "bg": {"type": "string"},
        "fg": {"type": "string"},
        "primary": {"type": "string"},
        "accent": {"type": "string"}
      },
      "required": ["bg", "fg", "primary", "accent"]
    },
    "image_prompts": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 4},
    "notes": {"type": "array", "items": {"type": "string"}}
  },
  "additionalProperties": True
}

SCAFFOLD_SCHEMA: Dict[str, Any] = {
  "type": "object",
  "required": ["files"],
  "properties": {
    "files": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["path", "contents"],
        "properties": {
          "path": {"type": "string"},
          "contents": {"type": "string"}
        }
      },
      "minItems": 10
    },
    "images": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["path", "prompt"],
        "properties": {
          "path": {"type": "string"},
          "prompt": {"type": "string"}
        }
      }
    },
    "npm_install": {"type": "array", "items": {"type": "string"}}
  },
  "additionalProperties": True
}

def plan_from_brief(brief: str) -> Dict[str, Any]:
    prompt = f"""
You are a senior Next.js architect. From this brief, produce a compact plan JSON.

Brief:
{brief}

Return JSON with:
- brand (short name)
- tagline (one sentence)
- palette {{ bg, fg, primary, accent }} (hex)
- image_prompts: up to 4 prompts (hero first)
- notes: short bullet list

JSON only.
""".strip()
    return responses_json(prompt, PLAN_SCHEMA, max_tokens=2000)

def scaffold_from_plan(brief: str, plan: Dict[str, Any]) -> Dict[str, Any]:
    must_files = [
        "package.json", "next.config.mjs", "tsconfig.json", "postcss.config.mjs", "tailwind.config.mjs",
        "next-env.d.ts", "styles/globals.css",
        "app/layout.tsx", "app/page.tsx", "app/robots.ts", "app/sitemap.ts",
        "app/api/contact/route.ts",
        "components/ui/button.tsx", "components/ui/card.tsx", "components/ui/badge.tsx",
        "lib/utils.ts", "i18n/messages.ts",
        ".eslintrc.json", ".prettierrc",
        "playwright.config.ts", "tests/unit/utils.test.tsx", "tests/e2e/home.spec.ts",
        "vercel.json", ".github/workflows/ci.yml"
    ]
    prompt = f"""
You are a professional code generator.

Brief:
{brief}

Plan:
{json.dumps(plan, indent=2)}

{SYSTEM_REQUIREMENTS}

Generate JSON with:
- files: array of objects {{ path, contents }} (MUST include at least: {", ".join(must_files)})
- images: optional array {{ path, prompt }} (hero.png + 3 features if possible)
- npm_install: optional array of extra packages

Rules:
- JSON only (no fences). Valid TS/TSX; no curly-brace escaping mistakes.
- Depend only on packages you include in package.json.
""".strip()
    return responses_json(prompt, SCAFFOLD_SCHEMA, max_tokens=5000)

def llm_fix_build(build_log: str, file_index: List[Dict[str, Any]]) -> Dict[str, Any]:
    schema = {
      "type": "object",
      "properties": {
        "files": {
          "type": "array",
          "items": {
            "type": "object",
            "required": ["path", "contents"],
            "properties": {
              "path": {"type": "string"},
              "contents": {"type": "string"}
            }
          }
        },
        "notes": {"type": "array", "items": {"type": "string"}}
      },
      "additionalProperties": True
    }
    prompt = f"""
Our Next.js build failed. Provide minimal full-file replacements to fix it.

<<<BUILD_LOG_START>>>
{build_log}
<<<BUILD_LOG_END>>>

Here is an index of (path + first 4k chars) of current files:
{json.dumps(file_index, ensure_ascii=False)[:120000]}

Return JSON:
- files: array of complete file replacements {{ path, contents }}
- notes: short bullet list of what you changed
""".strip()
    return responses_json(prompt, schema, max_tokens=5000)

def llm_fix_runtime(runtime_log: str, http_findings: str, file_index_focus: List[Dict[str, Any]]) -> Dict[str, Any]:
    schema = {
      "type": "object",
      "properties": {
        "files": {
          "type": "array",
          "items": {
            "type": "object",
            "required": ["path", "contents"],
            "properties": {
              "path": {"type": "string"},
              "contents": {"type": "string"}
            }
          }
        },
        "notes": {"type": "array", "items": {"type": "string"}}
      },
      "additionalProperties": True
    }
    prompt = f"""
Our Next.js dev server shows runtime errors when hitting routes. Provide minimal full-file replacements to fix them.
Focus on common App Router pitfalls (Server vs Client components, invalid event handlers on Server, missing imports/paths, fetch/headers usage, etc).

<<<DEV_SERVER_LOGS>>>
{runtime_log[:120000]}
<<<END_LOGS>>>

<<<HTTP_PROBE_RESULTS>>>
{http_findings[:60000]}
<<<END_PROBE>>>

Here is a focused index of app/ and components/ TS/TSX files (path + first 4k chars):
{json.dumps(file_index_focus, ensure_ascii=False)[:120000]}

Return STRICT JSON:
- files: array of complete file replacements {{ path, contents }}
- notes: short bullet list (what you changed and why)
""".strip()
    return responses_json(prompt, schema, max_tokens=5000)

# -------------------- Helpers: postprocess package.json --------------------
def sanitize_package_json(root: Path):
    pkg = root / "package.json"
    if not pkg.exists(): return
    try:
        data = json.loads(pkg.read_text(encoding="utf-8"))
        for section in ("dependencies", "devDependencies", "peerDependencies", "optionalDependencies"):
            if section in data and isinstance(data[section], dict):
                fixed = {}
                for k, v in data[section].items():
                    if isinstance(v, str) and v.startswith("^^"):
                        fixed[k] = "^" + v.lstrip("^")
                    else:
                        fixed[k] = v
                data[section] = fixed
        # Keep Next/React baseline & compatible ESLint to avoid peer conflicts
        deps = data.setdefault("dependencies", {})
        dev = data.setdefault("devDependencies", {})
        deps.setdefault("next", "14.2.10")
        deps.setdefault("react", "18.3.1")
        deps.setdefault("react-dom", "18.3.1")
        deps.setdefault("zod", "^3.23.8")
        deps.setdefault("framer-motion", "^11.2.6")
        deps.setdefault("clsx", "^2.1.1")

        dev.setdefault("typescript", "5.5.4")
        dev.setdefault("@types/node", "^20.14.12")
        dev.setdefault("@types/react", "18.3.3")
        dev.setdefault("@types/react-dom", "18.3.0")

        # ESLint 8 to match @typescript-eslint v7
        dev.setdefault("eslint", "^8.57.1")
        dev.setdefault("@typescript-eslint/parser", "^7.18.0")
        dev.setdefault("@typescript-eslint/eslint-plugin", "^7.18.0")
        dev.setdefault("eslint-config-next", "14.2.10")

        # Tailwind toolchain
        dev.setdefault("tailwindcss", "^3.4.10")
        dev.setdefault("postcss", "^8.4.41")
        dev.setdefault("autoprefixer", "^10.4.19")

        # Playwright / Vitest baseline (optional)
        dev.setdefault("@playwright/test", "^1.47.2")
        dev.setdefault("vitest", "^2.0.5")

        # Allow skipping lint during build to reduce friction
        scripts = data.setdefault("scripts", {})
        scripts.setdefault("build", "next build --no-lint")
        scripts.setdefault("dev", "next dev")
        scripts.setdefault("start", "next start -p $PORT")

        pkg.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print("[agent:max] sanitized & patched package.json for Next/React & ESLint")
    except Exception as e:
        print(f"[agent:max] sanitize package.json skipped ({e})")

# -------------------- Runtime Doctor --------------------
class LineTee:
    """Thread-safe line collector from a subprocess stream."""
    def __init__(self):
        self.q = queue.Queue()
        self._lines: List[str] = []
        self._lock = threading.Lock()

    def feeder(self, stream):
        try:
            for line in iter(stream.readline, ''):
                if not line:
                    break
                self.q.put(line)
        finally:
            try:
                stream.close()
            except Exception:
                pass

    def start(self, stream):
        t = threading.Thread(target=self.feeder, args=(stream,), daemon=True)
        t.start()
        return t

    def drain(self) -> str:
        drained = []
        while True:
            try:
                drained.append(self.q.get_nowait())
            except queue.Empty:
                break
        if drained:
            with self._lock:
                self._lines.extend(drained)
        return ''.join(drained)

    def snapshot(self, tail: int = 800) -> str:
        with self._lock:
            return ''.join(self._lines[-tail:])

def start_dev_server(root: Path, port: int) -> Tuple[subprocess.Popen, LineTee]:
    env = os.environ.copy()
    env.setdefault("NODE_ENV", "development")
    env["PORT"] = str(port)
    proc = subprocess.Popen(
        ["npm", "run", "dev"],
        cwd=str(root),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )
    tee = LineTee()
    if proc.stdout is None:
        raise RuntimeError("Could not capture dev server output")
    tee.start(proc.stdout)
    # Wait up to 45s for the server to be ready
    url = f"http://localhost:{port}"
    deadline = time.time() + 45
    ready = False
    while time.time() < deadline:
        time.sleep(0.5)
        out = tee.drain()
        if "Local:" in out or "http://localhost" in out or "Started server" in out:
            ready = True
            break
        if proc.poll() is not None:
            raise RuntimeError("Dev server exited early:\n" + tee.snapshot(2000))
    if not ready:
        print("[agent:max] dev server readiness unclear; proceeding to probe anyway.")
    print(f"[agent:max] dev server assumed ready at {url}")
    return proc, tee

def stop_proc(proc: subprocess.Popen):
    try:
        if proc.poll() is None:
            if os.name == "nt":
                proc.terminate()
            else:
                proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
    except Exception:
        pass

def http_probe(base_url: str) -> str:
    logs: List[str] = []
    def get(path: str, method: str = "GET", json_body: Optional[dict] = None):
        url = base_url + path
        try:
            if method == "GET":
                r = requests.get(url, timeout=8)
            else:
                r = requests.post(url, json=json_body, timeout=8, headers={"content-type":"application/json"})
            snip = r.text[:4000]
            logs.append(f"{method} {path} -> {r.status_code}\n{snip}\n")
        except Exception as e:
            logs.append(f"{method} {path} -> EXC {e.__class__.__name__}: {e}\n")

    get("/")
    get("/robots.txt")
    get("/sitemap.xml")
    # light ping to API (invalid payload on purpose to exercise validation)
    get("/api/contact", method="POST", json_body={"name":"", "email":"not-an-email", "message":"hi"})

    return "\n---\n".join(logs)

def runtime_doctor(root: Path, port: int = DEFAULT_PORT, rounds: int = 2) -> bool:
    base_url = f"http://localhost:{port}"
    success = True
    for attempt in range(1, rounds + 1):
        print(f"[agent:max] Runtime Doctor — round {attempt} starting…")
        proc, tee = start_dev_server(root, port)
        time.sleep(1.0)
        findings = http_probe(base_url)
        time.sleep(0.5)
        server_log = tee.snapshot(2000)
        # Quick heuristic: if any 500 or Next error keywords exist, trigger patch
        trigger = (" 500 " in findings) or ("Error:" in server_log) or ("Unhandled" in server_log) or ("Event handlers cannot be passed" in server_log)
        stop_proc(proc)

        if not trigger:
            print("[agent:max] Runtime Doctor — no critical runtime errors detected.")
            success = True
            break

        print("[agent:max] Runtime Doctor — errors detected, asking model for patches…")
        index_focus = list_tsx_focus(root)
        fix = llm_fix_runtime(server_log, findings, index_focus)
        patched = 0
        for f in fix.get("files", []) or []:
            write_text(root / f["path"], f["contents"])
            patched += 1
        notes = fix.get("notes") or []
        if notes:
            print("[agent:max] Runtime Doctor notes:\n - " + "\n - ".join(notes))
        if patched == 0:
            print("[agent:max] Runtime Doctor — no patches produced; stopping.")
            success = False
            break
        print(f"[agent:max] Runtime Doctor — applied {patched} patch file(s).")
        # Loop to next attempt which restarts dev server and re-probes
        success = False
    return success

# -------------------- Main flow --------------------
if __name__ == "__main__":
    brief = input("Short brief (e.g., 'Instapharm medicine delivery app'):\n> ").strip()
    if not brief:
        raise RuntimeError("Brief cannot be empty.")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ROOT = Path(f"next_pro_{ts}")
    ensure_dir(ROOT)
    print(f"[agent:max] project: {ROOT}")

    # 1) Plan
    plan = plan_from_brief(brief)
    brand = plan.get("brand", "Brand")
    prompts = plan.get("image_prompts", [])
    print(f"[agent:max] plan brand: {brand}")

    # 2) Scaffold
    scaffold = scaffold_from_plan(brief, plan)
    files = scaffold.get("files", [])
    images = scaffold.get("images", [])
    extra_install = scaffold.get("npm_install", [])

    if not files:
        raise SystemExit("[agent:max] Agent returned no files — aborting.")

    # 3) Write files
    for f in files:
        write_text(ROOT / f["path"], f["contents"])

    # Post-process potential version glitches & ensure compatible ESLint/Next/React
    sanitize_package_json(ROOT)

    # 4) Images
    if images:
        for img in images:
            gen_image(img.get("prompt", f"{brand} hero"), ROOT / img["path"])
    else:
        ensure_dir(ROOT / "public")
        names = ["hero.png", "feature-1.png", "feature-2.png", "feature-3.png"]
        fallbacks = (prompts + [
            f"{brand} web app hero", f"{brand} feature illustration 1",
            f"{brand} feature illustration 2", f"{brand} feature illustration 3"
        ])[:4]
        for pmt, name in zip(fallbacks, names):
            gen_image(pmt, ROOT / f"public/{name}")

    # 5) npm install
    if not which("npm"):
        print(f"[agent:max] npm not found. Next steps:\n  cd {ROOT}\n  npm install\n  npm run dev")
        sys.exit(0)
    print("[agent:max] Installing dependencies…")
    out = run(["npm","install","--no-audit","--no-fund"], cwd=str(ROOT)); print(out.stdout)

    # Extra packages (rare)
    for pkg in extra_install or []:
        out2 = run(["npm","install", pkg], cwd=str(ROOT)); print(out2.stdout)

    # 6) Build
    print("[agent:max] Building…")
    b = run(["npm","run","build"], cwd=str(ROOT)); print(b.stdout)
    success = b.returncode == 0

    # 7) Self-heal build (up to 2 rounds)
    attempts = 0
    while not success and attempts < 2:
        attempts += 1
        print(f"[agent:max] Build failed — attempting agent patch round {attempts}…")
        index = list_files(ROOT)
        fix = llm_fix_build(b.stdout, index)
        patched = 0
        for f in fix.get("files", []) or []:
            write_text(ROOT / f["path"], f["contents"]); patched += 1
        if patched == 0:
            print("[agent:max] Agent returned no patches; stopping.")
            break
        print("[agent:max] Re-installing after patches…")
        out = run(["npm","install","--no-audit","--no-fund"], cwd=str(ROOT)); print(out.stdout)
        print("[agent:max] Rebuilding…")
        b = run(["npm","run","build"], cwd=str(ROOT)); print(b.stdout)
        success = b.returncode == 0

    if not success:
        raise SystemExit("\n[agent:max] ❌ Build still failing after automated fixes. See logs above.")

    print(f"\n[agent:max] ✅ Build succeeded.")

    # 8) Runtime Doctor (post-process, optional)
    if RUNTIME_DOCTOR_ENABLED:
        ok = runtime_doctor(ROOT, port=DEFAULT_PORT, rounds=2)
        if ok:
            print(f"[agent:max] 🩺 Runtime Doctor: no critical errors detected after patches.")
        else:
            print(f"[agent:max] 🩺 Runtime Doctor: errors remain. See logs above.")
    else:
        print("[agent:max] Runtime Doctor disabled (RUNTIME_DOCTOR=0).")

    print(f"\n[agent:max] Run dev server:\n  cd {ROOT}\n  npm run dev")