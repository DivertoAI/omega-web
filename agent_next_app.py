#!/usr/bin/env python3
"""
Agent Next App — builds an industry-style Next.js landing page from a brief.

What it does:
- Asks for a short brief (e.g., "Landing page for medicine delivery app Instapharm")
- Plans via LLM (brand, sections, image prompts, palette, copy hints)
- Generates hero & feature images with OpenAI (b64 or url supported)
- Creates a Next.js (App Router) + TypeScript + Tailwind project
- Writes app/, components/, public/, styles/, configs (package.json, next.config, tsconfig, tailwind, postcss)
- Tries 'npm install' automatically if npm is available (otherwise prints next steps)

Requirements:
  python-dotenv, openai, requests
  .env must have: OPENAI_API_KEY=sk-...

Run:
  python3 agent_next_app.py
"""

import os
import re
import json
import base64
import shutil
import subprocess
from pathlib import Path
from datetime import datetime

import requests
from dotenv import load_dotenv
from openai import OpenAI

# ------------- Setup -------------
load_dotenv()
API_KEY = os.getenv("OPENAI_API_KEY")
if not API_KEY:
    raise RuntimeError("OPENAI_API_KEY not set. Put it in .env or export it.")

client = OpenAI(api_key=API_KEY)

# (Optional) Quiet LibreSSL warnings on macOS system Python
try:
    import warnings
    from urllib3.exceptions import NotOpenSSLWarning
    warnings.filterwarnings("ignore", category=NotOpenSSLWarning)
except Exception:
    pass

# ------------- Helpers -------------
def which(cmd: str) -> bool:
    return shutil.which(cmd) is not None

def run(cmd, cwd=None):
    print(f"[agent] $ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=cwd, check=True)

def strip_fences(text: str) -> str:
    t = text.strip()
    t = re.sub(r"^```[\w-]*\s*|\s*```$", "", t, flags=re.IGNORECASE).strip()
    return t

def clean_json_text(text: str) -> str:
    """Extract a valid JSON object from LLM output."""
    s = strip_fences(text)
    first_brace = s.find("{")
    if first_brace > 0:
        prefix = s[:first_brace]
        if re.fullmatch(r"\s*\w+\s*", prefix):  # e.g., "json"
            s = s[first_brace:]
    start, end = s.find("{"), s.rfind("}")
    if start != -1 and end != -1 and end >= start:
        s = s[start:end + 1]
    return s.strip()

def plan_site(brief: str) -> dict:
    prompt = (
        "Plan a high-quality SaaS/landing website from this brief:\n"
        f"'{brief}'\n\n"
        "Return STRICT JSON (no commentary) with keys:\n"
        "- brand: short product/app name\n"
        "- tagline: one-sentence value prop\n"
        "- sections: ordered list of section ids you want (e.g. ['hero','features','how','testimonials','cta'])\n"
        "- image_prompts: array of 4-6 detailed prompts (hero first, then features)\n"
        "- palette: { bg: '#xxxxxx', fg: '#xxxxxx', primary: '#xxxxxx', accent: '#xxxxxx' }\n"
        "- voice: 3 bullets of tone guidance (e.g. 'friendly, precise, trustworthy')\n"
        "NO code fences. JSON only."
    )
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You output JSON only."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=700,
    )
    raw = resp.choices[0].message.content or ""
    cleaned = clean_json_text(raw)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        raise RuntimeError(f"Could not parse JSON plan:\n{raw}")

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def write_text(path: Path, text: str):
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")
    print(f"[agent] wrote: {path.relative_to(PROJECT_ROOT)}")

def write_json(path: Path, obj: dict):
    write_text(path, json.dumps(obj, indent=2))

def save_image_bytes(path: Path, data: bytes):
    ensure_dir(path.parent)
    path.write_bytes(data)
    print(f"[agent] image: {path.relative_to(PROJECT_ROOT)}")

def gen_image(prompt: str, out_path: Path, size: str = "1024x1024") -> bool:
    try:
        resp = client.images.generate(
            model="gpt-image-1",
            prompt=prompt,
            size=size,  # valid: 1024x1024, 1024x1536, 1536x1024, auto
            n=1,
        )
        item = resp.data[0]
        b64 = getattr(item, "b64_json", None)
        url = getattr(item, "url", None)
        if b64:
            save_image_bytes(out_path, base64.b64decode(b64))
            return True
        if url:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            save_image_bytes(out_path, r.content)
            return True
        raise RuntimeError("No b64_json or url in image response.")
    except Exception as e:
        print(f"[agent] image generation failed: {e}")
        return False

def titlecase_slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")

# ------------- Main -------------
if __name__ == "__main__":
    brief = input("Short brief for the landing (e.g., 'Instapharm medicine delivery app'):\n> ").strip()
    if not brief:
        raise RuntimeError("Brief cannot be empty.")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    PROJECT_ROOT = Path(f"next_app_{timestamp}")
    APP_DIR = PROJECT_ROOT / "app"
    PUBLIC_DIR = PROJECT_ROOT / "public"
    COMPONENTS_DIR = PROJECT_ROOT / "components"
    STYLES_DIR = PROJECT_ROOT / "styles"

    for d in (APP_DIR, PUBLIC_DIR, COMPONENTS_DIR, STYLES_DIR):
        ensure_dir(d)

    print(f"[agent] project: {PROJECT_ROOT}")

    # ---- Plan ----
    plan = plan_site(brief)
    brand = plan.get("brand", "Brand")
    tagline = plan.get("tagline", "We do great things.")
    sections = plan.get("sections", ["hero", "features", "how", "testimonials", "cta"])
    palette = plan.get("palette", {"bg": "#0b0f1a", "fg": "#e6eefc", "primary": "#3b82f6", "accent": "#22d3ee"})
    image_prompts = plan.get("image_prompts", [])[:5] or [
        f"Modern clean hero image for {brand} SaaS landing, subtle gradients",
        "Vector illustration: courier delivering medicines at door, friendly style",
        "Minimal pharmacy icons grid, crisp and professional",
        "Happy user checking order status on phone, soft lighting",
        "Delivery route map abstract graphic, teal/blue palette",
    ]
    slug = titlecase_slug(brand)

    # ---- Images ----
    names = ["hero.png", "feature1.png", "feature2.png", "feature3.png", "feature4.png"]
    saved = []
    for prompt, name in zip(image_prompts, names):
        ok = gen_image(prompt, PUBLIC_DIR / name, size="1024x1024")
        if ok:
            saved.append(name)

    # Try to create app icon from hero
    if saved:
        # reuse hero as app icon (Next will downscale)
        try:
            (APP_DIR / "icon.png").write_bytes((PUBLIC_DIR / saved[0]).read_bytes())
            print(f"[agent] image: app/icon.png")
        except Exception:
            pass

    # ---- Config files ----
    package_json = {
        "name": slug,
        "version": "0.1.0",
        "private": True,
        "scripts": {
            "dev": "next dev",
            "build": "next build",
            "start": "next start",
            "lint": "next lint"
        },
        "dependencies": {
            "next": "14.2.5",
            "react": "18.3.1",
            "react-dom": "18.3.1"
        },
        "devDependencies": {
            "autoprefixer": "10.4.19",
            "eslint": "8.57.0",
            "eslint-config-next": "14.2.5",
            "postcss": "8.4.38",
            "tailwindcss": "3.4.10",
            "typescript": "5.4.5"
        }
    }
    write_json(PROJECT_ROOT / "package.json", package_json)

    next_config = """\
/** @type {import('next').NextConfig} */
const nextConfig = {};
export default nextConfig;
"""
    write_text(PROJECT_ROOT / "next.config.mjs", next_config)

    postcss_config = """\
export default {
  plugins: {
    tailwindcss: {},
    autoprefixer: {},
  },
};
"""
    write_text(PROJECT_ROOT / "postcss.config.mjs", postcss_config)

    tailwind_config = """\
/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./app/**/*.{ts,tsx}",
    "./components/**/*.{ts,tsx}",
    "./styles/**/*.{css}"
  ],
  theme: {
    extend: {
      colors: {
        brandBg: "%(bg)s",
        brandFg: "%(fg)s",
        brandPrimary: "%(primary)s",
        brandAccent: "%(accent)s"
      },
      container: {
        center: true,
        padding: "1rem"
      }
    }
  },
  plugins: []
};
""" % palette
    write_text(PROJECT_ROOT / "tailwind.config.mjs", tailwind_config)

    tsconfig = {
      "compilerOptions": {
        "target": "ES2022",
        "lib": ["DOM", "ES2022"],
        "jsx": "preserve",
        "module": "ESNext",
        "moduleResolution": "Bundler",
        "resolveJsonModule": True,
        "isolatedModules": True,
        "noEmit": True,
        "esModuleInterop": True,
        "forceConsistentCasingInFileNames": True,
        "strict": True,
        "skipLibCheck": True,
        "baseUrl": ".",
        "paths": {}
      },
      "include": ["next-env.d.ts", "**/*.ts", "**/*.tsx"],
      "exclude": ["node_modules"]
    }
    write_json(PROJECT_ROOT / "tsconfig.json", tsconfig)
    write_text(PROJECT_ROOT / "next-env.d.ts", "/// <reference types=\"next\" />\n/// <reference types=\"next/types/global\" />\n")

    globals_css = """\
@tailwind base;
@tailwind components;
@tailwind utilities;

:root {
  --bg: theme(colors.brandBg);
  --fg: theme(colors.brandFg);
  --primary: theme(colors.brandPrimary);
  --accent: theme(colors.brandAccent);
}

html, body { height: 100%%; }
body {
  background: var(--bg);
  color: var(--fg);
  font-feature-settings: "ss01" on, "liga" on;
}

.container { @apply max-w-7xl mx-auto; }
.btn {
  @apply inline-flex items-center gap-2 rounded-xl px-5 py-3 font-medium transition;
  background: var(--primary);
  color: #fff;
}
.btn:hover { filter: brightness(1.05); }
.card {
  @apply rounded-2xl p-6 shadow-lg/40 shadow-black/10 bg-white/5 border border-white/10 backdrop-blur;
}
.section { @apply py-16 md:py-24; }
.h1 { @apply text-4xl md:text-6xl font-bold leading-tight; }
.h2 { @apply text-2xl md:text-3xl font-semibold; }
.text-muted { color: color-mix(in srgb, var(--fg) 70%%, transparent); }
img { @apply rounded-xl; }
"""
    write_text(STYLES_DIR / "globals.css", globals_css)

    # ---- App shell (layout) ----
    layout_tsx = f"""\
export const metadata = {{
  title: "{brand} — {tagline}",
  description: "{tagline}"
}};

import "../styles/globals.css";
import type {{ ReactNode }} from "react";

export default function RootLayout({{ children }}: {{ children: ReactNode }}) {{
  return (
    <html lang="en">
      <body>
        {{children}}
      </body>
    </html>
  );
}}
"""
    write_text(APP_DIR / "layout.tsx", layout_tsx)

    # ---- Generate page.tsx via LLM (uses saved images) ----
    gallery_tags = "\n          ".join([f'<img src="/{name}" alt="{brand} image {i+1}" width="800" height="600" />' for i, name in enumerate(saved)])
    page_prompt = f"""
You are building a Next.js App Router (TypeScript, Tailwind) landing page for "{brand}" with the tagline "{tagline}".
Write a single React server component for app/page.tsx using semantic sections:
- Hero: big headline, supporting copy, primary CTA button, secondary link; use /{saved[0] if saved else ''} as hero image with next/image
- Features: three cards with icons (Tailwind emoji ok) and concise copy
- How it works: 3-step horizontal timeline
- Testimonials: 2 short quotes in cards
- CTA: big call-to-action with button

Rules:
- Import Image from "next/image" and use it for the hero image if available
- Use Tailwind classes; keep styles clean and modern
- Wrap content in a centered .container
- Create accessible headings (h1..h3) and aria labels where useful
- Include a small footer
- Do not include any CSS here (globals.css already exists)
- Do not import client-only libraries
- Return .tsx ONLY (no fences, no extra text)

If there are gallery images, you can show them under a "Gallery" section using plain <img> tags with the given paths:
{gallery_tags if gallery_tags else "(no images)"}
"""
    resp_page = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You output valid TSX only for Next.js App Router."},
            {"role": "user", "content": page_prompt},
        ],
        max_tokens=1800,
    )
    page_tsx = strip_fences(resp_page.choices[0].message.content or "")
    write_text(APP_DIR / "page.tsx", page_tsx)

    # ---- Minimal helper component (optional) ----
    hero_badge = """\
export default function Badge({ text }: { text: string }) {
  return (
    <span className="inline-block rounded-full border border-white/20 bg-white/5 px-3 py-1 text-sm text-white/80">
      {text}
    </span>
  );
}
"""
    write_text(COMPONENTS_DIR / "Badge.tsx", hero_badge)

    # ---- Final instructions / install ----
    print("\n[agent] Project created at:", PROJECT_ROOT.resolve())
    if which("npm"):
        try:
            print("[agent] Installing dependencies (this can take a bit)...")
            run(["npm", "install"], cwd=str(PROJECT_ROOT))
            print("[agent] ✅ Install complete.")
            print("[agent] Next steps:")
            print(f"  cd {PROJECT_ROOT}")
            print("  npm run dev")
            print("  # then open http://localhost:3000")
        except Exception as e:
            print(f"[agent] npm install failed ({e}). Do this manually:\n  cd {PROJECT_ROOT}\n  npm install\n  npm run dev")
    else:
        print("[agent] npm not found. Do this manually:")
        print(f"  cd {PROJECT_ROOT}")
        print("  npm install")
        print("  npm run dev")
        print("  # then open http://localhost:3000")