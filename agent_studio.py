#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
agent_studio.py — one-prompt orchestrator for agent_codex, agent_edit, agent_graphic, agent_heal.

Pipeline (default):
  1) Build scaffold with agent_codex (AI-first)  -> quick heal
  2) Edit & structure polish with agent_edit     -> quick heal
  3) On-brand visuals with agent_graphic         -> quick heal
  4) Final heal: typecheck/build/smoke (multi-round)
  5) Emit a success report and next steps.

This script assumes the four agents are in the same folder and runnable as:
  python3 agent_codex.py
  python3 agent_edit.py
  python3 agent_graphic.py
  python3 agent_heal.py

Environment:
  OPENAI_API_KEY must be set for the underlying agents.
  You can optionally set OPENAI_MODEL / OPENAI_PLAN_MODEL / OPENAI_IMAGE_MODEL
  and agent-specific env as their docs describe.

Usage:
  python3 agent_studio.py --prompt "Instapharma: medicine delivery app website"
  python3 agent_studio.py --prompt-file brief.txt
  python3 agent_studio.py --prompt "... " --skip-edit --skip-graphics
  python3 agent_studio.py --prompt "... " --max-heal-rounds 4 --timeout 2400
  # tweak quick heal rounds after each step:
  python3 agent_studio.py --prompt "... " --quick-heal-rounds 1
"""

import argparse
import os
import re
import sys
import time
import subprocess
from pathlib import Path
from typing import Optional, Tuple, List

HERE = Path(__file__).resolve().parent

# ---------- subprocess helpers ----------
def _run(
    cmd: list[str],
    cwd: Optional[Path] = None,
    input_text: Optional[str] = None,
    timeout: Optional[int] = None,
) -> Tuple[int, str]:
    """Run a command and capture combined stdout/stderr."""
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdin=subprocess.PIPE if input_text is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        out, _ = proc.communicate(input=input_text, timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        return 124, f"[studio] TIMEOUT after {timeout}s: {' '.join(cmd)}"
    return proc.returncode, out or ""

def _print_last_lines(tag: str, text: str, n: int = 60) -> None:
    lines = (text or "").splitlines()
    tail = "\n".join(lines[-n:])
    print(f"\n[{tag}] last {n} lines:\n{tail}\n")

def _find_created_root(output: str) -> Optional[Path]:
    """
    agent_codex usually prints a line like:
      [codex] project: codex_site_20251002_231712
    Return that absolute path if found; try a couple of fallbacks.
    """
    # Primary pattern
    m = re.search(r"\[codex\]\s+project:\s+([^\s]+)", output)
    if m:
        root = Path(m.group(1)).resolve()
        if root.exists():
            return root

    # Fallback: 'project root:' or similar
    m2 = re.search(r"(project root|root|created at)\s*:\s*([^\s]+)", output, re.I)
    if m2:
        root = Path(m2.group(2)).resolve()
        if root.exists():
            return root

    # Last resort: newest codex_site_* dir under CWD/HERE
    candidates = list(Path.cwd().glob("codex_site_*")) + list(HERE.glob("codex_site_*"))
    if candidates:
        newest = max(candidates, key=lambda p: p.stat().st_mtime)
        return newest.resolve() if newest.exists() else None
    return None

# ---------- heal helpers ----------
def _heal_success(code: int, out: str) -> bool:
    """
    agent_heal returns 0 on success.
    Also recognize success strings to be tolerant across versions.
    """
    if code == 0:
        return True
    markers = [
        "✅ Build + smoke passed",
        "✅ Build passed",
        "Build passed.",
        "Smoke 200 OK",
        "✅ Build OK",
    ]
    return any(m in out for m in markers)

def run_heal(root: Path, timeout: int, rounds: int, tag: str, smoke: bool = True) -> Tuple[bool, str]:
    print(f"[studio] ▶ heal ({tag}) — rounds={rounds}, smoke={'on' if smoke else 'off'}")
    cmd = [
        sys.executable, str(HERE / "agent_heal.py"),
        "--root", str(root),
        "--rounds", str(max(1, rounds)),
    ]
    if smoke:
        cmd.append("--smoke")
    # agent_heal auto-builds when it detects a Node/Python project
    code, out = _run(cmd, timeout=timeout)
    _print_last_lines(f"heal:{tag}", out)
    ok = _heal_success(code, out)
    print(f"[studio] {'✅' if ok else '⚠️'} heal({tag}) {'succeeded' if ok else 'did not fully pass'}.\n")
    return ok, out

# ---------- pipeline steps ----------
def step_codex(brief: str, timeout: int) -> Tuple[Optional[Path], str]:
    print("[studio] ▶ step 1/4 — agent_codex")
    code, out = _run([sys.executable, str(HERE / "agent_codex.py")], input_text=brief + "\n", timeout=timeout)
    _print_last_lines("codex", out)
    root = _find_created_root(out)
    if code != 0 or not root:
        print("[studio] ❌ agent_codex failed or project root not found.")
        return None, out
    print(f"[studio] ✅ codex created project at: {root}")
    return root, out

def step_edit(root: Path, prompt: str, timeout: int) -> str:
    print("[studio] ▶ step 2/4 — agent_edit")
    cmd = [
        sys.executable, str(HERE / "agent_edit.py"),
        "--root", str(root),
        "--prompt", prompt,
        "--build",
    ]
    code, out = _run(cmd, timeout=timeout)
    _print_last_lines("edit", out)
    if code != 0:
        print("[studio] ⚠️ agent_edit returned non-zero; continuing to heal.")
    else:
        print("[studio] ✅ agent_edit finished.")
    return out

def step_graphics(root: Path, prompt: str, timeout: int, quality: str) -> str:
    print("[studio] ▶ step 3/4 — agent_graphic")
    cmd = [
        sys.executable, str(HERE / "agent_graphic.py"),
        "--root", str(root),
        "--prompt", prompt,
        "--quality", quality,
        "--write",
        "--update-usage",
    ]
    code, out = _run(cmd, timeout=timeout)
    _print_last_lines("graphic", out)
    if code != 0:
        print("[studio] ⚠️ agent_graphic returned non-zero; continuing to heal.")
    else:
        print("[studio] ✅ agent_graphic finished.")
    return out

def step_final_heal(root: Path, timeout: int, max_rounds: int) -> Tuple[bool, str]:
    print("[studio] ▶ step 4/4 — final heal")
    return run_heal(root, timeout=timeout, rounds=max_rounds, tag="final", smoke=True)

# ---------- CLI ----------
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="One-prompt orchestrator for codex/edit/graphic/heal agents.")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--prompt", type=str, help="One-line brief / product prompt.")
    g.add_argument("--prompt-file", type=str, help="Path to a text file with your prompt.")
    ap.add_argument("--timeout", type=int, default=2400, help="Per-step timeout in seconds (default 2400).")
    ap.add_argument("--max-heal-rounds", type=int, default=3, help="Max rounds for the final heal (default 3).")
    ap.add_argument("--quick-heal-rounds", type=int, default=1, help="Rounds for quick heals after each stage (default 1).")
    ap.add_argument("--skip-edit", action="store_true", help="Skip the edit step.")
    ap.add_argument("--skip-graphics", action="store_true", help="Skip the graphics step.")
    ap.add_argument("--graphics-quality", choices=["draft", "standard", "high"], default="standard",
                    help="Image generation/search aggressiveness (default standard).")
    ap.add_argument("--no-intermediate-heal", action="store_true",
                    help="Do not run heal after each stage; only run the final heal.")
    return ap.parse_args()

def main() -> int:
    args = parse_args()
    if args.prompt_file and not args.prompt:
        try:
            args.prompt = Path(args.prompt_file).read_text(encoding="utf-8").strip()
        except Exception as e:
            print(f"[studio] could not read prompt-file: {e}", file=sys.stderr)
            return 2

    brief = (args.prompt or "").strip()
    if not brief:
        print("[studio] prompt cannot be empty.", file=sys.stderr)
        return 2

    # 1) Create the project
    root, codex_out = step_codex(brief, timeout=args.timeout)
    if not root:
        print("\n[studio] ===== SUMMARY =====")
        print("• agent_codex failed; stopping.")
        return 3

    # Quick heal after codex
    if not args.no_intermediate_heal:
        _ok1, _ = run_heal(root, timeout=args.timeout, rounds=max(1, args.quick_heal_rounds), tag="post-codex", smoke=True)

    # 2) Edit
    if not args.skip_edit:
        _ = step_edit(root, brief, timeout=args.timeout)
        if not args.no_intermediate_heal:
            _ok2, _ = run_heal(root, timeout=args.timeout, rounds=max(1, args.quick_heal_rounds), tag="post-edit", smoke=True)

    # 3) Graphics
    if not args.skip_graphics:
        _ = step_graphics(root, brief, timeout=args.timeout, quality=args.graphics_quality)
        if not args.no_intermediate_heal:
            _ok3, _ = run_heal(root, timeout=args.timeout, rounds=max(1, args.quick_heal_rounds), tag="post-graphics", smoke=True)

    # 4) Final heal
    ok_final, heal_out = step_final_heal(root, timeout=args.timeout, max_rounds=args.max_heal_rounds)

    # 5) Report
    print("\n[studio] ===== SUMMARY =====")
    print(f"• Project root: {root}")
    print(f"• Build/smoke: {'PASSED ✅' if ok_final else 'FAILED ❌'}")
    print("\n[studio] Next steps:")
    print(f"  cd {root}")
    print("  npm run dev")
    return 0 if ok_final else 5

if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)