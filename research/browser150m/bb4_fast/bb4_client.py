"""Zero-PyTorch Drop-In Client for `bb4_cli --serve` (Path C Standalone Engine).

Talks to the compiled C++20 `bb4_cli --serve` binary over a clean persistent stdin/stdout
pipe — importing ZERO PyTorch inside the model process so Linux `VmRSS` / `VmHWM` reflects
the exact standalone phone-equivalent RAM footprint!

Implements the exact same `.act_step(step_input)` & `.reset_task_cache()` contract as
`V4ThinkAgent`, making it a drop-in backend for `DualBrainV3Policy` and all 4 benchmarks.
"""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tokenizers import Tokenizer

from research.browser150m.model_v3.v4_think_agent import (
    format_v4_prompt_parts,
    get_v4_special_ids,
    load_v4_tokenizer,
    parse_and_validate_v4_action,
)

DEFAULT_BB4_CLI = Path(__file__).resolve().parent / "build" / "bb4_cli"


def build_browser_shortlist_ids(tok: Tokenizer) -> List[int]:
    """Build a 100% general, task-agnostic English/ASCII/JSON/Multi-Currency token shortlist.

    Keeps EVERY special token plus every vocabulary token whose decoded string consists
    exclusively of printable ASCII, whitespace, or common currency/punctuation symbols
    (`$`, `£`, `€`, `₹`, `—`, `–`, `…`, `•`, `°`, `×`, `≤`, `≥`, `’`, `“`, `”`).
    Zero task/app/benchmark words are hardcoded — purely Unicode script filtering to avoid
    scoring 100K+ CJK/Arabic/Cyrillic rows on every English browser-action token!
    """
    allowed_extra = set("£€₹—–…•°×≤≥’‘“”·✓✔✗✕★☆±÷©®™")
    vocab = tok.get_vocab()
    keep: List[int] = []
    # Always keep special / control tokens (Qwen3 special block >= 151640)
    for token_str, tid in vocab.items():
        if tid >= 151640 or (token_str.startswith("<|") and token_str.endswith("|>")):
            keep.append(int(tid))
            continue
        if token_str in ("<think>", "</think>"):
            keep.append(int(tid))
            continue
        piece = tok.decode([int(tid)])
        if not piece:
            continue
        ok = True
        for ch in piece:
            o = ord(ch)
            if (32 <= o <= 126) or ch in ("\n", "\r", "\t") or (ch in allowed_extra):
                continue
            ok = False
            break
        if ok:
            keep.append(int(tid))
    keep = sorted(set(keep))
    return keep


class BB4FastThinkAgent:
    """Drop-in Zero-PyTorch Think-Then-Act agent backed by standalone `bb4_cli --serve`."""

    def __init__(
        self,
        bb4_path: str,
        preset_or_repo: str = "qwen3_17b",
        n_threads: int = 4,
        max_ctx: int = 1536,
        max_think_tokens: int = 72,
        max_action_tokens: int = 128,
        use_prefix_cache: bool = True,
        use_shortlist: bool = False,
        cli_path: Optional[str] = None,
        tok: Optional[Tokenizer] = None,
    ) -> None:
        self.bb4_path = str(bb4_path)
        self.preset = preset_or_repo
        self.n_threads = int(n_threads)
        self.max_ctx = int(max_ctx)
        self.max_think_tokens = int(max_think_tokens)
        self.max_action_tokens = int(max_action_tokens)
        self.use_prefix_cache = bool(use_prefix_cache)
        self.use_shortlist = bool(use_shortlist)
        self.tok = tok or load_v4_tokenizer(preset_or_repo)
        self.sp = get_v4_special_ids(self.tok)
        self.eos_ids = set(self.sp["eos_ids"])
        self.think_close_id = self.sp["think_close_id"]
        self.force_close_ids: List[int] = (
            ([int(self.think_close_id)] if self.think_close_id is not None else self.tok.encode("</think>").ids)
            + self.tok.encode("\n").ids
        )

        bin_p = Path(cli_path) if cli_path else DEFAULT_BB4_CLI
        if not bin_p.is_file():
            raise FileNotFoundError(f"bb4_cli binary not found at {bin_p}. Build bb4_engine.cpp first.")

        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = str(self.n_threads)
        env["GOMP_SPINCOUNT"] = "300000"
        self._proc = subprocess.Popen(
            [str(bin_p), "-m", self.bb4_path, "-t", str(self.n_threads), "-c", str(self.max_ctx), "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        assert self._proc.stdout is not None and self._proc.stdin is not None
        ready = self._proc.stdout.readline().strip()
        if not ready.startswith("READY"):
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"bb4_cli failed to start: got={ready!r}, stderr={err!r}")
        parts = ready.split()
        self.file_mb = float(parts[1]) if len(parts) > 1 else Path(self.bb4_path).stat().st_size / (1024 * 1024)
        self.engine_rss_mb = float(parts[2]) if len(parts) > 2 else 0.0
        self.engine_hwm_mb = float(parts[3]) if len(parts) > 3 else 0.0
        self.shortlist_size = 0

        if self.use_shortlist:
            sl_ids = build_browser_shortlist_ids(self.tok)
            resp = self._cmd("SHORTLIST " + ",".join(str(x) for x in sl_ids))
            if resp.startswith("OK "):
                self.shortlist_size = int(resp.split()[1])

        self._cached_prefix_hash: Optional[str] = None
        # Stats accumulators
        self.total_prefill_ms = 0.0
        self.total_decode_ms = 0.0
        self.total_prefill_tokens = 0
        self.total_decode_tokens = 0

    def _cmd(self, line: str) -> str:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(line + "\n")
        self._proc.stdin.flush()
        resp = self._proc.stdout.readline()
        if not resp:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"bb4_cli exited unexpectedly: {err}")
        return resp.strip()

    def close(self) -> None:
        if getattr(self, "_proc", None) is not None and self._proc.poll() is None:
            try:
                self._cmd("QUIT")
            except Exception:
                pass
            try:
                self._proc.wait(timeout=2.0)
            except Exception:
                self._proc.kill()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def reset_task_cache(self) -> None:
        self._cached_prefix_hash = None
        self._cmd("RESET")

    def get_engine_memory_mb(self) -> Dict[str, float]:
        resp = self._cmd("MEM")
        parts = resp.split()
        if len(parts) >= 5 and parts[0] == "MEM":
            self.engine_rss_mb = float(parts[1])
            self.engine_hwm_mb = float(parts[2])
            return {
                "engine_vm_rss_mb": self.engine_rss_mb,
                "engine_vm_hwm_mb": self.engine_hwm_mb,
                "kv_len": float(parts[3]),
                "kv_cap": float(parts[4]),
            }
        return {"engine_vm_rss_mb": self.engine_rss_mb, "engine_vm_hwm_mb": self.engine_hwm_mb}

    def footprint_mb(self) -> float:
        return round(self.file_mb, 2)

    def footprint_breakdown(self) -> Dict[str, float]:
        mem = self.get_engine_memory_mb()
        return {
            "total_mb": round(self.file_mb, 2),
            "engine_vm_rss_mb": round(mem["engine_vm_rss_mb"], 2),
            "engine_vm_hwm_mb": round(mem["engine_vm_hwm_mb"], 2),
            "shortlist_size": float(self.shortlist_size),
        }

    def _step_ids(self, ids: List[int]) -> int:
        resp = self._cmd("STEP " + ",".join(str(x) for x in ids))
        if not resp.startswith("TOK "):
            raise RuntimeError(f"bb4_cli STEP error: {resp}")
        return int(resp.split()[1])

    def act_step(self, step_input: Dict[str, Any], tok: Any = None, **kwargs: Any) -> Dict[str, Any]:
        """Drop-in `act_step` identical to `V4ThinkAgent.act_step`, executing inside standalone C++ `bb4_cli`."""
        t0 = time.perf_counter()
        use_tok = tok or self.tok
        parts = format_v4_prompt_parts(step_input)
        max_think = int(kwargs.get("max_think_tokens", self.max_think_tokens))
        max_act = int(kwargs.get("max_action_tokens", self.max_action_tokens))

        if self.use_prefix_cache:
            p_ids = use_tok.encode(parts["static_prefix"]).ids
            s_ids = use_tok.encode(parts["dynamic_suffix"]).ids
            ph = parts["prefix_hash"]
            p_csv = ",".join(str(x) for x in p_ids)
        else:
            p_ids = []
            s_ids = use_tok.encode(parts["full_prompt"]).ids
            ph = "-"
            p_csv = "-"

        # Guard max_ctx gracefully by trimming dynamic suffix only if unusually long
        budget_prompt = self.max_ctx - max_think - max_act - 24
        if len(p_ids) + len(s_ids) > budget_prompt and budget_prompt > len(p_ids) + 32:
            keep_s = budget_prompt - len(p_ids)
            s_ids = s_ids[-keep_s:]

        s_csv = ",".join(str(x) for x in s_ids)
        resp = self._cmd(f"PREFILL {ph} {p_csv} {s_csv}")
        if not resp.startswith("TOK "):
            raise RuntimeError(f"bb4_cli PREFILL error: {resp}")
        rparts = resp.split()
        next_tok = int(rparts[1])
        prefix_hit = bool(int(rparts[2]))
        prefill_ms = float(rparts[3])
        self.engine_rss_mb = float(rparts[4])
        self.engine_hwm_mb = float(rparts[5])
        self._cached_prefix_hash = ph if self.use_prefix_cache else None

        t_dec0 = time.perf_counter()
        think_toks: List[int] = []
        action_toks: List[int] = []
        closed_think = False
        cur_pos = len(p_ids) + len(s_ids)

        # Phase 1: Budgeted <think>
        for _ in range(max_think):
            if cur_pos >= self.max_ctx - 8 or next_tok in self.eos_ids:
                break
            if self.think_close_id is not None and next_tok == self.think_close_id:
                closed_think = True
                next_tok = self._step_ids([next_tok])
                cur_pos += 1
                break
            think_toks.append(next_tok)
            if self.think_close_id is None and "</think>" in use_tok.decode(think_toks[-4:]):
                closed_think = True
                next_tok = self._step_ids([next_tok])
                cur_pos += 1
                break
            next_tok = self._step_ids([next_tok])
            cur_pos += 1

        if not closed_think and next_tok not in self.eos_ids and cur_pos < self.max_ctx - 8:
            next_tok = self._step_ids(self.force_close_ids)
            cur_pos += len(self.force_close_ids)

        # Phase 2: Action JSON with balanced-brace early stop!
        brace_depth = 0
        seen_open_brace = False
        in_str = False
        esc = False

        for _ in range(max_act):
            if cur_pos >= self.max_ctx - 2 or next_tok in self.eos_ids:
                break
            action_toks.append(next_tok)
            piece = use_tok.decode([next_tok])
            for ch in piece:
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch == "{":
                        brace_depth += 1
                        seen_open_brace = True
                    elif ch == "}":
                        brace_depth -= 1
            if seen_open_brace and brace_depth <= 0:
                break
            next_tok = self._step_ids([next_tok])
            cur_pos += 1

        decode_ms = (time.perf_counter() - t_dec0) * 1000.0
        n_dec = len(think_toks) + len(action_toks)
        n_pp = len(s_ids) + (0 if prefix_hit else len(p_ids))
        self.total_prefill_ms += prefill_ms
        self.total_decode_ms += decode_ms
        self.total_prefill_tokens += n_pp
        self.total_decode_tokens += n_dec

        thought_str = use_tok.decode(think_toks).replace("</think>", "").strip()
        action_str = use_tok.decode(action_toks).strip()
        action_dict, note_txt, repairs = parse_and_validate_v4_action(
            raw_action_text=action_str,
            elements=parts["elements"],
            available_apps=parts["available_apps"],
            current_url=parts["current_url"],
        )
        action_dict["_brain_meta"] = {
            "brain": f"BB4Fast({self.preset})",
            "op": action_dict.get("action", "done").upper(),
            "thought": thought_str[:240],
            "raw_action": action_str[:160],
            "note": note_txt,
            "repairs": repairs,
            "prefix_cache_hit": bool(prefix_hit),
            "prefix_tokens": len(p_ids),
            "suffix_tokens": len(s_ids),
            "think_tokens": len(think_toks),
            "action_tokens": len(action_toks),
            "think_budget_truncated": int(not closed_think),
            "prefill_ms": round(prefill_ms, 1),
            "decode_ms": round(decode_ms, 1),
            "decode_tok_s": round(n_dec / max(decode_ms / 1000.0, 1e-6), 2),
            "engine_vm_rss_mb": round(self.engine_rss_mb, 2),
            "engine_vm_hwm_mb": round(self.engine_hwm_mb, 2),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
        return action_dict
