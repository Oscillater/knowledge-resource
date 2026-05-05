"""Token usage tracker for LLM API calls.

A process-wide singleton that the four Yunwu-backed clients
(`QwenAPIGenerator`, `LLMDecomposer`, `LLMJudgeNLI`, `LLMParaphraser`)
report into. Used by `scripts/run_pipeline.py` to print an end-of-run
breakdown so we can calibrate `docs/yunwu-pricing.md` against real
consumption.

Prices are USD per 1K tokens, **already including the 1.5× yunwu group
multiplier** — the same numbers shown in `docs/yunwu-pricing.md`. Models
not listed here record token counts but show "unknown" for cost.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

# (prompt_usd_per_1k, completion_usd_per_1k), with 1.5× yunwu group multiplier.
PRICE_PER_1K_USD: dict[str, tuple[float, float]] = {
    "gpt-4o": (0.0375, 0.120),
    "gpt-4o-mini": (0.0021, 0.120),
    "deepseek-v3": (0.030, 0.120),
    "deepseek-chat": (0.030, 0.045),
    "qwen2.5-72b-instruct": (0.060, 0.090),
    "qwen2.5-7b-instruct": (0.0075, 0.060),
}

USD_TO_CNY = 7.0


@dataclass
class _ModelCounter:
    n_calls: int = 0
    prompt_tok: int = 0
    completion_tok: int = 0


class TokenUsageTracker:
    def __init__(self) -> None:
        self._counters: dict[str, _ModelCounter] = defaultdict(_ModelCounter)
        self._lock = threading.Lock()

    def record(self, model: str, prompt_tok: int, completion_tok: int) -> None:
        with self._lock:
            c = self._counters[model]
            c.n_calls += 1
            c.prompt_tok += int(prompt_tok)
            c.completion_tok += int(completion_tok)

    def record_response(self, model: str, resp: Any) -> None:
        """Tolerantly extract token counts from an OpenAI-style response."""
        usage = getattr(resp, "usage", None)
        if usage is None:
            return
        p = getattr(usage, "prompt_tokens", None)
        c = getattr(usage, "completion_tokens", None)
        if p is None or c is None:
            return
        self.record(model, p, c)

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()

    def summary(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        with self._lock:
            for model, c in sorted(self._counters.items()):
                p_price, c_price = PRICE_PER_1K_USD.get(model, (0.0, 0.0))
                known = model in PRICE_PER_1K_USD
                usd = (c.prompt_tok * p_price + c.completion_tok * c_price) / 1000.0
                rows.append(
                    {
                        "model": model,
                        "n_calls": c.n_calls,
                        "prompt_tok": c.prompt_tok,
                        "completion_tok": c.completion_tok,
                        "usd": usd,
                        "cny": usd * USD_TO_CNY,
                        "known_price": known,
                    }
                )
        return rows

    def format_summary(self) -> str:
        rows = self.summary()
        if not rows:
            return "== Token usage summary ==\n  (no LLM calls recorded)"

        header = f"{'model':<28} {'n_calls':>8} {'prompt_tok':>12} {'completion_tok':>16} {'USD':>10} {'CNY≈':>10}"
        bar = "-" * len(header)
        lines = ["== Token usage summary ==", header, bar]
        tot_calls = tot_p = tot_c = 0
        tot_usd = 0.0
        any_unknown = False
        for r in rows:
            tag = "" if r["known_price"] else "  (unknown price)"
            lines.append(
                f"{r['model']:<28} {r['n_calls']:>8} {r['prompt_tok']:>12} "
                f"{r['completion_tok']:>16} ${r['usd']:>8.4f} ¥{r['cny']:>8.3f}{tag}"
            )
            tot_calls += r["n_calls"]
            tot_p += r["prompt_tok"]
            tot_c += r["completion_tok"]
            tot_usd += r["usd"]
            if not r["known_price"]:
                any_unknown = True
        lines.append(bar)
        lines.append(
            f"{'TOTAL':<28} {tot_calls:>8} {tot_p:>12} {tot_c:>16} "
            f"${tot_usd:>8.4f} ¥{tot_usd * USD_TO_CNY:>8.3f}"
        )
        if any_unknown:
            lines.append("(rows marked 'unknown price' contribute $0 to TOTAL)")
        return "\n".join(lines)


_TRACKER = TokenUsageTracker()


def get_tracker() -> TokenUsageTracker:
    return _TRACKER
