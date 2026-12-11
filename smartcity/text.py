"""StateTextConverter: turns the numeric city state into an English description
that an LLM can reason about. Deterministic f-string template, no AI involved."""
from .traffic import ZONE_NAMES


def _load_word(x):
    return ("critically high" if x >= 0.9 else "high" if x >= 0.75 else
            "moderate" if x >= 0.45 else "low" if x >= 0.2 else "idle")


def _trend_word(d):
    return ("rising fast" if d > 0.08 else "rising" if d > 0.03 else
            "falling" if d < -0.03 else "steady")


def state_to_text(c, n_zones, n_fog):
    hh = int(c["hour"]); mm = int((c["hour"] - hh) * 60)
    lines = [f"Time {hh:02d}:{mm:02d}."]
    for z in range(n_zones):
        lines.append(
            f"Zone {ZONE_NAMES[z]} edge CPU {c['load'][z]*100:.0f}% ({_load_word(c['load'][z])}), "
            f"traffic density {c['traffic'][z]:.2f} ({_trend_word(c['trend'][z])}), "
            f"queue wait {c['wait_ms'][z]:.0f} ms.")
    for f in range(n_fog):
        s = n_zones + f
        lines.append(f"Fog {f+1} CPU {c['load'][s]*100:.0f}%, queue wait {c['wait_ms'][s]:.0f} ms.")
    lines.append(f"Cloud queue wait {c['wait_ms'][-1]:.0f} ms (network round trip ~120 ms).")
    return "\n".join(lines)
