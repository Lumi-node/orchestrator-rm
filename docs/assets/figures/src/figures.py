#!/usr/bin/env python3
"""README figures for orchestrator-rm. Run: python3 figures.py (writes next to src/)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figkit import Fig  # noqa: E402

OUT = Path(__file__).resolve().parent.parent


def learn() -> Fig:
    """Two traces with one answer become a preference, and the preference trains a scorer."""
    f = Fig(
        850, 372,
        "Two agent traces answer the same query, Compute: 42 + 58, with the same answer, 100. "
        "One calls only the calculator agent; the other calls five agents. The pair generator "
        "treats the cheaper trace as the winner. The reward model reads each trace and is "
        "trained so that the winner gets the higher score.",
    )
    f.tag(24, 22, "Same answer, different cost")
    f.group(24, 34, 802, 146, "query: Compute: 42 + 58")
    bw, bh, gap = 96, 34, 16
    # row A
    f.text(40, 80, "efficient", "name")
    f.text(40, 97, "1 call", "note")
    f.box(150, 70, bw, bh, "calculator", mono=True, id="a1")
    f.box(150 + bw + gap, 70, 104, bh, "answer 100", id="aa")
    f.link("a1", "aa")
    # row B
    f.text(40, 136, "wasteful", "name")
    f.text(40, 153, "5 calls", "note")
    names = ["searcher", "planner", "calculator", "verifier", "summarizer"]
    for i, n in enumerate(names):
        f.box(150 + i * (bw + gap), 126, bw, bh, n, mono=True, id=f"b{i}")
        if i:
            f.link(f"b{i - 1}", f"b{i}")
    f.box(150 + 5 * (bw + gap), 126, 104, bh, "answer 100", id="bb")
    f.link("b4", "bb")

    y, w, h = 214, 200, 62
    xs = [24, 24 + w + 101, 24 + 2 * (w + 101)]
    f.box(xs[0], y, w, h, "Pair", "PairGenerator", id="p")
    f.box(xs[1], y, w, h, "Score", "OrchestratorRewardModel", kind="accent", id="m")
    f.box(xs[2], y, w, h, "Use", "Orchestrator", id="u")
    f.link("p", "m", "winner, loser")
    f.link("m", "u", "score")
    notes = [
        "Groups traces with the same answer. The one with lower cost (tokens + 100 per call) wins.",
        "TraceEncoder reads the events; a small head gives one number. Trained so the winner scores higher.",
        "The score can serve as the reward for a policy that picks the next agent.",
    ]
    for i, n in enumerate(notes):
        f.text(xs[i] + w / 2, y + h + 20, n, "note", "middle", width=w + 20)
    f.text(24, 364, "No human labels: the cost of each trace is the label.", "say")
    return f


if __name__ == "__main__":
    print(learn().save(OUT / "learn"))
