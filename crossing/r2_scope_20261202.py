"""Active paper scope after the user's December 2 removal of size 672."""

MAIN_SIZES = (84, 182, 252, 378)
FOLLOWUP_SIZES = (378,)
DRAWS = (1, 2, 3)
VARIANTS = ("E", "D1", "D2")
FOLLOWUPS = tuple((kind, n, d) for n in FOLLOWUP_SIZES for kind in VARIANTS for d in DRAWS)


def retained_queue_state(state, completed):
    """Recognize the already-loaded controller meeting the retired-input fence.

    Its raw receipt stays untouched. Never turn another error or an incomplete
    retained roster into a completion.
    """
    if (set(completed) == set(FOLLOWUPS)
            and state.get("phase") == "R2_BLOCKED"
            and state.get("tag") == "E-u672-d1"
            and "No such file or directory" in state.get("reason", "")
            and "u672-d1-20261126.qids.json" in state["reason"]):
        return {**state, "phase": "queue_completed", "expected": len(FOLLOWUPS),
                "legacy_exit": "retired 672 input denied before inference"}
    return state
