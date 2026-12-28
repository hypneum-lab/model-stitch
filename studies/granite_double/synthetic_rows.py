"""Generate an artificial D1 archive, for scorer validation only. Never read a model."""

import gzip
import json
import sys
from pathlib import Path

from design import COLORS, PAIRS, factors

NOUNS = (("cube", "ball"), ("box", "cup"), ("book", "chair"), ("bottle", "plate"))
DIRECT = (
    "full_text",
    "full_text_sender_order",
    "native_R0",
    "no_message",
    "text_first_only",
    "text_second_only",
)
LABELS = "ABCD"
SEED = 28101


def generate(design, output):
    questions = {
        (q["profile_id"], q["object_index"]): q for q in design["queries"] if q["seed"] == SEED
    }

    def write(pid, obj, condition, fit=None, source=None):
        pair, context = divmod(pid, 32)
        a, t = factors(context)
        question = questions[pid, obj]
        menu = question["candidates"]
        colors = [COLORS[k] for k in PAIRS[pair]]
        sender_nouns = NOUNS[a][::-1] if context >= 16 else NOUNS[a]
        target = LABELS[menu.index(colors[obj])]
        row = dict(
            seed=SEED,
            profile_id=pid,
            object_index=obj,
            condition=condition,
            template=t,
            context=context,
            nouns=NOUNS[a],
            ordered_pair=colors,
            sender_order="reversed" if context >= 16 else "forward",
            sender_nouns=sender_nouns,
            receiver_nouns=sender_nouns if condition == "full_text_sender_order" else NOUNS[a],
            fit_order="both" if fit else None,
            question_template=question["question_template"],
            candidates=menu,
            correct_label=target,
        )
        if fit:
            row.update(
                fold=fit["fold"],
                omit_noun=fit["n"],
                omit_template=fit["t"],
                regime="crossed",
                receiver_block=0,
            )
        winner = (
            "A" if condition in ("no_message", "text_first_only", "text_second_only") else target
        )
        if source:
            donor = {
                "intact": pid,
                "swapped": PAIRS.index(PAIRS[pair][::-1]) * 32 + context,
                "deranged": question["deranged_id"],
            }[condition]
            x, y = PAIRS[donor // 32]
            dcolors = [COLORS[x], COLORS[y]]
            row.update(
                source=source,
                sender_block=11,
                donor_profile_id=donor,
                donor_pair=dcolors,
                donor_offset=(y - x) % 6,
            )
            # Controlled role reversal only on held templates for End and
            # reversed mentions for the position-only comparator.
            reverse = (source == "delimiter_token" and fit["t"] == t) or (
                source == "two_slot_positional" and context >= 16
            )
            winner = LABELS[menu.index(dcolors[obj ^ int(reverse)])]
        row.update(
            correct=winner == target,
            predicted_label=winner,
            logp_correct=0.0,
            label_logits={x: float(winner == x) for x in LABELS},
        )
        output.write(json.dumps(row, separators=(",", ":")) + "\n")

    for name in DIRECT:
        for pid, obj in questions:
            write(pid, obj, name)
    for fit in design["fits"]:
        for pair in fit["test_pairs"]:
            for context in fit["test_contexts"]:
                pid = pair * 32 + context
                for obj in range(2):
                    write(pid, obj, "receiver_to_receiver", fit)
                    for src in (
                        "delimiter_token",
                        "second_colour_token",
                        "two_slot",
                        "two_slot_positional",
                    ):
                        for condition in ("intact", "swapped", "deranged"):
                            write(pid, obj, condition, fit, src)


if __name__ == "__main__":
    with gzip.open("synthetic.jsonl.gz", "xt", compresslevel=1) as stream:
        generate(json.loads(Path(sys.argv[1]).read_bytes()), stream)
