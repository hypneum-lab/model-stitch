"""D1 stimulus schedule, with no ML imports or model calls."""

import json
import random
import sys
from itertools import product
from pathlib import Path

COLORS = ("red", "blue", "green", "yellow", "black", "white")
PAIRS = [(i, (i + offset) % 6) for offset in range(1, 6) for i in range(6)]
SEEDS = (28101, 28102)
ALPHA = 0.001


def matching(fold):
    return [(5, fold)] + [((fold + j) % 5, (fold - j) % 5) for j in (1, 2)]


def factors(context):
    return context % 4, (context // 4 + context % 4) % 4


def make_fit(fold, n, t):
    held = sorted(PAIRS.index(p) for edge in matching(fold) for p in (edge, edge[::-1]))
    train, test = [], []
    for context in range(32):
        noun, template = factors(context)
        if noun != n and template != t:
            train.append(context)
        if (noun - n) % 4 < 2 and (template - t) % 4 < 2:
            test.append(context)
    return dict(
        fold=fold,
        n=n,
        t=t,
        test_pairs=held,
        train_pairs=[i for i in range(30) if i not in held],
        train_contexts=train,
        test_contexts=test,
    )


def questions(seed):
    # All four primaries (orientation x mention order) share exactly the same
    # alternatives. Cycle positions so each label is correct equally often.
    rng = random.Random(seed)
    queries = []
    for fold in range(5):
        edges = matching(fold)
        for group in range(4):
            direction = rng.choice((1, 2))
            shifts = list(range(4))
            rng.shuffle(shifts)
            for i, edge in enumerate(edges):
                other = edges[(i + direction) % 3]
                if rng.randrange(2):
                    other = other[::-1]
                menu = [COLORS[k] for k in edge + other]
                rng.shuffle(menu)
                prompts = [rng.randrange(2) for _ in range(2)]
                for j, shift in enumerate(shifts):
                    # Group consecutive Latin-square rows; equal number of
                    # correct choices in each of the four label positions.
                    choices = menu[shift:] + menu[:shift]
                    for order in range(2):
                        ctx = 16 * order + group * 4 + j
                        for flip in range(2):
                            p = PAIRS.index(edge[::-1] if flip else edge)
                            donor = PAIRS.index(other[::-1] if flip else other)
                            for q in range(2):
                                queries.append(
                                    dict(
                                        seed=seed,
                                        profile_id=p * 32 + ctx,
                                        object_index=q,
                                        candidates=choices,
                                        question_template=prompts[q],
                                        deranged_id=donor * 32 + ctx,
                                    )
                                )
    return sorted(queries, key=lambda x: (x["profile_id"], x["object_index"]))


def design():
    return dict(
        colors=list(COLORS),
        seeds=list(SEEDS),
        alpha=ALPHA,
        fits=[make_fit(*f) for f in product(range(5), range(4), range(4))],
        queries=[q for seed in SEEDS for q in questions(seed)],
    )


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x") as stream:
        json.dump(design(), stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
        stream.write("\n")
