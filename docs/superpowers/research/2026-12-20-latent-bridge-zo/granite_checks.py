"""Input contracts for the Granite names game, schema 4. No inference imports."""

import gzip
import hashlib
import io
import math
from contextlib import contextmanager


def check(valid, reason):
    if not valid:
        raise ValueError(reason)


def index(value, limit, field):
    check(type(value) is int and 0 <= value < limit, f"invalid {field}: {value!r}")


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


class DigestReader(io.RawIOBase):
    """Observe exactly the compressed bytes read through this handle."""

    def __init__(self, source):
        super().__init__()
        self.source = source
        self.digest = hashlib.sha256()

    def readable(self):
        return True

    def readinto(self, buffer):
        size = self.source.readinto(buffer)
        if size:
            self.digest.update(memoryview(buffer)[:size])
        return size


@contextmanager
def row_stream(path):
    with open(path, "rb", buffering=0) as source, DigestReader(source) as raw:
        with io.BufferedReader(raw) as compressed:
            with gzip.open(compressed, "rt", encoding="utf-8") as text:
                yield text, raw.digest
                check(text.read(1) == "", "rows stream not exhausted")
            check(compressed.read(1) == b"", "unread compressed data")


def marker(row, current):
    check(isinstance(row, dict), "expected a row object")
    if "seed_complete" not in row:
        index(row["seed"], 5, "seed")
        check(row["seed"] == current, "interleaved or unexpected seed")
        return False
    check(set(row) == {"seed_complete"}, "unexpected fields in marker")
    index(row["seed_complete"], 5, "seed_complete")
    check(row["seed_complete"] == current, "marker out of order")
    return True


def design(names, seeds):
    """Construct the reference domain independently of any scored row."""
    check(len(names) == len(set(names)) == 143, "invalid name inventory")
    check(all(isinstance(n, str) and n for n in names), "invalid name")
    order = {name: i for i, name in enumerate(names)}
    check(len(seeds) == 5, "expected five seeds")
    expected = {}
    for number, item in enumerate(seeds):
        index(item["seed"], 5, "summary seed")
        check(item["seed"] == number, "summary seed order")
        templates = item["game_templates"]
        check(len(templates) == len(set(templates)) == 4, "four game templates required")
        check(all(type(t) is int and t >= 0 for t in templates), "invalid template")
        for regime, count in (("held_out_names", 4), ("seen_names", 1)):
            splits = item["regimes"][regime]["splits"]
            check(len(splits) == count, "wrong outer fold count")
            covered = set()
            for fold, split in enumerate(splits):
                train, test = split["train_names"], split["test_names"]
                check(len(set(train)) == len(train), "repeated training name")
                check(len(set(test)) == len(test) and test, "invalid test inventory")
                pool = frozenset(test)
                check(pool <= order.keys() and covered.isdisjoint(pool), "invalid test partition")
                covered.update(pool)
                required = set(order) - pool if count > 1 else set(order)
                check(set(train) == required, "incorrect training membership")
                check(split["test_templates"] == templates, "test template order differs")
                check(all(type(t) is int for t in split["test_templates"]), "test template type")
                check(set(templates).isdisjoint(split["train_templates"]), "template leak")
                for name in test:
                    for j, template in enumerate(templates):
                        expected[number, regime, name, template] = fold, (order[name] + j) % 4, pool
            check(covered == set(order), "missing test names")
    return expected


def validate_row(row, expected):
    condition = row["condition"]
    index(row["fold"], 4, "fold")
    index(row["correct_label"], 4, "correct label")
    index(row["predicted_label"], 4, "predicted label")
    check(type(row["template"]) is int, "invalid row template")
    key = row["seed"], row["regime"], row["target"], row["template"]
    check(key in expected, "row outside the name by template design")
    fold, label, pool = expected[key]
    check(row["fold"] == fold and row["correct_label"] == label, "fold or label differs")
    names = row["candidates"]
    check(isinstance(names, list) and len(names) == len(set(names)) == 4, "invalid candidates")
    check(pool.issuperset(names) and names[label] == row["target"], "candidate membership")
    check(type(row["correct"]) is bool, "non-boolean correctness")
    check(row["correct"] == (row["predicted_label"] == label), "incorrect correctness flag")
    for field in ("logp_correct", "delta_accuracy_vs_no_message", "delta_logp_vs_no_message"):
        check(finite(row[field]), f"nonfinite {field}")
    if condition == "deranged":
        check("derangement" in row, "missing draw")
        index(row["derangement"], 4, "draw")
    else:
        check("derangement" not in row, "unexpected draw")
    if condition in ("deranged", "deranged_in_candidates"):
        check(row["donor"] in pool and row["donor"] != row["target"], "invalid donor")
        if condition == "deranged_in_candidates":
            check(row["donor"] in names, "forced donor missing from candidates")
    else:
        check("donor" not in row, "unexpected donor")


def same_value(expected, observed, tolerance):
    if type(observed) is float:
        return finite(expected) and finite(observed) and abs(expected - observed) <= tolerance
    if isinstance(observed, list):
        return (
            type(expected) is list
            and len(expected) == len(observed)
            and all(same_value(a, b, tolerance) for a, b in zip(expected, observed, strict=True))
        )
    return type(expected) is type(observed) and expected == observed


def validate_fits(found, held_out, grid):
    check(len(found) == (4 if held_out else 1), "number of fits")
    if held_out:
        for record in found:
            index(record["fold"], 4, "fit fold")
        check({r["fold"] for r in found} == set(range(4)), "duplicate fit fold")
    else:
        check("fold" not in found[0], "unexpected seen-name fold")
    check(grid and all(finite(x) and x > 0 for x in grid), "invalid penalty grid")
    check(all(a < b for a, b in zip(grid, grid[1:], strict=False)), "penalty grid order")
    for record in found:
        alpha = record["alpha"]
        check(finite(alpha) and alpha in grid, "penalty not on grid")
        edge = alpha in (grid[0], grid[-1])
        check(record["lambda_at_grid_edge"] is edge, "incorrect grid-edge flag")
