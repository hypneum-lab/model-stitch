# ruff: noqa  (standalone derivation script)
"""Derive cells from the compose_bridge run of the Granite pair (gr-compose).

Usage: make_cells22.py <summary json> <rows jsonl.gz> <out json>
The output file must not exist. Standard library only, Python >= 3.10, with the
sibling granite_checks.py (hashing row reader).

Counterpart of make_cells15.py (compose_bridge_full4, Qwen pair): same output
layout, but the expected design is rebuilt here from the definitions of
compose_bridge.py instead of being read from the summary or from the rows. On
2026-12-27, make_cells15.py --expect-cells 88 run on the same two inputs made
323805 comparisons with 0 mismatch and wrote equal "cells" and "controls".

Recounted from the rows and compared with the summary, with strict types (a bool
or a float never stands for an int): every field of every control, condition and
mean_only summary, pooled, per query, per sender order and per order and query
(totals, correct, accuracies, predicted labels and their distribution, presence,
binding, rates, mean log probability, donor follow, both deltas against
no_message, modal-label fields of the no_message control); the swapped
by_donor_fit_status strata and the donor_fit_status strings; the paired
contrasts, pooled over orders and per order, each also per query (per-pair and
mean differences, binding and presence point contrasts); the seen_pairs
threshold flags; intact_by_alpha at the selected alpha, for a cell and seed
whose folds all select the same alpha.

Checked on every row: exact field set and types; the profile (context, nouns,
template, colours, sender order) of its id; fit_order; the position of the
correct label among the candidates; one candidate list and question per seed,
item and query; predicted_label is the argmax of label_logits, correct and
logp_correct follow from them; one donor per seed, condition and profile, of the
form that condition requires; the row belongs to the design and is not repeated.
Each (seed, cell, regime, condition) group must then be complete.

Checked across cells: no_message and mean_only summaries of a seed and regime are
identical for all sources and sender blocks.

Checked against constants (compose_bridge.py at commit 944c8d7 for the texts and
thresholds): sha256 of both inputs, 1039680 rows, run options, 63141 forwards,
control_thresholds, seed_dependence, intact_by_alpha_note, test side of every
measured split, matched fit assignment.

Selections (inner games write no rows) are required for exactly the folds of the
regime and checked for internal consistency: chosen alpha against the recorded
criteria, tie count, grid edge and saturation flags, best-second gaps; the
pooled inner accuracy curve is a count over the inner validation rows; where the
inner validation holds both orders, the two per-order game curves (accuracy and
log probability) average to the pooled ones.

intact_by_alpha entries away from the selected alpha have no rows. They are only
checked for coherence, at every level (pooled, per query, per order, per order
and query): counts, presence, binding, other_present_rate, predicted labels,
donor follow equal to accuracy, deltas against the recounted no_message,
non-positive log probability, queries and orders adding up.

NOT recomputed, copied from the summary or left unchecked:
- bootstrap intervals and their draw counts (numpy generator); intervals are
  only checked to be ordered and, for accuracy, binding and presence, in [-1, 1];
- the intact_by_alpha values away from the selected alpha, beyond the coherence
  above; their predicted_label_distribution and accuracy_by_correct_label;
- inner criteria and accuracies of the selections beyond the consistency above,
  the per-order reconstruction errors, and the penalties (positive and finite);
- the random draws themselves (candidates, donors, inner folds);
- the train side and inner folds of the splits, and the unmeasured splits;
- the model paths and device of config, the model revisions, code_sha256;
- site_audit, reading_notes, outcome_guide, site_definitions;
- forward counts by phase beyond their sum, and the plan entries other than
  total, per_seed and cells.

Any mismatch, or an input other than the recorded run, stops the script with a
non-zero exit and no output.
"""
import gzip, hashlib, json, math, os, statistics, sys
from collections import Counter
from dataclasses import dataclass
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

# Load the exact sibling even in isolated Python, independent of the working directory.
_spec = spec_from_file_location("granite_checks", Path(__file__).with_name("granite_checks.py"))
if _spec is None or _spec.loader is None:
    raise ImportError("Cannot load the sibling granite_checks.py")
checks = module_from_spec(_spec)
_spec.loader.exec_module(checks)

SUMMARY_SHA = "ee3025891e7f1c224738f66de4fadbf61534a3e978871a762fc660a768c7f156"
ROWS_SHA = "ef9f4d15be7154b71480a3dc34603bebd07e5ff20d019f28e70fda1c73228788"
ROWS = 1039680
FORWARDS = 63141

COLOURS = ("red", "blue", "green", "yellow", "black", "white")
OBJECT_PAIRS = (("cube", "ball"), ("box", "cup"), ("book", "chair"), ("bottle", "plate"))
PAIRS = tuple((i, (i + f) % 6) for f in range(1, 6) for i in range(6))
BASE, CONTEXTS = 16, 32
LABELS = "ABCD"
ORDERS = ("forward", "reversed")
DONOR_CONDITIONS = ("intact", "deranged", "swapped", "single_change_first", "single_change_second")
CONDITIONS = DONOR_CONDITIONS + ("no_message", "mean_only")
CONTROLS = ("full_text", "full_text_sender_order", "no_message", "native_R0",
            "text_first_only", "text_second_only")
CONTRASTS = ("deranged", "no_message")
SOURCES = ("two_slot", "delimiter_token", "second_colour_token", "two_slot_positional")
REGIMES = (
    "seen_pairs", "seen_pairs_fit_forward", "seen_pairs_fit_reversed", "held_out_templates",
    "held_out_noun_pairs", "seen_pairs_matched_a", "seen_pairs_fit_forward_half_a",
    "seen_pairs_fit_reversed_half_a", "seen_pairs_matched_b", "seen_pairs_fit_forward_half_b",
    "seen_pairs_fit_reversed_half_b",
)
HOLDOUTS = ("held_out_templates", "held_out_noun_pairs")
GRID = (1e-05, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
RECEIVER_CONTROL_ALPHA = 0.1  # min of ridge_bridge.GAME_ALPHAS, not of the run grid
RECEIVER = 0
# compose_bridge.py and twoobj.py at commit 944c8d7, the code of the run.
SEEN_MIN = 0.80
CONTROL_THRESHOLDS = dict(
    native_and_text_min=0.95,
    carrier_accuracy_center=0.25,
    carrier_accuracy_tolerance=0.05,
    recorded_carrier_label_A_min=0.75,
    recorded_seen_pairs_min=SEEN_MIN,
    receiver_to_receiver_min=0.95,
)
SEED_DEPENDENCE = (
    "The outer folds of held_out_pairs*, held_out_templates, held_out_noun_pairs "
    "and seen_pairs* are fixed. Seeds change queries, candidates and donors, "
    "and the inner context folds of seen_pairs* (shared across fitted orders). "
    "For a given cell and fold, when fits select the same alpha, the fitted map "
    "is the same across seeds. Seeds share source states and are not replications."
)
ALPHA_CURVE_NOTE = "Outer-set diagnostic, not used for selection."
TOL = 1e-9
ROW_FIELDS = frozenset(
    "seed condition profile_id context nouns sender_order fit_order sender_nouns receiver_nouns "
    "template ordered_pair object_index question_template candidates correct_label "
    "predicted_label correct logp_correct label_logits".split()
)
DONOR_FIELDS = frozenset(("donor_profile_id", "donor_pair", "donor_offset"))


@dataclass(frozen=True)
class Design:
    """The measured product. The defaults are the recorded run; tests shrink it."""

    seeds: tuple = (0, 1, 2)
    sources: tuple = SOURCES
    sender_blocks: tuple = (11, 21)
    regimes: tuple = REGIMES
    forwards: int = FORWARDS
    rows: int = ROWS


class Stop(Exception):
    pass


def require(ok, *what):
    if not ok:
        raise Stop(" ".join(map(str, what)))


# ---- the design, rebuilt from compose_bridge.py
def seen_test_contexts():
    return tuple(range(BASE - 4, BASE)) + tuple(range(CONTEXTS - 4, CONTEXTS))


def test_folds(regime):
    """{fold: scored contexts} of a measured regime."""
    if regime not in HOLDOUTS:
        return {0: seen_test_contexts()}
    factor = (lambda b: (b // 4 + b % 4) % 4) if regime == "held_out_templates" else (lambda b: b % 4)
    return {f: tuple(c for c in range(CONTEXTS) if factor(c % BASE) == f) for f in range(4)}


def fit_order(regime):
    if regime is None:
        return None
    if "_fit_" in regime:
        return regime.rsplit("_fit_", 1)[1].split("_")[0]
    return "both_matched" if "_matched_" in regime else "both"


def inner_rows(regime):
    """Rows scored by the inner games of one outer fold."""
    if "_half_" in regime:
        contexts = 6
    elif "_fit_" in regime or "_matched_" in regime or regime == "held_out_noun_pairs":
        contexts = 12
    else:
        contexts = 24
    return 2 * len(PAIRS) * contexts


def inner_has_both_orders(regime):
    return regime != "held_out_noun_pairs" and "_fit_" not in regime


def matched_contexts(tag):
    flip = "ab".index(tag)
    return tuple(b + BASE * ((b % 4 + b // 8 + flip) % 2) for b in range(BASE))


def profile(pid):
    pair, context = divmod(pid, CONTEXTS)
    base = context % BASE
    return dict(
        pair=pair,
        context=context,
        order="reversed" if context >= BASE else "forward",
        nouns=list(OBJECT_PAIRS[base % 4]),
        template=(base // 4 + base % 4) % 4,
        colours=[COLOURS[i] for i in PAIRS[pair]],
    )


PROFILES = tuple(profile(i) for i in range(len(PAIRS) * CONTEXTS))


def items_of(contexts):
    """Item = 2 * profile id + object index."""
    return tuple(
        2 * (pair * CONTEXTS + c) + obj for pair in range(len(PAIRS)) for c in contexts for obj in (0, 1)
    )


def expected_groups(design):
    """{(seed, source, sender, receiver, regime, condition): {item: fold or None}}"""
    everything = dict.fromkeys(items_of(range(CONTEXTS)))
    seen = dict.fromkeys(items_of(seen_test_contexts()))
    folded = {
        reg: {i: f for f, contexts in test_folds(reg).items() for i in items_of(contexts)}
        for reg in design.regimes
    }
    groups = {}
    for seed in design.seeds:
        for name in CONTROLS:
            groups[seed, None, None, None, None, name] = everything
        groups[seed, None, None, RECEIVER, "seen_pairs", "receiver_to_receiver"] = seen
        for reg in design.regimes:
            groups[seed, None, None, RECEIVER, reg, "mean_only"] = folded[reg]
            for source in design.sources:
                for block in design.sender_blocks:
                    for condition in DONOR_CONDITIONS:
                        groups[seed, source, block, RECEIVER, reg, condition] = folded[reg]
    return groups


# ---- rows
def integer(value, low, high):
    return type(value) is int and low <= value < high


def donor_form(condition, pid, donor):
    """Whether the donor profile is what this condition may draw for that profile."""
    if donor % CONTEXTS != pid % CONTEXTS:
        return False
    a, b = PAIRS[pid // CONTEXTS]
    x, y = PAIRS[donor // CONTEXTS]
    if condition == "intact":
        return (x, y) == (a, b)
    if condition == "swapped":
        return (x, y) == (b, a)
    if condition == "deranged":
        shift = (x - a) % 6
        return shift != 0 and (y - b) % 6 == shift
    if condition == "single_change_first":
        return y == b and x not in (a, b)
    return x == a and y not in (a, b)


class Rows:
    """Validated rows, one compact tuple per (group, item)."""

    def __init__(self, design):
        self.expected = expected_groups(design)
        self.groups = {}
        self.queries = {}  # (seed, item) -> (candidates, question)
        self.donors = {}  # (seed, condition, profile) -> donor profile
        self.shifts = {}  # (seed, context, offset) -> derangement shift
        self.count = 0

    def add(self, r):
        self.count += 1
        at = ("row", self.count)
        require(type(r) is dict, *at, "not an object")
        condition = r.get("condition")
        require(type(condition) is str, *at, "condition")
        meta = set()
        if condition in DONOR_CONDITIONS:
            meta = {"source", "sender_block", "receiver_block", "regime", "fold"} | DONOR_FIELDS
        elif condition == "mean_only":
            meta = {"receiver_block", "regime", "fold"}
        elif condition == "receiver_to_receiver":
            meta = {"receiver_block", "regime"}
        require(set(r) == ROW_FIELDS | meta, *at, "fields", sorted(set(r) ^ (ROW_FIELDS | meta)))
        for name in ("seed", "profile_id", "context", "template", "object_index", "question_template",
                     "sender_block", "receiver_block", "fold", "donor_profile_id", "donor_offset"):
            if name in r:
                require(type(r[name]) is int and r[name] >= 0, *at, "non-integer", name, repr(r[name]))
        seed, pid, obj = r["seed"], r["profile_id"], r["object_index"]
        require(integer(pid, 0, len(PROFILES)) and obj in (0, 1), *at, "profile or query out of range")
        key = (seed, r.get("source"), r.get("sender_block"), r.get("receiver_block"), r.get("regime"),
               condition)
        items = self.expected.get(key)
        require(items is not None, *at, "group outside the design", key)
        item = 2 * pid + obj
        require(item in items, *at, "item outside the group", key, pid, obj)
        where = at + key + ("profile", pid, "query", obj)
        if "fold" in r:
            require(r["fold"] == items[item], *where, "fold")
        g = self.groups.setdefault(key, {})
        require(item not in g, *where, "duplicate row")

        p = PROFILES[pid]
        nouns = p["nouns"]
        sender_nouns = nouns[::-1] if p["order"] == "reversed" else nouns
        for name, value in (
            ("context", p["context"]), ("template", p["template"]), ("nouns", nouns),
            ("ordered_pair", p["colours"]), ("sender_order", p["order"]),
            ("sender_nouns", sender_nouns),
            ("receiver_nouns", sender_nouns if condition == "full_text_sender_order" else nouns),
            ("fit_order", fit_order(r.get("regime"))),
        ):
            require(r[name] == value, *where, name, repr(r[name]))

        candidates, colour = r["candidates"], p["colours"][obj]
        require(type(candidates) is list and len(candidates) == 4 and all(c in COLOURS for c in candidates)
                and len(set(candidates)) == 4, *where, "candidates")
        correct = (p["pair"] + p["context"] + 2 * obj + seed) % 4
        other = p["colours"][1 - obj]
        require(candidates[correct] == colour and other in candidates, *where, "candidate placement")
        require(integer(r["question_template"], 0, 2), *where, "question_template")
        query = (tuple(candidates), r["question_template"])
        require(self.queries.setdefault((seed, item), query) == query, *where, "query differs between rows")

        logits = r["label_logits"]
        require(type(logits) is dict and set(logits) == set(LABELS)
                and all(type(v) is float and math.isfinite(v) for v in logits.values()), *where, "logits")
        values = [logits[label] for label in LABELS]
        predicted = values.index(max(values))
        require(r["correct_label"] == LABELS[correct], *where, "correct_label")
        require(r["predicted_label"] == LABELS[predicted], *where, "predicted_label is not the argmax")
        require(type(r["correct"]) is bool and r["correct"] == (predicted == correct), *where,
                "correct flag")
        top = max(values)
        logp = values[correct] - top - math.log(math.fsum(math.exp(v - top) for v in values))
        require(type(r["logp_correct"]) is float
                and math.isclose(r["logp_correct"], logp, rel_tol=TOL, abs_tol=TOL), *where, "logp_correct")

        donor_hit = None
        if condition in DONOR_CONDITIONS:
            donor = r["donor_profile_id"]
            require(integer(donor, 0, len(PROFILES)) and donor_form(condition, pid, donor), *where,
                    "donor profile")
            x, y = PAIRS[donor // CONTEXTS]
            require(r["donor_pair"] == PROFILES[donor]["colours"] and r["donor_offset"] == (y - x) % 6,
                    *where, "donor pair or offset")
            require(self.donors.setdefault((seed, condition, pid), donor) == donor, *where,
                    "donor differs between rows")
            if condition == "deranged":
                a, b = PAIRS[p["pair"]]
                shift = (x - a) % 6
                require(self.shifts.setdefault((seed, p["context"], (b - a) % 6), shift) == shift,
                        *where, "derangement shift")
            donor_hit = candidates[predicted] == PROFILES[donor]["colours"][obj]
        g[item] = (predicted == correct, predicted, candidates[predicted] in p["colours"],
                   candidates[predicted] == other, donor_hit, r["logp_correct"], correct)

    def finish(self):
        for key, items in self.expected.items():
            got = len(self.groups.get(key, ()))
            require(got == len(items), "incomplete group", key, got, "rows of", len(items))


# ---- comparison
class Copied:
    """A summary value that is not recomputed, only shape-checked."""

    def __init__(self, test):
        self.test = test


def interval(value):
    return (type(value) is list and len(value) == 2
            and all(type(v) is float and math.isfinite(v) for v in value) and value[0] <= value[1])


def rate_interval(value):
    """Interval of a difference of two rates."""
    return interval(value) and -1 <= value[0] and value[1] <= 1


class Audit:
    def __init__(self):
        self.mismatches = []
        self.compared = 0
        self.by_kind = Counter()
        self.copied = Counter()

    def fail(self, *what):
        self.mismatches.append(" ".join(map(str, what)))

    def match(self, kind, where, got, want):
        """Strict recursive comparison of a summary value with a recounted one."""
        if isinstance(want, Copied):
            draws = where[-1] == "defined_bootstrap_draws"
            self.copied["paired bootstrap draw count" if draws else "paired bootstrap interval"] += 1
            if not want.test(got):
                self.fail(kind, where, "unexpected shape", repr(got)[:80])
        elif isinstance(want, dict):
            if type(got) is not dict or set(got) != set(want):
                keys = sorted(set(got) ^ set(want)) if type(got) is dict else repr(got)[:80]
                self.fail(kind, where, "keys differ", keys)
                return
            for name, value in want.items():
                self.match(kind, where + (name,), got[name], value)
        elif isinstance(want, list):
            if type(got) is not list or len(got) != len(want):
                self.fail(kind, where, "list differs", repr(got)[:80])
                return
            for i, value in enumerate(want):
                self.match(kind, where + (i,), got[i], value)
        else:
            self.compared += 1
            self.by_kind[kind] += 1
            same = type(got) is type(want) and (
                math.isclose(got, want, rel_tol=TOL, abs_tol=TOL) if type(want) is float else got == want
            )
            if not same:
                self.fail(kind, where, "summary", repr(got), "rows", repr(want))


def rate(a, b):
    return a / b if b else None


def stats(items, table, base, donors, swapped=False, modal=False):
    n = len(items)
    values = [table[i] for i in items]
    correct = sum(v[0] for v in values)
    present = sum(v[2] for v in values)
    labels = Counter(v[1] for v in values)
    by_label = [[v[0] for v in values if v[6] == k] for k in range(4)]
    out = dict(
        total=n,
        accuracy=correct / n,
        correct=correct,
        mean_logp_correct=math.fsum(v[5] for v in values) / n,
        predicted_labels={l: labels[k] for k, l in enumerate(LABELS)},
        predicted_label_distribution={l: labels[k] / n for k, l in enumerate(LABELS)},
        accuracy_by_correct_label={l: rate(sum(by_label[k]), len(by_label[k])) for k, l in enumerate(LABELS)},
        presence=present / n,
        binding=rate(correct, present),
        other_present_rate=sum(v[3] for v in values) / n,
        donor_follow_rate=sum(v[4] for v in values) / n if donors else None,
        delta_accuracy_vs_no_message=sum(table[i][0] - base[i][0] for i in items) / n,
        delta_logp_vs_no_message=math.fsum(table[i][5] - base[i][5] for i in items) / n,
    )
    if swapped:
        out["swapped_follow_rate"] = out["donor_follow_rate"]
    if modal:
        counts = out["predicted_labels"]
        top = max(LABELS, key=lambda l: counts[l])
        out.update(
            label_A_share_at_least_0_75=counts["A"] / n >= 0.75,
            modal_label=top,
            modal_label_tied=sum(counts[l] == counts[top] for l in LABELS) > 1,
            modal_label_share=counts[top] / n,
        )
    return out


def with_queries(items, *args, **kwargs):
    out = stats(items, *args, **kwargs)
    out["per_query"] = [
        dict(stats([i for i in items if i % 2 == obj], *args, **kwargs), object_index=obj)
        for obj in (0, 1)
    ]
    return out


def report(items, *args, **kwargs):
    out = with_queries(items, *args, **kwargs)
    out["by_sender_order"] = {
        o: with_queries([i for i in items if PROFILES[i // 2]["order"] == o], *args, **kwargs)
        for o in ORDERS
    }
    return out


def condition_report(regime, condition, items, table, base):
    """Expected summary of one condition of one cell and regime."""
    donors = condition in DONOR_CONDITIONS
    swapped = condition == "swapped"
    out = report(items, table, base, donors, swapped=swapped)
    holdout = regime in HOLDOUTS
    if condition.startswith("single_change") or (holdout and swapped):
        out["donor_fit_status"] = "out_of_sample"
    if swapped and not holdout:
        inner = report(items, table, base, True, swapped=True)
        inner["n_pairs"] = len({i // 2 // CONTEXTS for i in items})
        out["by_donor_fit_status"] = dict(out_of_sample=inner)
    return out


def paired(items, left, right, rates):
    clusters = {}
    for i in items:
        clusters.setdefault(i // 2 // CONTEXTS, []).append(i)
    means = {
        pair: (sum(left[i][0] - right[i][0] for i in v) / len(v),
               math.fsum(left[i][5] - right[i][5] for i in v) / len(v))
        for pair, v in clusters.items()
    }
    out = dict(
        unit="ordered_colour_pair",
        n_clusters=len(means),
        per_pair={
            tuple(COLOURS[c] for c in PAIRS[pair]): dict(accuracy=a, mean_logp_correct=l)
            for pair, (a, l) in means.items()
        },
    )
    for j, name in enumerate(("accuracy", "mean_logp_correct")):
        out[name] = dict(mean=math.fsum(m[j] for m in means.values()) / len(means),
                         bootstrap_ci95=Copied(rate_interval if name == "accuracy" else interval))
    if rates:
        totals = [(sum(t[i][0] for i in items), sum(t[i][2] for i in items)) for t in (left, right)]
        present = all(t[1] for t in totals)
        out["binding"] = dict(
            mean=totals[0][0] / totals[0][1] - totals[1][0] / totals[1][1] if present else None,
            bootstrap_ci95=Copied(lambda v: v is None or rate_interval(v)),
            defined_bootstrap_draws=Copied(lambda v: integer(v, 0, 2001)),
        )
        out["presence"] = dict(
            mean=totals[0][1] / len(items) - totals[1][1] / len(items),
            bootstrap_ci95=Copied(rate_interval),
            defined_bootstrap_draws=Copied(lambda v: type(v) is int and v == 2000),
        )
    return out


def check_paired(audit, where, got, items, left, right):
    """One contrast: all queries, then each query (with binding and presence)."""

    def one(where, got, items, rates, extra):
        want = paired(items, left, right, rates)
        want.update(extra)
        entries = got.get("per_pair") if type(got) is dict else None
        if type(entries) is not list or not all(type(e) is dict and "pair" in e for e in entries):
            audit.fail("paired", where, "per_pair absent")
            return
        keyed = {tuple(e["pair"]): {k: v for k, v in e.items() if k != "pair"} for e in entries}
        if len(keyed) != len(entries) or set(keyed) != set(want["per_pair"]):
            audit.fail("paired", where, "colour pairs differ or repeat")
            return
        for pair, value in want.pop("per_pair").items():
            audit.match("paired", where + (pair,), keyed[pair], value)
        audit.match("paired", where, {k: v for k, v in got.items() if k not in ("per_pair", "per_query")},
                    want)

    queries = got.get("per_query") if type(got) is dict else None
    if type(queries) is not list or len(queries) != 2:
        audit.fail("paired", where, "per_query absent")
        return
    one(where, got, items, False, {})
    for obj in (0, 1):
        one(where + (obj,), queries[obj], [i for i in items if i % 2 == obj], True,
            dict(object_index=obj))


# ---- selections
def check_selection(audit, where, entry, fold, regime, parts):
    """One outer fold: required fields and consistency of the recorded choice."""
    keys = [str(a) for a in GRID]

    def bad(*what):
        audit.fail("selection", where + (fold,), *what)

    def curve(value):
        return (type(value) is dict and set(value) == set(keys)
                and all(type(v) is float and math.isfinite(v) for v in value.values()))

    def flag(value, want):
        return type(value) is bool and value is want

    if type(entry) is not dict or set(entry) != {"fold", "penalties", "game", "reconstruction"}:
        return bad("fields")
    if type(entry["fold"]) is not int or entry["fold"] != fold:
        bad("fold", repr(entry["fold"]))
    penalties = entry["penalties"]
    if (type(penalties) is not list or len(penalties) != parts
            or not all(type(v) is float and math.isfinite(v) and v > 0 for v in penalties)):
        bad("penalties")
    by_order = inner_has_both_orders(regime)
    common = {"alpha", "grid_edge", "edge_saturated", "inner_criterion_by_alpha", "inner_best_second_gap"}
    fields = dict(
        game=common | {"selection_criterion", "inner_accuracy_by_alpha", "n_tied_at_max_accuracy"},
        reconstruction=set(common),
    )
    if by_order:
        fields["game"] |= {"inner_criterion_by_alpha_by_sender_order",
                           "inner_accuracy_by_alpha_by_sender_order"}
        fields["reconstruction"] |= {"inner_criterion_by_alpha_by_sender_order"}
    for name, expected in fields.items():
        block = entry[name]
        if type(block) is not dict or set(block) != expected:
            return bad(name, "fields")
        if not curve(block["inner_criterion_by_alpha"]):
            return bad(name, "criterion curve")
        for k, v in block.items():
            if k.endswith("_by_sender_order") and not (
                type(v) is dict and set(v) == set(ORDERS) and all(curve(c) for c in v.values())
            ):
                return bad(name, k)
    game, reconstruction = entry["game"], entry["reconstruction"]
    if not curve(game["inner_accuracy_by_alpha"]):
        return bad("accuracy curve")
    if by_order:
        for name in ("inner_accuracy_by_alpha", "inner_criterion_by_alpha"):
            split = game[name + "_by_sender_order"]
            if not all(close((split["forward"][k] + split["reversed"][k]) / 2, game[name][k])
                       for k in keys):
                bad(name, "orders do not average to the pooled curve")
    rows = inner_rows(regime)
    accuracy = [game["inner_accuracy_by_alpha"][k] for k in keys]
    correct = [round(a * rows) for a in accuracy]
    if any(not 0 <= a <= 1 or abs(a * rows - c) > 1e-6 for a, c in zip(accuracy, correct)):
        bad("inner accuracy is not a count over", rows)
    logp = [game["inner_criterion_by_alpha"][k] for k in keys]
    tied = [i for i, c in enumerate(correct) if c == max(correct)]
    chosen = max(tied, key=lambda i: logp[i])  # first of equal values, as argmax
    error = [reconstruction["inner_criterion_by_alpha"][k] for k in keys]
    for name, block, i, values, saturated in (
        ("game", game, chosen, logp,
         lambda i, j: 100 * abs(correct[i] - correct[j]) < rows),
        ("reconstruction", reconstruction, error.index(min(error)), error,
         lambda i, j: abs(error[i] - error[j]) < 0.01),
    ):
        edge = i in (0, len(GRID) - 1)
        if type(block["alpha"]) is not float or block["alpha"] != GRID[i]:
            bad(name, "alpha", repr(block["alpha"]), "expected", GRID[i])
        if not flag(block["grid_edge"], edge):
            bad(name, "grid_edge")
        if not flag(block["edge_saturated"], edge and saturated(i, 1 if i == 0 else i - 1)):
            bad(name, "edge_saturated")
        best = sorted(values, reverse=name == "game")
        gap = block["inner_best_second_gap"]
        if type(gap) is not float or not math.isclose(gap, abs(best[0] - best[1]), rel_tol=TOL,
                                                      abs_tol=1e-15):
            bad(name, "best-second gap")
    if game["selection_criterion"] != "accuracy":
        bad("selection criterion")
    if type(game["n_tied_at_max_accuracy"]) is not int or game["n_tied_at_max_accuracy"] != len(tied):
        bad("tie count")


# ---- intact_by_alpha
def close(got, want):
    return type(got) is float and math.isclose(got, want, rel_tol=TOL, abs_tol=TOL)


def check_curve_entry(audit, where, got, want):
    """Entry without rows: same shape as the recounted intact summary, coherent values."""

    def bad(where, *what):
        audit.fail("intact_by_alpha", where, *what)

    def block(where, got, want):
        """Return the additive counts of one coherent block, else None."""
        if type(got) is not dict or set(got) != set(want):
            return bad(where, "keys differ")
        total, correct = got["total"], got["correct"]
        if not (type(total) is int and total == want["total"] and integer(correct, 0, total + 1)
                and close(got["accuracy"], correct / total)):
            return bad(where, "counts")
        labels = got["predicted_labels"]
        if not (type(labels) is dict and set(labels) == set(LABELS)
                and all(integer(v, 0, total + 1) for v in labels.values())
                and sum(labels.values()) == total):
            return bad(where, "predicted_labels")
        presence = got["presence"]
        if not (type(presence) is float and 0 <= presence <= 1):
            return bad(where, "presence")
        present = round(presence * total)
        if not (close(presence, present / total) and correct <= present):
            return bad(where, "presence")
        if not (close(got["binding"], correct / present) if present else got["binding"] is None):
            bad(where, "binding")
        if not close(got["other_present_rate"], (present - correct) / total):
            bad(where, "other_present_rate")
        if not close(got["donor_follow_rate"], got["accuracy"]):
            bad(where, "donor_follow_rate")
        for delta, value in (("delta_accuracy_vs_no_message", "accuracy"),
                             ("delta_logp_vs_no_message", "mean_logp_correct")):
            carrier = want[value] - want[delta]  # recounted no_message of the same items
            if not (type(got[value]) is float and close(got[delta], got[value] - carrier)):
                bad(where, delta)
        if not (type(got["mean_logp_correct"]) is float and got["mean_logp_correct"] <= 0):
            bad(where, "mean_logp_correct")
        return (total, correct, present, *(labels[l] for l in LABELS))

    def added(a, b):
        return tuple(x + y for x, y in zip(a, b))

    def queries(where, got, want):
        """Return the counts of [all queries, query 0, query 1], else None."""
        whole = block(where, got, want)
        if whole is None:
            return None
        q = got["per_query"]
        if type(q) is not list or len(q) != 2:
            return bad(where, "per_query")
        parts = [block(where + (i,), q[i], want["per_query"][i]) for i in (0, 1)]
        if None in parts:
            return None
        if [p["object_index"] for p in q] != [0, 1] or added(*parts) != whole:
            bad(where, "queries do not add up")
        return [whole, *parts]

    pooled = queries(where, got, want)
    if pooled is None:
        return
    orders = got["by_sender_order"]
    if type(orders) is not dict or set(orders) != set(ORDERS):
        return bad(where, "by_sender_order")
    split = [queries(where + (o,), orders[o], want["by_sender_order"][o]) for o in ORDERS]
    if None in split:
        return
    if [added(a, b) for a, b in zip(*split)] != pooled:
        bad(where, "orders do not add up")


# ---- summary
def cell_ids(design):
    return sorted((s, b, RECEIVER) for s in design.sources for b in design.sender_blocks)


def check_run(d, design):
    """Options, shape and completeness of the summary; raises at the first fault."""

    def strict(got, want):
        return json.dumps(got, sort_keys=True) == json.dumps(want, sort_keys=True)

    require(d["complete"] is True, "run not complete")
    options = dict(
        seeds=list(design.seeds), batch_size=88, smoke=False, game_alphas=list(GRID), noun_orders="both",
        receiver_blocks=[RECEIVER], sender_blocks=list(design.sender_blocks), fit_orders=list(ORDERS),
        context_holdout=["template", "noun_pair"], mean_only_control=True, test_alpha_curve=True,
        selection_criterion="accuracy", matched_fit_size=True,
    )
    for name, value in options.items():
        require(strict(d["config"][name], value), "config", name, d["config"][name])
    require(sorted(d["config"]["regimes"]) == sorted(design.regimes), "config regimes")
    require(strict(d["measured_regimes"], list(design.regimes)), "measured_regimes")
    require(d["noun_orders"] == "both" and strict(d["game_alpha_grid"], list(GRID)), "orders or grid")
    require(strict(d["sender_blocks"], list(design.sender_blocks)), "sender_blocks")
    require(strict(d["receiver_blocks"], [RECEIVER]), "receiver_blocks")
    require(strict(d["seen_pairs_two_slot_sender_block"], design.sender_blocks[0]), "seen sender block")
    require(strict(d["colours"], list(COLOURS)), "colours")
    require(strict(d["control_thresholds"], CONTROL_THRESHOLDS), "control_thresholds")
    require(d["seed_dependence"] == SEED_DEPENDENCE, "seed_dependence")
    plan = d["planned_forwards"]
    require(strict(plan["total"], design.forwards) and strict(d["batched_forwards"], design.forwards), "forwards")
    require("per_seed_by_seed" not in plan and plan["cells"] == len(cell_ids(design))
            and plan["per_seed"] * len(design.seeds) == design.forwards, "forward plan")
    require(strict(d["matched_fit_assignment"], {
        tag: [
            dict(base_context=b, nouns=PROFILES[b]["nouns"], template=PROFILES[b]["template"],
                 order=PROFILES[c]["order"], context=c)
            for b, c in enumerate(matched_contexts(tag))
        ]
        for tag in "ab"
    }), "matched_fit_assignment")
    require(strict([s["seed"] for s in d["per_seed"]], list(design.seeds)), "seeds of per_seed")
    for s in d["per_seed"]:
        at = ("seed", s["seed"])
        require(s["complete"] is True and "abort_reason" not in s, *at, "not complete")
        require(strict(s["batched_forwards"], plan["per_seed"])
                and strict(s["planned_forwards"], plan["per_seed"])
                and sum(s["batched_forwards_by_phase"].values()) == plan["per_seed"], *at, "forwards")
        require(set(s["controls"]) == set(CONTROLS) | {"receiver_to_receiver"}, *at, "controls")
        require(sorted((c["source"], c["sender_block"], c["receiver_block"]) for c in s["cells"])
                == cell_ids(design), *at, "cells")
        require(all(type(c["sender_block"]) is int and type(c["receiver_block"]) is int
                    for c in s["cells"]), *at, "cell block types")
        splits = {(x["regime"], x["fold"]): x for x in s["splits"] if x.get("measured") is True}
        want = {(reg, f): contexts for reg in design.regimes for f, contexts in test_folds(reg).items()}
        require(set(splits) == set(want), *at, "measured splits")
        for key, contexts in want.items():
            require(strict(splits[key]["test_templates"], list(contexts))
                    and strict(splits[key]["test_names"], list(range(len(PAIRS))))
                    and type(splits[key]["fold"]) is int, *at, "test side of split", key)
        for c in s["cells"]:
            where = at + (c["source"], c["sender_block"])
            require(set(c["regimes"]) == set(design.regimes), *where, "regimes")
            for reg, x in c["regimes"].items():
                curve = c["source"] == "delimiter_token"
                fields = {"fit_order", "conditions", "selections", "paired"}
                if curve:
                    fields |= {"intact_by_alpha", "intact_by_alpha_note"}
                require(set(x) == fields, *where, reg, "fields")
                require(not curve or x["intact_by_alpha_note"] == ALPHA_CURVE_NOTE, *where, reg,
                        "intact_by_alpha_note")
                require(set(x["conditions"]) == set(CONDITIONS), *where, reg, "conditions")


def check_shared(audit, design, d):
    """no_message and mean_only do not depend on the source or the sender block."""
    for s in d["per_seed"]:
        for reg in design.regimes:
            for name in ("no_message", "mean_only"):
                texts = {
                    json.dumps(c["regimes"][reg]["conditions"][name], sort_keys=True) for c in s["cells"]
                }
                audit.compared += len(s["cells"]) - 1
                audit.by_kind["shared_control"] += len(s["cells"]) - 1
                if len(texts) != 1:
                    audit.fail("shared_control", s["seed"], reg, name, "differs between cells")


def recount(audit, design, d, rows):
    """Compare every summary block with the rows. Returns the intact_by_alpha tally."""
    curve_done = Counter()
    g = rows.groups
    for s in d["per_seed"]:
        seed = s["seed"]
        base = g[seed, None, None, None, None, "no_message"]
        everything = sorted(base)
        for name in CONTROLS:
            want = report(everything, g[seed, None, None, None, None, name], base, False,
                          modal=name == "no_message")
            audit.match("control", (seed, name), s["controls"][name], want)
        table = g[seed, None, None, RECEIVER, "seen_pairs", "receiver_to_receiver"]
        want = report(sorted(table), table, base, False)
        want["alpha"] = RECEIVER_CONTROL_ALPHA
        audit.match("control", (seed, "receiver_to_receiver"), s["controls"]["receiver_to_receiver"], want)

        shared = {}  # (regime, condition) -> expected summary of a shared control
        for c in s["cells"]:
            source, block = c["source"], c["sender_block"]
            for reg, x in c["regimes"].items():
                where = (seed, source, block, reg)
                if x["fit_order"] != fit_order(reg):
                    audit.fail("fit_order", where, x["fit_order"])
                tables = {k: g[seed, source, block, RECEIVER, reg, k] for k in DONOR_CONDITIONS}
                tables["mean_only"] = g[seed, None, None, RECEIVER, reg, "mean_only"]
                tables["no_message"] = base
                items = sorted(tables["intact"])
                wants = {}
                for cond in CONDITIONS:
                    if cond in DONOR_CONDITIONS:
                        wants[cond] = condition_report(reg, cond, items, tables[cond], base)
                    else:
                        if (reg, cond) not in shared:
                            shared[reg, cond] = report(items, tables[cond], base, False)
                        wants[cond] = shared[reg, cond]
                    audit.match("condition", where + (cond,), x["conditions"][cond], wants[cond])

                got = x["paired"]
                names = ["intact_minus_" + k for k in CONTRASTS]
                if (type(got) is not dict or set(got) != set(names) | {"by_sender_order"}
                        or set(got["by_sender_order"]) != set(ORDERS)
                        or any(set(got["by_sender_order"][o]) != set(names) for o in ORDERS)):
                    audit.fail("paired", where, "blocks absent")
                else:
                    for control, name in zip(CONTRASTS, names):
                        check_paired(audit, where + (name,), got[name], items, tables["intact"],
                                     tables[control])
                        for o in ORDERS:
                            check_paired(audit, where + (o, name), got["by_sender_order"][o][name],
                                         [i for i in items if PROFILES[i // 2]["order"] == o],
                                         tables["intact"], tables[control])

                folds = sorted(test_folds(reg))
                selections = x["selections"]
                before = len(audit.mismatches)
                if type(selections) is not list or len(selections) != len(folds):
                    audit.fail("selection", where, "one entry per fold required")
                else:
                    for fold, entry in zip(folds, selections):
                        audit.copied["selection of one fit"] += 1
                        check_selection(audit, where, entry, fold, reg,
                                        2 if source.startswith("two_slot") else 1)
                if "intact_by_alpha" not in x:
                    continue
                entries = x["intact_by_alpha"]
                if type(entries) is not dict or set(entries) != {str(a) for a in GRID}:
                    audit.fail("intact_by_alpha", where, "alpha keys differ from the grid")
                    continue
                if len(audit.mismatches) != before:
                    continue
                alphas = {f["game"]["alpha"] for f in selections}
                selected = str(alphas.pop()) if len(alphas) == 1 else None
                intact = report(items, tables["intact"], base, True)
                for alpha, entry in entries.items():
                    if alpha == selected:
                        start = audit.compared
                        audit.match("intact_by_alpha", where + (alpha,), entry, intact)
                        curve_done.update(entries=1, comparisons=audit.compared - start)
                    else:
                        check_curve_entry(audit, where + (alpha,), entry, intact)
                        curve_done.update(not_recounted_entries=1)
                        # 2 sender orders x 2 queries, the unit of make_cells15.py
                        audit.copied["intact_by_alpha query block"] += 4

        flags = s["seen_pairs_two_slot_at_least_0_80"]
        table = g[seed, "two_slot", design.sender_blocks[0], RECEIVER, "seen_pairs", "intact"]
        got = []
        for obj in (0, 1):
            hits = [v[0] for i, v in table.items() if i % 2 == obj]
            got.append(sum(hits) / len(hits) >= SEEN_MIN)
        audit.match("seen_pairs_threshold", (seed,), flags, got)
    return dict(curve_done)


# ---- cells
R = lambda x: None if x is None else round(x, 4)
RL = lambda x: None if x is None else [R(v) for v in x]


def counts(p):
    e = {"correct": [p["correct"], p["total"]], "presence": R(p["presence"]), "binding": R(p["binding"]),
         "other_present": R(p["other_present_rate"]), "predicted_labels": p["predicted_labels"]}
    if p.get("donor_follow_rate") is not None:
        e["donor_follow"] = [round(p["donor_follow_rate"] * p["total"]), p["total"]]
    return e


def per_query(v):
    return {o: [counts(p) for p in v["by_sender_order"][o]["per_query"]] for o in ORDERS}


def shown_interval(e):
    r = {"mean": R(e["mean"]), "bootstrap_ci95": RL(e["bootstrap_ci95"])}
    if "defined_bootstrap_draws" in e:
        r["defined_bootstrap_draws"] = e["defined_bootstrap_draws"]
    return r


def paired_cells(x):
    pooled, by_query = {}, {}
    for o in ORDERS:
        pooled[o], by_query[o] = {}, {}
        for name, v in x["by_sender_order"][o].items():
            a = [p["accuracy"] for p in v["per_pair"]]
            pooled[o][name] = {"n_clusters": v["n_clusters"], "mean": R(statistics.mean(a)),
                               "se": R(statistics.stdev(a) / len(a) ** 0.5), "min_pair": R(min(a)),
                               "accuracy_bootstrap_ci95": RL(v["accuracy"]["bootstrap_ci95"]),
                               "mean_logp_correct": shown_interval(v["mean_logp_correct"])}
            by_query[o][name] = [
                {k: shown_interval(w[k]) for k in ("accuracy", "mean_logp_correct", "binding", "presence")}
                for w in v["per_query"]]
    return pooled, by_query


def crit(g):
    return {k: R(v) for k, v in g.items()}


def selection_cell(f):
    g = f["game"]
    e = {"fold": f["fold"], "penalties": f["penalties"], "game": {
        "alpha": g["alpha"], "grid_edge": g["grid_edge"], "edge_saturated": g["edge_saturated"],
        "selection_criterion": g["selection_criterion"],
        "inner_accuracy_by_alpha": crit(g["inner_accuracy_by_alpha"]),
        "n_tied_at_max_accuracy": g["n_tied_at_max_accuracy"],
        "inner_best_second_gap": R(g["inner_best_second_gap"]),
        "inner_criterion_by_alpha": crit(g["inner_criterion_by_alpha"])},
        "reconstruction_alpha": f["reconstruction"]["alpha"]}
    for k in ("inner_criterion_by_alpha_by_sender_order", "inner_accuracy_by_alpha_by_sender_order"):
        if k in g:
            e["game"][k] = {o: crit(v) for o, v in g[k].items()}
    return e


def by_alpha(x):
    return {alpha: {o: [{"correct": [p["correct"], p["total"]], "mean_logp_correct": R(p["mean_logp_correct"]),
                         "presence": R(p["presence"]), "binding": R(p["binding"])}
                        for p in v["by_sender_order"][o]["per_query"]] for o in ORDERS}
            for alpha, v in x.items()}


def build_cells(d):
    """Same layout as make_cells15.py, from a summary that passed every check."""
    controls, cells = {}, {}
    for s in d["per_seed"]:
        sd = str(s["seed"])
        controls[sd] = {k: per_query(v) for k, v in s["controls"].items()}
        nm = s["controls"]["no_message"]
        controls[sd]["no_message_predicted_labels"] = nm["predicted_labels"]
        controls[sd]["no_message_modal"] = [nm["modal_label"], R(nm["modal_label_share"]),
                                            nm["modal_label_tied"]]
        controls[sd]["seen_pairs_two_slot_at_least_0_80"] = s["seen_pairs_two_slot_at_least_0_80"]
        for c in s["cells"]:
            k = "%s|S%s|R%s" % (c["source"], c["sender_block"], c["receiver_block"])
            for reg, x in c["regimes"].items():
                e = cells.setdefault(k + "|" + reg, {
                    "fit_order": x["fit_order"], "per_seed": {}, "per_seed_sender_order": {},
                    "delta_logp_vs_no_message": {}, "intact_predicted_labels": {}, "predicted_labels": {},
                    "paired": {}, "paired_per_query": {}, "selections": {},
                    "game_alpha_counts": Counter(), "game_alpha_at_grid_edge": 0, "fits": 0})
                v = x["conditions"]
                by_o = lambda f: {cond: {o: f(v[cond]["by_sender_order"][o]) for o in ORDERS} for cond in v}
                e["per_seed"][sd] = {cond: per_query(v[cond]) for cond in v}
                e["per_seed_sender_order"][sd] = by_o(counts)
                e["delta_logp_vs_no_message"][sd] = by_o(lambda w: R(w["delta_logp_vs_no_message"]))
                e["intact_predicted_labels"][sd] = {
                    o: v["intact"]["by_sender_order"][o]["predicted_labels"] for o in ORDERS}
                e["predicted_labels"][sd] = by_o(lambda w: w["predicted_labels"])
                e["paired"][sd], e["paired_per_query"][sd] = paired_cells(x["paired"])
                e["selections"][sd] = [selection_cell(f) for f in x["selections"]]
                for f in x["selections"]:
                    e["game_alpha_counts"][str(f["game"]["alpha"])] += 1
                    e["game_alpha_at_grid_edge"] += bool(f["game"]["grid_edge"])
                    e["fits"] += 1
                if "intact_by_alpha" in x:
                    e.setdefault("intact_by_alpha", {})[sd] = by_alpha(x["intact_by_alpha"])
                    e["intact_by_alpha_note"] = x["intact_by_alpha_note"]
    for e in cells.values():
        e["game_alpha_counts"] = dict(e["game_alpha_counts"])
    return controls, cells


NOTE = (
    "Cell key = source|S<sender block>|R<receiver block>|<regime>. Query lists are indexed by "
    "object_index (0 = first object of the receiver's canonical order, 1 = second). correct = "
    "[count, total]. fit_order = sender orders used to fit the bridge; scoring covers both. "
    "Both queries pooled: per_seed_sender_order, delta_logp_vs_no_message, predicted_labels, "
    "intact_predicted_labels and paired; per query: per_seed, paired_per_query, intact_by_alpha. "
    "game_alpha_counts, game_alpha_at_grid_edge and fits pool all seeds and folds. paired = "
    "intact minus the named control over ordered colour pairs. mean_only is computed once per "
    "receiver block and regime, so it is identical across sources and sender blocks. Bootstrap "
    "intervals, selections and intact_by_alpha are copied from the summary, not recounted, "
    "except the intact_by_alpha entry of a cell and seed whose folds all select the same alpha. "
    "intact_by_alpha (delimiter_token only) is an outer-set diagnostic, not used for "
    "selection. Seeds share source states and are not replications."
)


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_run(d, lines, design):
    """All checks of one parsed summary against its row lines."""
    check_run(d, design)
    rows = Rows(design)
    for line in lines:
        rows.add(json.loads(line))
    rows.finish()
    audit = Audit()
    check_shared(audit, design, d)
    curve = recount(audit, design, d, rows)
    return audit, rows.count, curve


def derive(summary_path, rows_path, out_path, summary_sha=SUMMARY_SHA, rows_sha=ROWS_SHA,
           design=Design()):
    require(not os.path.exists(out_path), "output exists")
    with open(summary_path, "rb") as f:
        raw = f.read()
    require(hashlib.sha256(raw).hexdigest() == summary_sha, "unexpected summary digest")
    d = json.loads(raw)
    del raw
    with checks.row_stream(rows_path) as (stream, digest):
        audit, read, curve = audit_run(d, stream, design)
    require(digest.hexdigest() == rows_sha, "unexpected compressed rows digest")
    require(read == design.rows, read, "rows read,", design.rows, "expected")

    print("rows", read, "comparisons", audit.compared, "mismatches", len(audit.mismatches))
    print("comparisons by kind", dict(sorted(audit.by_kind.items())))
    for message in audit.mismatches[:10]:
        print("MISMATCH", message)
    require(not audit.mismatches and audit.compared, len(audit.mismatches), "mismatches")

    controls, cells = build_cells(d)
    result = {
        "source": {
            "file": os.path.basename(summary_path), "sha256": summary_sha,
            "rows_file": os.path.basename(rows_path), "rows_sha256": rows_sha, "rows": read,
            "script": {"file": os.path.basename(__file__), "sha256": file_sha(__file__)},
            "validator": {"file": "granite_checks.py", "sha256": file_sha(checks.__file__)},
            "recount_comparisons": audit.compared, "recount_mismatch": 0,
            "comparisons_by_kind": dict(audit.by_kind), "not_recounted": dict(audit.copied),
            "intact_by_alpha": curve,
            "batched_forwards": d["batched_forwards"], "planned_forwards": d["planned_forwards"]["total"],
            "code_sha256": d["code_sha256"],
            "model_revisions": {role: d["config"][role + "_rev"] for role in ("sender", "receiver")},
        },
        "measured_regimes": d["measured_regimes"], "matched_fit_assignment": d["matched_fit_assignment"],
        "seed_dependence": d["seed_dependence"], "note": NOTE,
        "game_alpha_grid": d["game_alpha_grid"], "control_thresholds": d["control_thresholds"],
        "controls": controls, "cells": cells,
    }
    text = json.dumps(result, indent=1, sort_keys=True, allow_nan=False) + "\n"
    with open(out_path, "x") as f:
        f.write(text)
    print("intact_by_alpha", curve)
    print("cells", len(cells), "summary sha256", summary_sha, "rows sha256", rows_sha)


def main(argv):
    if len(argv) != 3:
        sys.exit("STOP: expected <summary json> <rows jsonl.gz> <out json>")
    try:
        derive(*argv)
    except (Stop, ValueError, KeyError, TypeError, EOFError, gzip.BadGzipFile) as error:
        sys.exit(f"STOP: {type(error).__name__}: {error}")


if __name__ == "__main__":
    main(sys.argv[1:])
