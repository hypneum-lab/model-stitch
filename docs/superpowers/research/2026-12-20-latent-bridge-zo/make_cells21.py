# ruff: noqa  (standalone derivation script)
"""Derive cells from the full ridge_bridge run of the Granite pair.

Usage: make_cells21.py <summary json> <rows jsonl.gz> <out json>
The output file must not exist. Standard library only.

Counterpart of make_cells8.py (run ridge_full3). make_cells8.py takes the
output of ridge_rows.py; this script reads the raw rows itself, and has no
previous run of the same pair to compare with.

Recounted from the rows and compared with the summary, for every seed, regime,
cell, selection mode, rank and condition, and for every shared control: correct,
total, accuracy, predicted_labels, logp_correct, delta_logp_vs_no_message,
delta_accuracy_vs_no_message, the donor fields, and
paired_intact_minus_deranged (per-name means included). Also recounted: the
native and text accuracies of each seed and regime, and the sender positive
control of each block and seed. A summary condition without rows, or rows
without a summary condition, is a mismatch. Any mismatch, or an input other
than the recorded run, stops the script with a non-zero exit and no output.

Validate the exact ordered label design by name and test template, fold and
candidate bounds, marker shapes, draw IDs, count types and fitted grid edges.
The compressed bytes are hashed as they are read through a single handle.
Checked on every row: correctness flag, label is the argument of the
target among the candidates, no duplicate, the same item as the no_message row
of its seed and regime and both deltas against that row (tolerance 1e-6; text
rows, written first, are checked when their seed ends, and must cover the same
items). On donor rows: the donor is not the target and is a test name of the
same fold. Under held_out_names, neither the target nor the donor is a training
name of the fold (splits of the summary).

Checked against constants, each stopping the script: sha256 of both inputs,
2602600 rows, 143 names, 5 seeds, and 572 rows per seed, regime, cell and
condition (2288 for deranged).

Summary fields NOT recomputed from scores: norm_diagnostics; the contents of fit
records (held_out_name_folds, seen_names_fit): reconstruction errors, scale
diagnostics, inner criteria and the selected penalties, the last copied into
the output with their grid-edge flags verified against the grid; inner splits;
checks other than native_accuracy and
text_accuracy (solver, graft suite, identity and shift errors, invariance);
game_templates, tokenization_audit, tokenizer and name token tables, model
metadata, map sizes, wall times, forwards by seed (only the run total is checked
against its plan), config and descriptive constants. Forward counts,
code_sha256 and revisions are copied.

The contrast intact_above_controls re-implements the reading aid printed by the
queue of this run: held-out names, rows whose correct label is not the modal
no-message label, difference intact minus reference of the accuracy of each
name (all seeds pooled, deranged pooling its draws), standard error
stdev / sqrt(names); a cell is above when the three mean differences exceed
max(2 SE, 0.02). The same rule over all rows is given beside it.
"""
import hashlib, json, math, os, statistics, sys
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

# Load the exact sibling even in isolated Python, independent of the working directory.
_check_spec = spec_from_file_location("granite_checks", Path(__file__).with_name("granite_checks.py"))
if _check_spec is None or _check_spec.loader is None:
    raise ImportError("Cannot load the sibling granite_checks.py")
checks = module_from_spec(_check_spec)
_check_spec.loader.exec_module(checks)

SUMMARY_SHA = "f1baad06f21a7766466ad96e29fa3b7d3d778a7303e9845136217f7bd7b3d45e"
SEEDS = [0, 1, 2, 3, 4]
FORWARDS = 131059
ROWS_SHA = "eabf8e4c4724c9c9caa6f66dd762c059704c5760fb46e375bcc6d9bc839ce80b"
ROWS = 2602600
NAMES = 143
PER_SEED = 572
DERANGED_PER_SEED = 2288
BLOCKS = [11, 17, 21, 23]
REGIMES = ("held_out_names", "seen_names")
SITES = ("name_last_token", "final_token")
TARGETS = (0, "embed")
MODES = ("reconstruction", "game")
RANKS = ("8", "full")
SHARED = ("text", "no_message", "literal", "native", "mean_only")
LAYER_SHARED = ("native", "mean_only")
FITTED = ("intact", "deranged", "deranged_in_candidates", "shuffled_fit")
CELL_CONTROLS = ("no_message", "text", "native", "literal", "mean_only")
REFERENCES = ("no_message", "deranged", "shuffled_fit")
MARGIN = 0.02
TOL = 1e-6
R = lambda x: round(x, 4)


def require(ok, message):
    if not ok:
        sys.exit("STOP: " + message)


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Tally:
    def __init__(self):
        self.correct = self.total = 0
        self.predicted = [0, 0, 0, 0]
        self.logp = self.dlogp = self.dacc = 0.0
        self.present = self.chosen = self.chosen_base = 0
        self.draws = set()
        # (name, correct label) -> [hits, rows]
        self.names = {}

    def counts(self):
        return [self.correct, self.total]


require(len(sys.argv) == 4, "expected <summary json> <rows jsonl.gz> <out json>")
summary_path, rows_path, out_path = sys.argv[1:4]
require(not os.path.exists(out_path), "output exists")
with open(summary_path, "rb") as f:
    raw = f.read()
summary_sha = hashlib.sha256(raw).hexdigest()
require(summary_sha == SUMMARY_SHA, "unexpected summary digest")
d = json.loads(raw)
expected_rows = checks.design(d["names"], d["per_seed"])
require(checks.same_value(d["completed_seeds"], SEEDS, TOL)
        and checks.same_value(d["config"]["seeds"], SEEDS, TOL), "seed types")
require(checks.same_value(d["derangements"], 4, TOL)
        and checks.same_value(d["game_templates_per_name"], 4, TOL)
        and checks.same_value(d["deranged_in_candidates_k"], 1, TOL), "design counts")
for value in (d["batched_forwards"], d["planned_batched_forwards"]["total"]):
    require(checks.same_value(value, FORWARDS, TOL), "forward count")
del raw

# --- rows ---
tally = {}  # (seed, regime, cell, condition); cell = None fields for shared
base = {}  # (seed, regime, episode) -> (predicted, hit, logp) of no_message
pairs = {}  # (seed, regime, cell) -> episode -> [intact hit, logp, donor hits, donor logp, draws]
seen = set()
finished = []
read = bad_rows = 0
paired_done = {}  # (seed, regime, cell) -> recounted paired_intact_minus_deranged
texts = {}  # (seed, regime, episode) -> (hit, logp, delta accuracy, delta logp) of text
splits = {
    (s["seed"], regime): [(set(f["train_names"]), set(f["test_names"])) for f in x["splits"]]
    for s in d["per_seed"]
    for regime, x in s["regimes"].items()
}


def finish_seed(seed):
    global bad_rows
    require(texts.keys() == base.keys(), f"text and no_message items differ in seed {seed}")
    for key, (hit, logp, da, dl) in texts.items():
        reference = base[key]
        bad_rows += abs(da - (hit - reference[1])) > TOL or abs(dl - (logp - reference[2])) > TOL
    texts.clear()
    for key, episodes in list(pairs.items()):
        require(key[0] == seed, "rows of two seeds interleaved")
        names = {}
        acc = lp = 0.0
        for episode, (hit, logp, donor_hits, donor_logp, draws) in episodes.items():
            require(hit is not None and draws == d["derangements"], f"unpaired rows in {key}")
            da, dl = hit - donor_hits / draws, logp - donor_logp / draws
            acc += da
            lp += dl
            n = names.setdefault(episode[1], [0.0, 0.0, 0])
            n[0] += da
            n[1] += dl
            n[2] += 1
        paired_done[key] = {
            "accuracy": acc / len(episodes),
            "logp_correct": lp / len(episodes),
            "names": {k: (v[0] / v[2], v[1] / v[2]) for k, v in names.items()},
        }
    pairs.clear()
    seen.clear()
    base.clear()


with checks.row_stream(rows_path) as (stream, digest):
    for line in stream:
        row = json.loads(line)
        if checks.marker(row, len(finished)):
            finish_seed(row["seed_complete"])
            finished.append(row["seed_complete"])
            continue
        checks.validate_row(row, expected_rows)
        read += 1
        seed, regime, condition = row["seed"], row["regime"], row["condition"]
        require(seed not in finished, "row after its seed_complete marker")
        if condition in SHARED:
            cell = (None, None, row["target_layer"] if condition in LAYER_SHARED else None, None, None)
        else:
            require(condition in FITTED, "unknown condition " + condition)
            cell = (row["site"], row["sender_layer"], row["target_layer"], row["selection_mode"], row["rank"])
        label, predicted, logp = row["correct_label"], row["predicted_label"], row["logp_correct"]
        hit = int(predicted == label)
        candidates = row["candidates"]
        episode = (row["fold"], row["target"], row["template"], label, tuple(candidates))
        identity = (seed, regime, cell, condition, row.get("derangement"), episode[1], episode[2])
        require(identity not in seen, f"duplicate row {identity}")
        seen.add(identity)
        if condition == "no_message":
            base[seed, regime, episode] = (predicted, hit, logp)
        train_names, test_names = splits[seed, regime][row["fold"]]
        require(row["target"] in test_names, f"target outside the test names of its fold: {identity}")
        if regime == "held_out_names":
            require(row["target"] not in train_names, f"held-out target in training: {identity}")
        if condition in ("deranged", "deranged_in_candidates"):
            require(row["donor"] != row["target"], f"donor is the target: {identity}")
            require(row["donor"] in test_names, f"donor of another fold: {identity}")
            if regime == "held_out_names":
                require(row["donor"] not in train_names, f"held-out donor in training: {identity}")
        # text is written before no_message, literal after
        reference = base.get((seed, regime, episode))
        if reference is None:
            require(condition == "text", f"no no_message row for {identity}")
            texts[seed, regime, episode] = (hit, logp, row["delta_accuracy_vs_no_message"],
                                            row["delta_logp_vs_no_message"])
        else:
            bad_rows += (abs(row["delta_accuracy_vs_no_message"] - (hit - reference[1])) > TOL
                         or abs(row["delta_logp_vs_no_message"] - (logp - reference[2])) > TOL)
        bad_rows += hit != row["correct"] or candidates[label] != row["target"]
        t = tally.get((seed, regime, cell, condition))
        if t is None:
            t = tally[seed, regime, cell, condition] = Tally()
        t.correct += hit
        t.total += 1
        t.predicted[predicted] += 1
        t.logp += logp
        t.dlogp += row["delta_logp_vs_no_message"]
        t.dacc += row["delta_accuracy_vs_no_message"]
        n = t.names.setdefault((row["target"], label), [0, 0])
        n[0] += hit
        n[1] += 1
        if condition in ("deranged", "deranged_in_candidates"):
            t.draws.add(row.get("derangement", 0))
            if row["donor"] in candidates:
                donor = candidates.index(row["donor"])
                t.present += 1
                t.chosen += predicted == donor
                t.chosen_base += reference[0] == donor
        if condition in ("intact", "deranged"):
            p = pairs.setdefault((seed, regime, cell), {}).setdefault(episode, [None, 0.0, 0, 0.0, 0])
            if condition == "intact":
                p[0], p[1] = hit, logp
            else:
                p[2] += hit
                p[3] += logp
                p[4] += 1
# Every row belongs to the design. Distinct (name, template, draw) keys and
# exact cardinalities below imply complete per-condition Cartesian coverage.
rows_sha = digest.hexdigest()
require(rows_sha == ROWS_SHA, "unexpected compressed input digest")
require(not pairs, "rows after the last seed_complete marker")
require(finished == SEEDS, f"seed_complete markers {finished}")
require(not texts, "text rows after the last seed_complete marker")
require(read == ROWS, f"{read} rows read, {ROWS} expected")
require(len(d["names"]) == len(set(d["names"])) == NAMES, "number of names")
require(sorted({key[0] for key in tally}) == SEEDS, "seeds of the rows")
for key, t in tally.items():
    expected_total = DERANGED_PER_SEED if key[3] == "deranged" else PER_SEED
    require(t.total == expected_total, f"{t.total} rows, {expected_total} expected: {key}")

# --- summary against rows ---
mismatches = []
compared = fields = 0
largest = 0.0
used = set()


def same(where, expected, observed):
    global fields, largest
    fields += 1
    if type(observed) is float and checks.finite(expected):
        largest = max(largest, abs(expected - observed))
    ok = checks.same_value(expected, observed, TOL)
    if not ok:
        mismatches.append(f"{where}: summary {expected!r}, rows {observed!r}")


def compare(key, stats):
    global compared
    compared += 1
    used.add(key)
    where = "|".join(map(str, key))
    t = tally.get(key)
    if t is None:
        mismatches.append(where + ": in the summary, no rows")
        return
    n = t.total
    observed = {"total": n, "correct": t.correct, "accuracy": t.correct / n,
                "predicted_labels": t.predicted, "logp_correct": t.logp / n,
                "delta_logp_vs_no_message": t.dlogp / n,
                "delta_accuracy_vs_no_message": t.dacc / n}
    if key[3] in ("deranged", "deranged_in_candidates"):
        observed.update(rows=n // len(t.draws), draws=len(t.draws), donor_present=t.present,
                        donor_chosen=t.chosen, donor_follow_rate=t.chosen / t.present,
                        donor_follow_rate_no_message=t.chosen_base / t.present)
    require(set(stats) == set(observed), f"unexpected fields in {where}: {sorted(stats)}")
    for field, value in stats.items():
        same(where + "." + field, value, observed[field])


require(d["complete"] is True and d["rows_partial"] is False and d["schema_version"] == 4, "run not complete")
require(d["completed_seeds"] == SEEDS == d["config"]["seeds"] == [s["seed"] for s in d["per_seed"]], "seeds")
require(d["batched_forwards"] == d["planned_batched_forwards"]["total"] == FORWARDS, "forwards")
require(d["sender_layers"] == BLOCKS and d["target_layers"] == list(TARGETS), "blocks or targets")
require(sorted(d["sites"]) == sorted(SITES) and d["derangements"] == 4, "sites or derangements")

grid = sorted((site, block, str(target)) for site in SITES for block in BLOCKS for target in TARGETS)
fits = {}  # (regime, cell without rank) -> fits of the summary
native_by_seed = {}
for s in d["per_seed"]:
    seed = s["seed"]
    require(set(s["regimes"]) == set(REGIMES), "regimes")
    for regime, x in s["regimes"].items():
        require(set(x["shared_controls"]) == set(map(str, TARGETS)), "shared control layers")
        for layer in TARGETS:
            conditions = x["shared_controls"][str(layer)]
            require(set(conditions) == set(SHARED), f"shared conditions {sorted(conditions)}")
            for condition, stats in conditions.items():
                target = layer if condition in LAYER_SHARED else None
                compare((seed, regime, (None, None, target, None, None), condition), stats)
        require(sorted((c["site"], c["sender_layer"], str(c["target_layer"])) for c in x["cells"]) == grid, "cell grid")
        for c in x["cells"]:
            require(set(c["selection_modes"]) == set(MODES), "selection modes")
            require(c["shared_controls_ref"] == str(c["target_layer"]), "shared_controls_ref")
            for mode, m in c["selection_modes"].items():
                require(set(m["game"]) == set(RANKS), "ranks")
                stem = (c["site"], c["sender_layer"], c["target_layer"], mode)
                found = m["held_out_name_folds"] if regime == REGIMES[0] else [m["seen_names_fit"]]
                checks.validate_fits(found, regime == REGIMES[0],
                                     d["game_alpha_grid" if mode == "game" else "alpha_grid"])
                fits.setdefault((regime, stem), []).extend(found)
                for rank, g in m["game"].items():
                    cell = stem + (rank,)
                    require(set(g["conditions"]) == set(FITTED), "cell conditions")
                    for condition, stats in g["conditions"].items():
                        compare((seed, regime, cell, condition), stats)
                    where = f"{seed}|{regime}|{cell}|paired_intact_minus_deranged"
                    expected, observed = g["paired_intact_minus_deranged"], paired_done.get((seed, regime, cell))
                    compared += 1
                    if observed is None:
                        mismatches.append(where + ": in the summary, no rows")
                        continue
                    for field in ("accuracy", "logp_correct"):
                        same(where + "." + field, expected[field], observed[field])
                    same(where + ".names", sorted(n["name"] for n in expected["per_name_means"]), sorted(observed["names"]))
                    for n in expected["per_name_means"]:
                        if n["name"] in observed["names"]:
                            same(where + ".name_accuracy", n["accuracy"], observed["names"][n["name"]][0])
                            same(where + ".name_logp", n["logp_correct"], observed["names"][n["name"]][1])
        # native and text accuracy of the seed
        for layer, accuracy in x["checks"]["native_accuracy"].items():
            target = int(layer) if layer.isdecimal() else layer
            t = tally[seed, regime, (None, None, target, None, None), "native"]
            compared += 1
            same(f"{seed}|{regime}|native_accuracy|{layer}", accuracy, t.correct / t.total)
            native_by_seed.setdefault(str(seed), {}).setdefault(regime, {})[layer] = t.counts()
        t = tally[seed, regime, (None, None, None, None, None), "text"]
        compared += 1
        same(f"{seed}|{regime}|text_accuracy", x["checks"]["text_accuracy"], t.correct / t.total)
for key in sorted(set(tally) - used, key=str):
    mismatches.append("|".join(map(str, key)) + ": rows, not in the summary")

require([(x["seed"], x["regime"]) for x in d["native_accuracy_by_seed"]]
        == [(seed, regime) for seed in SEEDS for regime in REGIMES], "native_accuracy_by_seed axes")
for x in d["native_accuracy_by_seed"]:
    for layer in map(str, TARGETS):
        hits, total = native_by_seed[str(x["seed"])][x["regime"]][layer]
        compared += 1
        same(f"native_accuracy_by_seed|{x['seed']}|{x['regime']}|{layer}", x[layer], hits / total)

# --- sender positive control ---
by_block = d["x_positive_control_by_sender_block"]
threshold = d["x_positive_control_threshold"]
require(set(by_block) == set(map(str, BLOCKS)), "positive control blocks")
positive = {}
for block in BLOCKS:
    entries = by_block[str(block)]
    require([e["seed"] for e in entries] == SEEDS, f"positive control seeds of block {block}")
    for e in entries:
        t = tally[e["seed"], "seen_names", ("name_last_token", block, "embed", "reconstruction", "full"), "intact"]
        accuracy = t.correct / t.total
        compared += 1
        same(f"positive_control|{block}|{e['seed']}.accuracy", e["accuracy"], accuracy)
        same(f"positive_control|{block}|{e['seed']}.holds", e["holds"], accuracy >= threshold)
        positive.setdefault(str(block), {})[str(e["seed"])] = {"intact": t.counts(), "holds": accuracy >= threshold}
compared += 1
same("x_positive_control", d["x_positive_control"], all(v["holds"] for b in positive.values() for v in b.values()))

print(f"rows read: {read}")
print(f"summary/rows comparisons: {compared} ({fields} fields), largest float difference {largest:.3g}")
print(f"{len(mismatches)} mismatch, {bad_rows} inconsistent rows")
for message in mismatches[:10]:
    print("  " + message)
failures = []
if mismatches:
    failures.append(f"{len(mismatches)} mismatch between summary and rows")
if bad_rows:
    failures.append(f"{bad_rows} inconsistent rows")
if summary_sha != SUMMARY_SHA:
    failures.append(f"summary sha256 {summary_sha} is not that of the recorded run")
if rows_sha != ROWS_SHA:
    failures.append(f"rows sha256 {rows_sha} is not that of the recorded run")
require(not failures, "; ".join(failures))


# --- cells ---
def key_of(regime, cell):
    site, block, target, mode, rank = cell
    return "|".join([regime, site, f"S{block}", f"T{target}", f"rank_{rank}", mode])


def pooled(regime, cell, condition):
    """Name/label tallies of one condition of a cell, seeds pooled."""
    site, block, target, mode, rank = cell
    if condition in CELL_CONTROLS:
        cell = (None, None, target if condition in LAYER_SHARED else None, None, None)
    out = {}
    for seed in SEEDS:
        for k, (hits, total) in tally[seed, regime, cell, condition].names.items():
            v = out.setdefault(k, [0, 0])
            v[0] += hits
            v[1] += total
    return out


def count(table, keep):
    return [sum(v[i] for k, v in table.items() if keep(k[1])) for i in (0, 1)]


def by_name(table, keep):
    out = {}
    for (name, label), (hits, total) in table.items():
        if keep(label):
            v = out.setdefault(name, [0, 0])
            v[0] += hits
            v[1] += total
    return {name: hits / total for name, (hits, total) in out.items()}


def contrast(a, b):
    require(a.keys() == b.keys() and len(a) > 1, "names differ between paired conditions")
    v = [a[k] - b[k] for k in sorted(a)]
    return statistics.mean(v), statistics.stdev(v) / math.sqrt(len(v)), len(v)


def rounded(c):
    return {"mean": R(c[0]), "se": R(c[1]), "n_names": c[2]}


labels = Counter()
for seed in SEEDS:
    t = tally[seed, "held_out_names", (None, None, None, None, None), "no_message"]
    labels.update(dict(enumerate(t.predicted)))
modal = max(sorted(labels), key=labels.get)

cells = {}
above = {"non_modal_label_rows": {}, "all_rows": {}}
for regime in REGIMES:
    for site in SITES:
        for block in BLOCKS:
            for target in TARGETS:
                for mode in MODES:
                    for rank in RANKS:
                        cell = (site, block, target, mode, rank)
                        per_seed = {}
                        for seed in SEEDS:
                            e = per_seed[str(seed)] = {c: tally[seed, regime, cell, c].counts() for c in FITTED}
                            for c in CELL_CONTROLS:
                                shared = (None, None, target if c in LAYER_SHARED else None, None, None)
                                e[c] = tally[seed, regime, shared, c].counts()
                            t = tally[seed, regime, cell, "intact"]
                            e["intact_logp_minus_no_message"] = R(t.dlogp / t.total)
                            e["paired_logp_intact_minus_deranged"] = R(paired_done[seed, regime, cell]["logp_correct"])
                            e["intact_predicted_A"] = t.predicted[0]
                        tables = {c: pooled(regime, cell, c) for c in FITTED + CELL_CONTROLS}
                        intact = tables["intact"]
                        entry = {
                            "per_seed": per_seed,
                            "pooled": {c: count(v, lambda label: True) for c, v in tables.items()},
                            "not_A": {c: count(v, lambda label: label != 0) for c, v in tables.items()},
                            "not_modal": {c: count(v, lambda label: label != modal) for c, v in tables.items()},
                            "intact_predicted_labels": [
                                sum(tally[seed, regime, cell, "intact"].predicted[i] for seed in SEEDS)
                                for i in range(4)
                            ],
                            "intact_acc_by_correct_label": {
                                name: R(hits / total)
                                for i, name in enumerate(d["labels"])
                                for hits, total in [count(intact, lambda label: label == i)]
                            },
                            "not_A_intact_minus_by_name": {
                                c: rounded(contrast(by_name(intact, lambda l: l != 0), by_name(tables[c], lambda l: l != 0)))
                                for c in ("deranged", "no_message")
                            },
                            "alpha_counts": {}, "alpha_at_grid_edge": 0, "fits": 0,
                        }
                        if rank == "full":
                            found = fits[regime, cell[:4]]
                            require(len(found) == (20 if regime == REGIMES[0] else 5), "fits per cell")
                            allowed = d["game_alpha_grid" if mode == "game" else "alpha_grid"]
                            require(all(f["alpha"] in allowed for f in found), "alpha outside the grid")
                            entry["alpha_counts"] = dict(Counter(str(f["alpha"]) for f in found))
                            entry["alpha_at_grid_edge"] = sum(f["alpha"] in (allowed[0], allowed[-1]) for f in found)
                            entry["fits"] = len(found)
                        key = key_of(regime, cell)
                        cells[key] = entry
                        if regime != "held_out_names":
                            continue
                        for tag, keep in (("non_modal_label_rows", lambda l: l != modal), ("all_rows", lambda l: True)):
                            gaps = {c: contrast(by_name(intact, keep), by_name(tables[c], keep)) for c in REFERENCES}
                            above[tag][key] = {
                                **{c: rounded(g) for c, g in gaps.items()},
                                "above": all(g[0] > max(2 * g[1], MARGIN) for g in gaps.values()),
                            }

H = "held_out_names|name_last_token|S%d|T%s|rank_full|game"
accuracy = lambda block, target: by_name(
    pooled("held_out_names", ("name_last_token", block, target, "game", "full"), "intact"), lambda l: True)
paired_by_name = {}
for block in BLOCKS:
    paired_by_name[f"S{block}_embed_minus_T0_game"] = rounded(contrast(accuracy(block, "embed"), accuracy(block, 0)))
for block in BLOCKS[1:]:
    for target, tag in ((0, "T0"), ("embed", "embed")):
        paired_by_name[f"S{block}_minus_S11_{tag}_game"] = rounded(contrast(accuracy(block, target), accuracy(11, target)))

contrasts = {
    "intact_above_controls": {
        tag: {"cells_above": sum(v["above"] for v in found.values()), "cells": len(found),
              "not_above": sorted(k for k, v in found.items() if not v["above"]), "by_cell": found}
        for tag, found in above.items()
    },
    "modal_no_message_label": {"index": modal, "label": d["labels"][modal],
                               "counts_held_out_all_seeds": [labels[i] for i in range(4)]},
    "paired_accuracy_by_name": paired_by_name,
    "forwards": {"planned": d["planned_batched_forwards"], "done": d["batched_forwards"],
                 "complete": d["complete"], "completed_seeds": d["completed_seeds"]},
}
source = {
    "summary": {"file": os.path.basename(summary_path), "sha256": summary_sha},
    "rows": {"file": os.path.basename(rows_path), "sha256": rows_sha, "rows": read},
    "script": {"file": os.path.basename(__file__), "sha256": sha(__file__)},
    "validator": {"file": "granite_checks.py", "sha256": sha(checks.__file__)},
    "code_sha256": d["code_sha256"],
    "model_revisions": {role: d["config"][role + "_rev"] for role in ("sender", "receiver")},
    "model_layers_width": {role: [m["n_layers"], m["width"]] for role, m in d["models"].items()},
    "cross_check": {"comparisons": compared, "fields": fields, "mismatches": len(mismatches),
                    "inconsistent_rows": bad_rows, "largest_float_difference": largest,
                    "tolerance": TOL, "passed": True},
    "game_alpha_grid": d["game_alpha_grid"], "alpha_grid": d["alpha_grid"],
    "seeds": d["config"]["seeds"], "n_names": len(d["names"]),
}
result = {
    "source": source,
    "positive_control": {"threshold": threshold, "by_sender_block_and_seed": positive},
    "native_accuracy_by_seed_and_regime": native_by_seed,
    "cells": cells,
    "contrasts": contrasts,
}
notes = (
    "Counts are [correct, total]. pooled and not_A sum the five seeds. Deranged pools four draws. "
    "not_modal keeps the rows whose correct label is not the modal no-message label of this run "
    "(contrasts.modal_no_message_label). not_A keeps the rows whose correct label is not A; it is "
    "not comparable with not_A of cells-ridge-full3.json, because the modal label differs. "
    "intact_predicted_labels counts the predictions of intact for the four labels, seeds pooled. "
    "rank_8 keys carry fits 0 and alpha_counts {} because rank 8 reuses the penalty selected at "
    "full rank. Alpha counts are listed on the rank_full key only, "
    "over (seed, outer fold) fits for held-out names and over seeds for seen names. Selected penalties "
    "are copied from the summary. intact_above_controls: held-out names, difference of accuracy by "
    "name (seeds pooled), SE = sample stdev / sqrt(names), above when the three differences exceed "
    "max(2 SE, 0.02). Seeds share source states."
)
with open(out_path, "x") as f:
    json.dump({"ridge_granite": result, "_notes": notes}, f, indent=1, sort_keys=True)
    f.write("\n")
for tag, v in contrasts["intact_above_controls"].items():
    print(f"{tag}: {v['cells_above']} of {v['cells']} cells above; not above: {v['not_above']}")
print(f"modal no-message label {modal}; cells {len(cells)}")
