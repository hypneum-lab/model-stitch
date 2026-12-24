# ruff: noqa  (one-off derivation script, kept verbatim for traceability)
"""Derive cells from the compose_bridge run with matched fits.

What is pooled, per quantity. Only game_alpha_counts, game_alpha_at_grid_edge
and fits pool seeds (below). No quantity pools sources, sender blocks or
regimes; no_message and mean_only rows are shared by the run across sources and
sender blocks. The outer folds of a cell are pooled in every quantity scored on
them.
- per_seed: one entry per sender order and per query. Nothing else pooled.
- per_seed_sender_order, delta_logp_vs_no_message, predicted_labels,
  intact_predicted_labels: per sender order, BOTH QUERIES POOLED.
- paired (mean, se, min_pair, bootstrap_ci95): per sender order, BOTH QUERIES
  POOLED; paired_per_query: per sender order and per query. Both average over
  ordered colour pairs (clusters). binding and presence contrasts exist per
  query only.
- intact_by_alpha: per sender order and per query.
- selections: one fit per seed and fold; the top-level criteria pool both
  queries and, when the fit uses them, both sender orders.
- game_alpha_counts, game_alpha_at_grid_edge, fits: POOL ALL SEEDS AND FOLDS
  of a cell.
- controls: per sender order and per query. controls.no_message_predicted_labels,
  no_message_modal and seen_pairs_two_slot_at_least_0_80 pool BOTH SENDER
  ORDERS (the first two pool both queries too; the third is per query).

Recounted from the per-row file (any difference stops the script): correct,
total, accuracy, presence, binding, other_present_rate, donor_follow,
predicted_labels, mean_logp_correct and delta_logp_vs_no_message of every
condition and control, per sender order and per query; per colour pair and mean
paired differences in accuracy and log probability; binding and presence point
contrasts; fit_order of every cell; the no_message control's pooled predicted
labels, modal label, share and tie; the seen_pairs threshold flags (required
when seen_pairs is measured); intact_by_alpha at the selected alpha, only for a
cell and seed whose folds all select the same alpha. Row groups that no summary
entry uses are mismatches too.

Folds: for every condition written with a fold (all but no_message, whose rows
are seed-level and carry none), the SET of folds in the rows is compared with
the folds of selections. Which item belongs to which fold is not compared.

NOT recounted, copied from the summary (the first three are counted apart in
the output): bootstrap intervals (numpy generator); the rest of the
intact_by_alpha curve (no rows are written for it); everything in selections
(inner games write no rows); and the run metadata (intact_by_alpha_note,
matched_fit_assignment, seed_dependence, game_alpha_grid, control_thresholds,
code_sha256, forward counts).

Usage: make_cells15.py <compose_bridge summary json> <rows jsonl.gz> <out json>
                       [--expect-cells N]
       make_cells15.py --self-test <summary json> <rows jsonl.gz>
The output file must not exist. The self-test changes the predicted label of one
intact row, and its correctness with it, in a temporary copy; it passes only if
the derivation then exits 1 on a count mismatch.
"""
import gzip, hashlib, json, math, os, statistics, subprocess, sys, tempfile
from collections import Counter


def self_test(summary, rows):
    with tempfile.TemporaryDirectory() as tmp:
        bad, out = os.path.join(tmp, "rows.jsonl.gz"), os.path.join(tmp, "cells.json")
        flipped = False
        with gzip.open(rows, "rt") as f, gzip.open(bad, "wt", compresslevel=1) as g:
            for line in f:
                if not flipped:
                    r = json.loads(line)
                    if r["condition"] == "intact":
                        # keep the row coherent: label and correctness change together
                        label = r["correct_label"]
                        if r["correct"]:
                            label = next(x for x in "ABCD" if x != label)
                        r["predicted_label"], r["correct"] = label, not r["correct"]
                        line, flipped = json.dumps(r) + "\n", True
                g.write(line)
        if not flipped:
            sys.exit("self-test FAILED: no intact row to change")
        p = subprocess.run([sys.executable, os.path.abspath(__file__), summary, bad, out],
                           capture_output=True, text=True)
        print(p.stdout[-6000:] + p.stderr[-2000:])
        ok = (p.returncode == 1 and "MISMATCH correct " in p.stdout
              and "row_correct_flag" not in p.stdout and not os.path.exists(out))
        print("self-test", "passed" if ok else "FAILED", "- derivation exit code", p.returncode)
        sys.exit(0 if ok else 1)


if sys.argv[1] == "--self-test":
    self_test(*sys.argv[2:4])

ps, pr, out = sys.argv[1:4]
extra = sys.argv[4:]
if extra and (len(extra) != 2 or extra[0] != "--expect-cells"):
    sys.exit("unknown arguments: %s" % " ".join(extra))
expect_cells = int(extra[1]) if extra else None
if os.path.exists(out):
    sys.exit("refusing to overwrite an existing output file: " + os.path.basename(out))
d = json.load(open(ps))
ORDERS = ("forward", "reversed")
SOURCES = ("two_slot", "delimiter_token", "second_colour_token", "two_slot_positional")
DONOR_CONDITIONS = ("intact", "deranged", "swapped", "single_change_first", "single_change_second")
CONDITIONS = DONOR_CONDITIONS + ("no_message", "mean_only")
CONTRASTS = ("deranged", "no_message")
LABELS = "ABCD"
ROW_ID = ("profile_id", "context", "sender_order", "object_index", "template", "question_template", "nouns")
REGIMES = d["measured_regimes"]

mism, checked, checked_by = [], 0, Counter()
missing, not_in_rows = Counter(), Counter()


def fail(*what):
    mism.append(what)


def require(ok, *what):
    """Explicit check, kept under python -O."""
    if not ok:
        fail(*what)


# ---- completeness and shape
require(d["complete"] is True, "run not complete")
require(d["noun_orders"] == "both", "noun_orders", d["noun_orders"])
require(len(REGIMES) == len(set(REGIMES)), "duplicate measured_regimes")
plan = d["planned_forwards"]
require(d.get("batched_forwards") == plan["total"], "forwards", d.get("batched_forwards"), plan["total"])
require([s["seed"] for s in d["per_seed"]] == d["config"]["seeds"], "seeds differ from the config")
cell_ids = sorted((src, sl, rl) for src in SOURCES for sl in d["sender_blocks"] for rl in d["receiver_blocks"])
planned_total = 0
for s in d["per_seed"]:
    require(s["complete"] is True, "seed not complete", s["seed"])
    seed_plan = plan.get("per_seed_by_seed", {}).get(str(s["seed"]), plan)
    require(s["batched_forwards"] == s["planned_forwards"] == seed_plan["per_seed"], "forwards of seed", s["seed"])
    planned_total += seed_plan["per_seed"]
    require(sorted((c["source"], c["sender_block"], c["receiver_block"]) for c in s["cells"]) == cell_ids,
            "cells of seed", s["seed"])
    require(len(cell_ids) == seed_plan["cells"], "planned cells of seed", s["seed"])
    for c in s["cells"]:
        where = (s["seed"], c["source"], c["sender_block"], c["receiver_block"])
        require(set(c["regimes"]) == set(REGIMES), "regimes", where, sorted(set(c["regimes"]) ^ set(REGIMES)))
        for reg, x in c["regimes"].items():
            require(set(x["conditions"]) == set(CONDITIONS), "conditions", where, reg)
            require(("intact_by_alpha" in x) == (c["source"] == "delimiter_token"), "intact_by_alpha", where, reg)
require(planned_total == plan["total"], "planned forwards total", planned_total, plan["total"])
if mism:
    for m in mism[:10]:
        print("MISMATCH", *m)
    print("completeness or shape checks failed:", len(mism))
    sys.exit(1)

# ---- read rows
def same(a, b):
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
    return a == b


def check(kind, where, summary_value, row_value):
    global checked
    checked += 1
    checked_by[kind] += 1
    if not same(summary_value, row_value):
        fail(kind, where, "summary", summary_value, "rows", row_value)


ids, groups, folds, fit_orders, n_rows = {}, {}, {}, {}, 0
with gzip.open(pr, "rt") as f:
    for line in f:
        r = json.loads(line)
        n_rows += 1
        cond = r["condition"]
        key = (r["seed"], r.get("source"), r.get("sender_block"), r.get("receiver_block"), r.get("regime"), cond)
        i = ids.setdefault(tuple(tuple(r[n]) if isinstance(r[n], list) else r[n] for n in ROW_ID), len(ids))
        obj, pair = r["object_index"], tuple(r["ordered_pair"])
        col = r["candidates"][LABELS.index(r["predicted_label"])]
        if r["correct"] != (r["predicted_label"] == r["correct_label"]) or r["correct"] != (col == pair[obj]):
            fail("row_correct_flag", key, "profile", r["profile_id"], "query", obj)
        donor = r.get("donor_pair")
        g = groups.setdefault(key, {})
        if i in g:
            fail("duplicate_row", key, "profile", r["profile_id"], "query", obj)
        g[i] = (r["sender_order"], obj, bool(r["correct"]), r["predicted_label"], col in pair,
                col == pair[1 - obj], None if donor is None else col == donor[obj], r["logp_correct"], pair)
        fit_orders.setdefault(key, set()).add(r["fit_order"])
        if "fold" in r:
            folds.setdefault(key, set()).add(r["fold"])
used = set()


def take(key):
    used.add(key)
    if key not in groups:
        fail("no_rows", key)
    return groups.get(key, {})


def rate(a, b):
    return a / b if b else None


def check_stats(where, p, rows, base, donors):
    """Recount one summary block from its rows and their no_message rows."""
    n = len(rows)
    correct = sum(v[2] for v in rows.values())
    present = sum(v[4] for v in rows.values())
    check("total", where, p["total"], n)
    check("correct", where, p["correct"], correct)
    check("accuracy", where, p["accuracy"], rate(correct, n))
    check("presence", where, p["presence"], rate(present, n))
    check("binding", where, p["binding"], rate(correct, present))
    check("other_present_rate", where, p["other_present_rate"], rate(sum(v[5] for v in rows.values()), n))
    labels = Counter(v[3] for v in rows.values())
    check("predicted_labels", where, p["predicted_labels"], {l: labels[l] for l in LABELS})
    check("mean_logp_correct", where, p["mean_logp_correct"], rate(math.fsum(v[7] for v in rows.values()), n))
    if "delta_logp_vs_no_message" in p:
        if all(i in base for i in rows) and n:
            check("delta_logp", where, p["delta_logp_vs_no_message"],
                  math.fsum(v[7] - base[i][7] for i, v in rows.items()) / n)
        else:
            fail("delta_logp", where, "rows without a no_message row")
    if donors:
        if any(v[6] is None for v in rows.values()):
            missing["donor_follow (donor_pair)"] += 1
            fail("donor_pair missing", where)
        else:
            check("donor_follow", where, p["donor_follow_rate"], rate(sum(v[6] for v in rows.values()), n))
    elif p.get("donor_follow_rate") is not None:
        missing["donor_follow (condition without donors)"] += 1
        fail("donor_follow_rate on a condition without donors", where)


def check_report(where, v, rows, base, donors):
    for o in ORDERS:
        sub = {i: x for i, x in rows.items() if x[0] == o}
        w = v["by_sender_order"][o]
        check_stats(where + (o,), w, sub, base, donors)
        require([p["object_index"] for p in w["per_query"]] == [0, 1], "per_query", where + (o,))
        for p in w["per_query"]:
            check_stats(where + (o, p["object_index"]), p,
                        {i: x for i, x in sub.items() if x[1] == p["object_index"]}, base, donors)


def check_paired(where, p, intact, control, rows_ids, per_query):
    if not rows_ids:
        fail("paired", where, "no rows")
        return
    clusters = {}
    for i in rows_ids:
        a, b = intact[i], control[i]
        clusters.setdefault(a[8], []).append((a, b))
    means = {pair: (sum(a[2] - b[2] for a, b in v) / len(v), math.fsum(a[7] - b[7] for a, b in v) / len(v))
             for pair, v in clusters.items()}
    check("paired_n_clusters", where, p["n_clusters"], len(means))
    check("paired_pairs", where, sorted(tuple(e["pair"]) for e in p["per_pair"]), sorted(means))
    for e in p["per_pair"]:
        m = means.get(tuple(e["pair"]))
        if m is None:
            continue
        check("paired_pair_accuracy", where + (tuple(e["pair"]),), e["accuracy"], m[0])
        check("paired_pair_logp", where + (tuple(e["pair"]),), e["mean_logp_correct"], m[1])
    for j, name in enumerate(("accuracy", "mean_logp_correct")):
        check("paired_mean", where + (name,), p[name]["mean"], rate(math.fsum(m[j] for m in means.values()), len(means)))
        not_in_rows["paired bootstrap interval"] += 1
    if per_query:
        sides = list(zip(*(x for v in clusters.values() for x in v)))
        totals = [(sum(x[2] for x in s), sum(x[4] for x in s), len(s)) for s in sides]
        valid_binding = all(t[1] for t in totals)
        valid_presence = all(t[2] for t in totals)
        for name, num, den, valid in (("binding", 0, 1, valid_binding), ("presence", 1, 2, valid_presence)):
            point = totals[0][num] / totals[0][den] - totals[1][num] / totals[1][den] if valid else None
            check("paired_" + name, where, p[name]["mean"], point)
            not_in_rows["paired bootstrap interval"] += 1


curve_checked = Counter()
for s in d["per_seed"]:
    seed = s["seed"]
    carrier = take((seed, None, None, None, None, "no_message"))
    if not carrier:
        fail("seed without no_message rows", seed)
        continue
    nm = s["controls"]["no_message"]
    labels = Counter(v[3] for v in carrier.values())
    modal = max(LABELS, key=lambda label: labels[label])
    where = (seed, "control", "no_message", "pooled")
    check("no_message_predicted_labels", where, nm["predicted_labels"], {l: labels[l] for l in LABELS})
    check("no_message_modal", where, nm["modal_label"], modal)
    check("no_message_modal", where, nm["modal_label_share"], labels[modal] / len(carrier))
    check("no_message_modal", where, nm["modal_label_tied"], sum(labels[l] == labels[modal] for l in LABELS) > 1)
    for name, v in s["controls"].items():
        if not (isinstance(v, dict) and "by_sender_order" in v):
            continue
        where = (seed, "control", name)
        tail = (0, "seen_pairs") if name == "receiver_to_receiver" else (None, None)
        check_report(where, v, take((seed, None, None) + tail + (name,)), carrier, False)
    for c in s["cells"]:
        for reg, x in c["regimes"].items():
            cell = (seed, c["source"], c["sender_block"], c["receiver_block"], reg)
            rows = {}
            for cond in CONDITIONS:
                if cond == "no_message":
                    continue
                key = (seed, None, None, c["receiver_block"], reg) if cond == "mean_only" else cell
                rows[cond] = take(key + (cond,))
                if cond != "intact":
                    check("same_items", cell + (cond,), True, rows[cond].keys() == rows["intact"].keys())
            if not rows["intact"] or not rows["intact"].keys() <= carrier.keys():
                fail("intact rows absent or without a no_message row", cell)
                continue
            rows["no_message"] = {i: carrier[i] for i in rows["intact"]}
            for cond in CONDITIONS:
                check_report(cell + (cond,), x["conditions"][cond], rows[cond], rows["no_message"],
                             cond in DONOR_CONDITIONS)
            selected_folds = sorted(f["fold"] for f in x["selections"])
            for cond in CONDITIONS:
                if cond == "no_message":
                    continue
                key = ((seed, None, None, c["receiver_block"], reg) if cond == "mean_only" else cell) + (cond,)
                check("folds", cell + (cond,), selected_folds, sorted(folds.get(key, ())))
                check("fit_order", cell + (cond,), [x["fit_order"]], sorted(map(str, fit_orders.get(key, ()))))
            alphas = {f["game"]["alpha"] for f in x["selections"]}
            if "intact_by_alpha" in x and len(alphas) == 1:
                alpha = str(alphas.pop())
                if alpha in x["intact_by_alpha"]:
                    before = checked
                    check_report(cell + ("intact_by_alpha", alpha), x["intact_by_alpha"][alpha],
                                 rows["intact"], rows["no_message"], True)
                    curve_checked.update(comparisons=checked - before, entries=1)
                else:
                    fail("intact_by_alpha", cell, "no entry at the selected alpha", alpha)
            for o in ORDERS:
                in_order = [i for i, v in rows["intact"].items() if v[0] == o]
                for k in CONTRASTS:
                    name = "intact_minus_" + k
                    p = x["paired"]["by_sender_order"][o][name]
                    if not all(i in rows[k] for i in in_order):
                        fail("paired", cell, o, name, "items differ")
                        continue
                    check_paired(cell + (o, name), p, rows["intact"], rows[k], in_order, False)
                    for q in p["per_query"]:
                        sub = [i for i in in_order if rows["intact"][i][1] == q["object_index"]]
                        check_paired(cell + (o, name, q["object_index"]), q, rows["intact"], rows[k], sub, True)
    flags = s["seen_pairs_two_slot_at_least_0_80"]
    if flags is None:
        require("seen_pairs" not in REGIMES, "seen_pairs measured but its threshold flags are None", seed)
    else:
        intact = groups.get((seed, "two_slot", d["seen_pairs_two_slot_sender_block"], 0, "seen_pairs", "intact"), {})
        low = d["control_thresholds"]["recorded_seen_pairs_min"]
        got = []
        for obj in (0, 1):
            v = [x[2] for x in intact.values() if x[1] == obj]
            got.append(bool(v) and sum(v) / len(v) >= low)
        check("seen_pairs_threshold", (seed,), flags, got)
for key in groups:
    if key not in used:
        fail("rows_not_in_summary", key, len(groups[key]))


def report_counts():
    for m in mism[:10]:
        print("MISMATCH", *m)
    print("rows", n_rows, "comparisons", checked, "mismatches", len(mism))
    print("comparisons by kind", dict(sorted(checked_by.items())))
    print("could not compare, field missing in rows", sum(missing.values()), dict(missing))


if mism or not checked:
    report_counts()
    sys.exit(1)

# ---- derive
R = lambda x: None if x is None else round(x, 4)
RL = lambda x: None if x is None else [R(v) for v in x]


def counts(p):
    e = {"correct": [p["correct"], p["total"]], "presence": R(p["presence"]), "binding": R(p["binding"]),
         "other_present": R(p["other_present_rate"]), "predicted_labels": p["predicted_labels"]}
    if p.get("donor_follow_rate") is not None:
        e["donor_follow"] = [round(p["donor_follow_rate"] * p["total"]), p["total"]]
    return e


def q(v):
    return {o: [counts(p) for p in v["by_sender_order"][o]["per_query"]] for o in ORDERS}


def interval(e):
    r = {"mean": R(e["mean"]), "bootstrap_ci95": RL(e["bootstrap_ci95"])}
    if "defined_bootstrap_draws" in e:
        r["defined_bootstrap_draws"] = e["defined_bootstrap_draws"]
    return r


def paired(x):
    # mean and standard error over ordered colour pairs (clusters)
    r, per_query = {}, {}
    for o in ORDERS:
        r[o], per_query[o] = {}, {}
        for name, v in x["by_sender_order"][o].items():
            a = [p["accuracy"] for p in v["per_pair"]]
            r[o][name] = {"n_clusters": v["n_clusters"], "mean": R(statistics.mean(a)),
                          "se": R(statistics.stdev(a) / len(a) ** 0.5), "min_pair": R(min(a)),
                          "accuracy_bootstrap_ci95": RL(v["accuracy"]["bootstrap_ci95"]),
                          "mean_logp_correct": interval(v["mean_logp_correct"])}
            per_query[o][name] = [
                {k: interval(w[k]) for k in ("accuracy", "mean_logp_correct", "binding", "presence")}
                for w in v["per_query"]]
    return r, per_query


def crit(g):
    return {k: R(v) for k, v in g.items()}


def selection(f):
    g = f["game"]
    not_in_rows["selection of one fit"] += 1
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
    not_in_rows["intact_by_alpha query block"] += len(x) * len(ORDERS) * 2
    return {alpha: {o: [{"correct": [p["correct"], p["total"]], "mean_logp_correct": R(p["mean_logp_correct"]),
                         "presence": R(p["presence"]), "binding": R(p["binding"])}
                        for p in v["by_sender_order"][o]["per_query"]] for o in ORDERS}
            for alpha, v in x.items()}


controls, cells = {}, {}
for s in d["per_seed"]:
    sd = str(s["seed"])
    controls[sd] = {k: q(v) for k, v in s["controls"].items() if isinstance(v, dict) and "by_sender_order" in v}
    nm = s["controls"]["no_message"]
    controls[sd]["no_message_predicted_labels"] = nm["predicted_labels"]
    controls[sd]["no_message_modal"] = [nm["modal_label"], R(nm["modal_label_share"]), nm["modal_label_tied"]]
    controls[sd]["seen_pairs_two_slot_at_least_0_80"] = s["seen_pairs_two_slot_at_least_0_80"]
    for c in s["cells"]:
        k = "%s|S%s|R%s" % (c["source"], c["sender_block"], c["receiver_block"])
        for reg, x in c["regimes"].items():
            e = cells.setdefault(k + "|" + reg, {
                "fit_order": x["fit_order"], "per_seed": {}, "per_seed_sender_order": {},
                "delta_logp_vs_no_message": {}, "intact_predicted_labels": {}, "predicted_labels": {},
                "paired": {}, "paired_per_query": {}, "selections": {},
                "game_alpha_counts": Counter(), "game_alpha_at_grid_edge": 0, "fits": 0})
            if e["fit_order"] != x["fit_order"]:
                sys.exit("MISMATCH fit_order differs across seeds: " + k + "|" + reg)
            v = x["conditions"]
            by_o = lambda f: {cond: {o: f(v[cond]["by_sender_order"][o]) for o in ORDERS} for cond in v}
            e["per_seed"][sd] = {cond: q(v[cond]) for cond in v}
            e["per_seed_sender_order"][sd] = by_o(counts)
            e["delta_logp_vs_no_message"][sd] = by_o(lambda w: R(w["delta_logp_vs_no_message"]))
            e["intact_predicted_labels"][sd] = {o: v["intact"]["by_sender_order"][o]["predicted_labels"] for o in ORDERS}
            e["predicted_labels"][sd] = by_o(lambda w: w["predicted_labels"])
            e["paired"][sd], e["paired_per_query"][sd] = paired(x["paired"])
            e["selections"][sd] = [selection(f) for f in x["selections"]]
            for f in x["selections"]:
                e["game_alpha_counts"][str(f["game"]["alpha"])] += 1
                e["game_alpha_at_grid_edge"] += bool(f["game"]["grid_edge"])
                e["fits"] += 1
            if "intact_by_alpha" in x:
                e.setdefault("intact_by_alpha", {})[sd] = by_alpha(x["intact_by_alpha"])
                e["intact_by_alpha_note"] = x["intact_by_alpha_note"]
for e in cells.values():
    e["game_alpha_counts"] = dict(e["game_alpha_counts"])
if curve_checked["entries"]:
    # those entries were recounted above: 2 sender orders x 2 queries each
    not_in_rows["intact_by_alpha query block"] -= 4 * curve_checked["entries"]
if expect_cells is not None and len(cells) != expect_cells:
    print("MISMATCH cells", len(cells), "expected", expect_cells)
    sys.exit(1)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


summary_sha, rows_sha = sha(ps), sha(pr)
with open(out, "x") as f:
    json.dump({
        "source": {"file": os.path.basename(ps), "sha256": summary_sha,
                   "rows_file": os.path.basename(pr), "rows_sha256": rows_sha, "rows": n_rows,
                   "recount_comparisons": checked, "recount_mismatch": len(mism),
                   "recount_missing_field": dict(missing), "not_recounted": dict(not_in_rows),
                   "intact_by_alpha_recounted": dict(curve_checked),
                   "batched_forwards": d["batched_forwards"], "planned_forwards": plan["total"],
                   "code_sha256": d["code_sha256"]},
        "measured_regimes": REGIMES, "matched_fit_assignment": d["matched_fit_assignment"],
        "seed_dependence": d["seed_dependence"],
        "note": "Cell key = source|S<sender block>|R<receiver block>|<regime>. Query lists are indexed by "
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
                "selection. Seeds share source states and are not replications.",
        "game_alpha_grid": d["game_alpha_grid"], "control_thresholds": d["control_thresholds"],
        "controls": controls, "cells": cells},
        f, indent=1, sort_keys=True)
report_counts()
print("not recounted, no rows by design", dict(not_in_rows))
print("intact_by_alpha recounted at the selected alpha", dict(curve_checked))
print("regimes", " ".join(REGIMES))
print("summary sha256", summary_sha)
print("rows sha256", rows_sha)
print("cells", len(cells), "(regimes %d, per seed %d)" % (len(REGIMES), len(cell_ids) * len(REGIMES)))
