# ruff: noqa  (one-off derivation script, kept verbatim for traceability)
"""Derive cells from the two compose_bridge runs at matched absolute penalty.

Two runs of the same code, held_out_templates only, one sender block and a
one-value game grid each: sender block 11 at relative penalty 1.882, sender
block 21 at relative penalty 0.05313. Their counterparts in the earlier
runs of cells-compose-swap5.json (both blocks, relative penalty 0.1 and 1)
are block 21 at 0.1 and block 11 at 1.

The recount functions are copied from make_cells18.py, not imported: that
script runs its derivation at import time. One extension: the blocks that
pool both sender orders (conditions, controls, paired differences), which
make_cells18.py does not compare, are recounted too.

Recounted from the per-row files, for the two new runs and again for the two
earlier runs: correct, total, accuracy, presence, binding,
other_present_rate, donor_follow, predicted_labels, mean_logp_correct and
delta_logp_vs_no_message of every source, sender block, condition, sender
order, query and seed, and of the controls; per colour pair and mean paired
differences; binding and presence point contrasts; intact_by_alpha at the
one grid value; the no-message label counts and, pooled, per sender order and
per query, the modal label fields; the seen-pairs threshold flags. All contrasts and seed ranges of the output are computed
from those recounted counts.

Checked on every row: correctness flag, queried object position against the
sender order and query, swapped donor pair reversed, no duplicate,
predicted_label is the argmax of label_logits and logp_correct is its log
softmax at the correct label (tolerance 1e-6).

Checked in the summaries, rows not being able to show it:
batched_forwards_by_phase against the plan and the seed total;
donor_fit_status against the rule of the module for held_out_templates
(out_of_sample for swapped and single_change, absent elsewhere).

Checked against the two earlier runs, each stopping the script:
- the earlier summaries and row files have the sha256 recorded in
  cells-compose-swap5.json, and their recount reproduces its cells and
  controls value by value, bootstrap fields excepted;
- each new summary has the same keys as the earlier one at every level (a
  missing section or an unknown key stops), the same list lengths, and the
  same code_sha256 and top-level values apart from those of the design
  (forwards, penalty grid, sender blocks, per_seed, output paths); the sender
  blocks and seen_pairs_two_slot_sender_block are the block of the run;
- splits and site_audit of every seed are equal;
- controls, no_message and mean_only of the summaries are equal at the same
  block;
- every row has the same items, folds and donors as the row of both earlier
  runs at the same block (all fields except the four score fields); rows of
  the controls and of mean_only (no source) are equal in all fields;
- every penalty of every source and fold equals the new relative value times
  the per-unit penalty of both earlier runs;
- the absolute End penalty of a new run over that of its counterpart, fold
  by fold, lies in [umin/umax, umax/umin], where u is the per-unit End
  penalty of block 21 over that of block 11 in the earlier runs, one value
  per fold. Both new relative values stand for a factor of about 18.8
  between the blocks (1.882 / 0.1 and 1 / 0.05313), a value inside
  [umin, umax]; a ratio of one fold then cannot leave that interval.

Copied from the summaries without recount: bootstrap intervals and
everything in selections (inner games write no rows), inner accuracies,
reconstruction_alpha and penalties included.
NOT compared with rows and not in the output: the other summary fields that
repeat a count in another form (accuracy_by_correct_label,
delta_accuracy_vs_no_message, predicted_label_distribution,
swapped_follow_rate), the alpha of receiver_to_receiver, and config,
site_audit and splits (the last two compared between runs only).

comparison_at_matched_absolute_penalty holds the End source only: the
absolute penalties of the other sources do not match between the paired
runs (absolute_penalty_ratio_by_source).

Usage: make_cells20.py <swap5 cells json>
                       <summary s11a1.882> <rows> <summary s21a0.05313> <rows>
                       <summary swap5 a0.1> <rows> <summary swap5 a1> <rows>
                       <out json>
The output file must not exist.
"""
import gzip, hashlib, json, math, os, statistics, sys
from collections import Counter

END = "delimiter_token"
ORDERS = ("forward", "reversed")
# (sender order, object index) by the position of the queried object
MENTION = {"first": (("forward", 0), ("reversed", 1)), "second": (("forward", 1), ("reversed", 0))}
SOURCES = ("two_slot", "delimiter_token", "second_colour_token", "two_slot_positional")
SCORES = ("predicted_label", "correct", "logp_correct", "label_logits")
# new run: (relative penalty, sender block, relative penalty and block of its counterpart)
NEW = {"s11a1p882": (1.882, "11", "0.1", "21"), "s21a0p05313": (0.05313, "21", "1", "11")}
OLD = {"0.1": 0.1, "1": 1.0}

mism, checked, checked_by = [], 0, Counter()
missing, not_in_rows, row_rules = Counter(), Counter(), Counter()


def fail(*what):
    mism.append(what)


def require(ok, *what):
    """Explicit check, kept under python -O."""
    if not ok:
        fail(*what)


def same(a, b):
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
    return a == b


def check(kind, where, expected, got):
    global checked
    checked += 1
    checked_by[kind] += 1
    if not same(expected, got):
        fail(kind, where, "expected", expected, "got", got)


CATEGORIES = {
    "summary_against_rows": (
        "accuracy", "binding", "correct", "delta_logp", "donor_follow", "fit_order", "folds", "mean_logp_correct",
        "no_message_modal", "no_message_predicted_labels", "other_present_rate", "paired_binding", "paired_mean",
        "paired_n_clusters", "paired_pair_accuracy", "paired_pair_logp", "paired_pairs", "paired_presence",
        "predicted_labels", "presence", "seen_pairs_threshold", "total"),
    "rows_within_run": ("same_items",),
    "summary_against_design_or_itself": (
        "batched_forwards_by_phase", "donor_fit_status", "fixed_penalty", "same_penalties_across_seeds",
        "seen_pairs_sender_block", "sender_blocks"),
    "structure_between_runs": ("structure_keys", "structure_list_length"),
    "rows_between_runs": ("row_identity", "row_identity_rows"),
    "values_between_runs": (
        "identity_controls", "identity_earlier_cells", "identity_mean_only", "identity_no_message",
        "penalty_count", "penalty_per_unit", "penalty_ratio_in_bounds", "site_audit", "splits", "summary_config",
        "summary_top_level"),
}


def by_category():
    """Comparison counts grouped by what is compared with what; an unlisted kind stops."""
    known = {k: c for c, kinds in CATEGORIES.items() for k in kinds}
    r = {}
    for kind, n in sorted(checked_by.items()):
        r.setdefault(known[kind], {})[kind] = n
    return r


def report_counts():
    for m in mism[:10]:
        print("MISMATCH", *m)
    print("mismatches", len(mism))
    for category, kinds in by_category().items():
        print("comparisons", category, sum(kinds.values()), kinds)
    print("could not compare, field missing in rows", sum(missing.values()), dict(missing))
    if mism:
        print("mismatch kinds", json.dumps(sorted({m[0] for m in mism})))


def recount(d, pr, alpha, blocks, seeds):
    """Recount one summary against its per-row file, then derive its cells."""
    n_before = len(mism)
    DONOR_CONDITIONS = ("intact", "deranged", "swapped", "single_change_first", "single_change_second")
    CONDITIONS = DONOR_CONDITIONS + ("no_message", "mean_only")
    CONTRASTS = ("deranged", "no_message")
    LABELS = "ABCD"
    ROW_ID = ("profile_id", "context", "sender_order", "object_index", "template", "question_template", "nouns")
    REGIMES = d["measured_regimes"]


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
        # phase name in the seed report -> key of the plan
        phases = {"preflight": "preflight", "receiver": "receiver_to_receiver", "matrix": "matrix"}
        check("batched_forwards_by_phase", (s["seed"],), {k: seed_plan[v] for k, v in phases.items()},
              s["batched_forwards_by_phase"])
        check("batched_forwards_by_phase", (s["seed"], "sum"), s["batched_forwards"],
              sum(s["batched_forwards_by_phase"].values()))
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
    if len(mism) > n_before:
        report_counts()
        sys.exit(1)

    # ---- read rows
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
            logits = r["label_logits"]
            row_rules["label_logits"] += 1
            if set(logits) != set(LABELS) or max(LABELS, key=logits.get) != r["predicted_label"]:
                fail("label_logits_argmax", key, "profile", r["profile_id"], "query", obj)
            else:
                top = max(logits.values())
                logp = logits[r["correct_label"]] - top - math.log(math.fsum(math.exp(v - top) for v in logits.values()))
                if not math.isclose(logp, r["logp_correct"], rel_tol=1e-6, abs_tol=1e-6):
                    fail("label_logits_logp", key, "profile", r["profile_id"], "query", obj)
            donor = r.get("donor_pair")
            position = r["sender_nouns"].index(r["nouns"][obj])
            row_rules["mention_position"] += 1
            if (r["sender_order"], obj) not in MENTION[("first", "second")[position]]:
                fail("mention_position", key, "profile", r["profile_id"], "query", obj)
            if cond == "swapped":
                row_rules["swapped_donor_pair"] += 1
                if donor != r["ordered_pair"][::-1]:
                    fail("swapped_donor_pair", key, "profile", r["profile_id"], "query", obj)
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
        # both orders pooled (make_cells18.py does not compare these)
        check_stats(where + ("pooled",), v, rows, base, donors)
        require([p["object_index"] for p in v["per_query"]] == [0, 1], "per_query", where)
        for p in v["per_query"]:
            check_stats(where + ("pooled", p["object_index"]), p,
                        {i: x for i, x in rows.items() if x[1] == p["object_index"]}, base, donors)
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
        where = (seed, "control", "no_message", "pooled")
        check("no_message_predicted_labels", where, nm["predicted_labels"], {l: labels[l] for l in LABELS})
        levels = [(("pooled",), nm, carrier)]
        for o in ORDERS:
            levels.append(((o,), nm["by_sender_order"][o], {i: v for i, v in carrier.items() if v[0] == o}))
        for name, block, rows_ in list(levels):
            require([q["object_index"] for q in block["per_query"]] == [0, 1], "per_query_order", seed, name)
            for q in block["per_query"]:
                obj = q["object_index"]
                levels.append((name + (obj,), q, {i: v for i, v in rows_.items() if v[1] == obj}))
        for name, block, rows_ in levels:
            at = (seed, "control", "no_message") + name
            count = Counter(v[3] for v in rows_.values())
            modal = max(LABELS, key=lambda label: count[label])
            check("no_message_modal", at, block["modal_label"], modal)
            check("no_message_modal", at, block["modal_label_share"], count[modal] / len(rows_))
            check("no_message_modal", at, block["modal_label_tied"], sum(count[l] == count[modal] for l in LABELS) > 1)
            check("no_message_modal", at, block["label_A_share_at_least_0_75"], count["A"] / len(rows_) >= 0.75)
        for name, v in s["controls"].items():
            if not (isinstance(v, dict) and "by_sender_order" in v):
                continue
            where = (seed, "control", name)
            tail = (0, "seen_pairs") if name == "receiver_to_receiver" else (None, None)
            check_report(where, v, take((seed, None, None) + tail + (name,)), carrier, False)
        for c in s["cells"]:
            for reg, x in c["regimes"].items():
                cell = (seed, c["source"], c["sender_block"], c["receiver_block"], reg)
                # the rule of the module for a context holdout; the only regime accepted below
                for cond in CONDITIONS:
                    want = "out_of_sample" if cond == "swapped" or cond.startswith("single_change") else None
                    block = x["conditions"][cond]
                    check("donor_fit_status", cell + (cond,), want, block.get("donor_fit_status"))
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
                    selected = str(alphas.pop())
                    if selected in x["intact_by_alpha"]:
                        before = checked
                        check_report(cell + ("intact_by_alpha", selected), x["intact_by_alpha"][selected],
                                     rows["intact"], rows["no_message"], True)
                        curve_checked.update(comparisons=checked - before, entries=1)
                    else:
                        fail("intact_by_alpha", cell, "no entry at the selected alpha", selected)
                for k in CONTRASTS:
                    # both orders pooled (make_cells18.py does not compare these)
                    name = "intact_minus_" + k
                    p, every = x["paired"][name], list(rows["intact"])
                    if not all(i in rows[k] for i in every):
                        fail("paired", cell, name, "items differ")
                        continue
                    check_paired(cell + ("pooled", name), p, rows["intact"], rows[k], every, False)
                    require([q["object_index"] for q in p["per_query"]] == [0, 1], "per_query_order", cell, name)
                    for q in p["per_query"]:
                        sub = [i for i in every if rows["intact"][i][1] == q["object_index"]]
                        check_paired(cell + ("pooled", name, q["object_index"]), q, rows["intact"], rows[k], sub, True)
                for o in ORDERS:
                    in_order = [i for i, v in rows["intact"].items() if v[0] == o]
                    for k in CONTRASTS:
                        name = "intact_minus_" + k
                        p = x["paired"]["by_sender_order"][o][name]
                        if not all(i in rows[k] for i in in_order):
                            fail("paired", cell, o, name, "items differ")
                            continue
                        check_paired(cell + (o, name), p, rows["intact"], rows[k], in_order, False)
                        require([q["object_index"] for q in p["per_query"]] == [0, 1],
                                "per_query_order", cell, o, name)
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


    if mism or not checked:
        report_counts()
        sys.exit(1)

    # ---- the fixed design of the run
    penalty = str(alpha)
    require(d["game_alpha_grid"] == [alpha] and d["config"]["game_alphas"] == [alpha],
            "fixed_penalty", penalty, "grid", d["game_alpha_grid"])
    require(REGIMES == ["held_out_templates"], "regimes_measured", penalty, REGIMES)
    require(d["config"]["seeds"] == seeds, "seed_list", penalty)
    require([str(b) for b in d["sender_blocks"]] == blocks and d["receiver_blocks"] == [0], "blocks", penalty)
    maps, edge = {}, Counter()
    for s in d["per_seed"]:
        for c in s["cells"]:
            for reg, x in c["regimes"].items():
                for sel in x["selections"]:
                    where = (s["seed"], c["source"], c["sender_block"], reg, sel["fold"])
                    check("fixed_penalty", where, alpha, sel["game"]["alpha"])
                    edge.update(fits=1, grid_edge=int(sel["game"]["grid_edge"]))
                    key = (c["source"], c["sender_block"], reg, sel["fold"])
                    check("same_penalties_across_seeds", where, maps.setdefault(key, sel["penalties"]), sel["penalties"])
    if mism:
        report_counts()
        sys.exit(1)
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
        not_in_rows["intact_by_alpha query block"] -= 4 * curve_checked["entries"]
    if len(cells) != len(SOURCES) * len(blocks):
        fail("cells", penalty, len(cells))
        report_counts()
        sys.exit(1)
    return {"controls": controls, "cells": cells, "rows": n_rows, "fits": dict(edge),
            "curve_recounted": dict(curve_checked)}


def leaves(a, b, kind, where):
    """Compare two JSON trees value by value; bootstrap fields are not compared."""
    if isinstance(a, dict) or isinstance(b, dict):
        skip = ("bootstrap_ci95", "defined_bootstrap_draws")
        if not (isinstance(a, dict) and isinstance(b, dict)) or set(a) != set(b):
            check(kind, where + ("keys",), sorted(map(str, a)), sorted(map(str, b)))
            return
        for k in sorted(a):
            if k not in skip:
                leaves(a[k], b[k], kind, where + (k,))
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            leaves(x, y, kind, where + (i,))
    else:
        check(kind, where, a, b)


def span(v):
    v = list(v)
    return [min(v), max(v)]


def summarise(e):
    seeds = sorted(e["per_seed"])
    conds = sorted(e["per_seed"][seeds[0]])
    at = lambda sd, c, o, q: e["per_seed"][sd][c][o][q]
    r = {f: {c: {o: [span((at(s, c, o, q)["correct"][0] if f == "correct" else at(s, c, o, q)[f])
                          for s in seeds) for q in (0, 1)] for o in ORDERS} for c in conds}
         for f in ("correct", "binding", "presence")}
    r["correct_by_mention"] = {c: {m: span(at(s, c, o, q)["correct"][0] for s in seeds for o, q in cells_)
                                   for m, cells_ in MENTION.items()} for c in conds}
    diff = lambda s, o, q: at(s, "intact", o, q)["correct"][0] - at(s, "swapped", o, q)["correct"][0]
    contrast = {
        "per_seed": {s: {o: {"per_query": [diff(s, o, 0), diff(s, o, 1)],
                             "both_queries": diff(s, o, 0) + diff(s, o, 1)} for o in ORDERS} for s in seeds},
        "range": {o: [span(diff(s, o, q) for s in seeds) for q in (0, 1)] for o in ORDERS},
        "both_queries_range": {o: span(diff(s, o, 0) + diff(s, o, 1) for s in seeds) for o in ORDERS},
        "range_by_mention": {m: span(diff(s, o, q) for s in seeds for o, q in cells_)
                             for m, cells_ in MENTION.items()},
        "positive_entries": sum(diff(s, o, q) > 0 for s in seeds for o in ORDERS for q in (0, 1)),
        "entries": len(seeds) * 4}
    gap = [at(s, "intact", o, q)["correct"][0] - at(s, "deranged", o, q)["correct"][0]
           for s in seeds for o in ORDERS for q in (0, 1)]
    deranged = {"range_all_entries": span(gap), "positive_entries": sum(v > 0 for v in gap), "entries": len(gap)}
    return r, contrast, deranged


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stop():
    if mism:
        report_counts()
        sys.exit(1)


def load(path):
    with open(path) as f:
        return json.load(f)


def structure(a, b, alphas, where):
    """Same keys and list lengths at every node; values are not compared here."""
    global checked
    if isinstance(a, dict) or isinstance(b, dict):
        if not (isinstance(a, dict) and isinstance(b, dict)):
            fail("structure", where, "a section is not an object in both summaries")
            return
        norm = lambda d, alpha: {("<alpha>" if k == str(alpha) else k): v for k, v in d.items()}
        x, y = norm(a, alphas[0]), norm(b, alphas[1])
        checked += 1
        checked_by["structure_keys"] += 1
        if set(x) != set(y):
            fail("structure", where, "missing keys", sorted(set(y) - set(x)), "unknown keys", sorted(set(x) - set(y)))
        for k in sorted(set(x) & set(y)):
            if not (k == "sender_blocks" and where in ((), ("config",))):
                structure(x[k], y[k], alphas, where + (k,))
    elif isinstance(a, list) or isinstance(b, list):
        if not (isinstance(a, list) and isinstance(b, list)) or len(a) != len(b):
            fail("structure", where, "list length or type differs")
            return
        checked += 1
        checked_by["structure_list_length"] += 1
        for i, (x, y) in enumerate(zip(a, b)):
            structure(x, y, alphas, where + (i,))


def by_cell(seed_entry):
    return {(c["source"], str(c["sender_block"]), c["receiver_block"]): c for c in seed_entry["cells"]}


def compare_summaries(d, ref, alpha, ref_alpha, block):
    """Structure and run-invariant values of a new summary against an earlier one."""
    alphas = (alpha, ref_alpha)
    slim = lambda s: {k: v for k, v in s.items() if k != "per_seed"}
    structure(slim(d), slim(ref), alphas, ())
    require("per_seed" in d and len(d["per_seed"]) == len(ref["per_seed"]), "structure", "per_seed")
    stop()
    for s, r in zip(d["per_seed"], ref["per_seed"]):
        sd = s.get("seed")
        structure({k: v for k, v in s.items() if k != "cells"}, {k: v for k, v in r.items() if k != "cells"},
                  alphas, ("per_seed", sd))
        require("cells" in s, "structure", ("per_seed", sd), "missing keys", ["cells"])
        stop()
        mine, theirs = by_cell(s), by_cell(r)
        want = {k for k in theirs if k[1] == block}
        require(set(mine) == want and len(s["cells"]) == len(want), "structure", ("per_seed", sd), "cells")
        stop()
        for k in sorted(want):
            structure(mine[k], theirs[k], alphas, ("per_seed", sd) + k)
    stop()
    design = ("batched_forwards", "config", "game_alpha_grid", "per_seed", "planned_forwards", "sender_blocks",
              "seen_pairs_two_slot_sender_block")
    # the module sets this field to the first sender block of the run
    check("seen_pairs_sender_block", (), int(block), d["seen_pairs_two_slot_sender_block"])
    check("sender_blocks", (), [int(block)], d["sender_blocks"])
    check("sender_blocks", ("config",), [int(block)], d["config"]["sender_blocks"])
    for k in sorted(set(d) - set(design)):
        check("summary_top_level", (k,), ref[k], d[k])
    for k in sorted(set(d["config"]) - {"sender_blocks", "game_alphas", "rows_out", "out"}):
        check("summary_config", (k,), ref["config"][k], d["config"][k])
    for s, r in zip(d["per_seed"], ref["per_seed"]):
        sd = s["seed"]
        check("splits", (sd,), r["splits"], s["splits"])
        check("site_audit", (sd,), r["site_audit"], s["site_audit"])
        leaves(r["controls"], s["controls"], "identity_controls", (sd,))
        mine, theirs = by_cell(s), by_cell(r)
        for k in sorted(mine):
            for reg, x in mine[k]["regimes"].items():
                for cond in ("no_message", "mean_only"):
                    leaves(theirs[k]["regimes"][reg]["conditions"][cond], x["conditions"][cond],
                           "identity_" + cond, (sd,) + k + (cond,))
    stop()


ROW_KEY = ("seed", "source", "sender_block", "receiver_block", "regime", "condition", "profile_id", "context",
           "sender_order", "object_index", "template", "question_template", "nouns")


def row_table(path, block):
    """Rows of one sender block and of no sender block, keyed by item."""
    table = {}
    with gzip.open(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            if r.get("sender_block") is not None and str(r["sender_block"]) != block:
                continue
            key = json.dumps([r.get(n) for n in ROW_KEY])
            if r.get("source") is not None:
                for n in SCORES:
                    del r[n]
            require(key not in table, "duplicate_row_key", os.path.basename(path), key)
            table[key] = hashlib.sha256(json.dumps(r, sort_keys=True).encode()).digest()
    return table


def compare_rows(mine, path, block, name, ref_name):
    global checked
    theirs = row_table(path, block)
    require(set(mine) == set(theirs), "row_identity", name, ref_name, "rows only in one run",
            len(set(mine) ^ set(theirs)))
    different = 0
    for k, v in mine.items():
        if k in theirs:
            checked += 1
            checked_by["row_identity"] += 1
            different += theirs[k] != v
    require(not different, "row_identity", name, ref_name, "rows that differ", different)


def main():
    global checked
    if len(sys.argv) != 11:
        sys.exit("expected 10 arguments, see the usage in the docstring")
    cells_path = sys.argv[1]
    paths = {"s11a1p882": sys.argv[2:4], "s21a0p05313": sys.argv[4:6], "0.1": sys.argv[6:8], "1": sys.argv[8:10]}
    out = sys.argv[10]
    if os.path.exists(out):
        sys.exit("refusing to overwrite an existing output file: " + os.path.basename(out))
    committed = load(cells_path)
    hashes = {name: (sha(ps), sha(pr)) for name, (ps, pr) in paths.items()}
    for p in OLD:
        source = committed["sources"][p]
        require(hashes[p] == (source["sha256"], source["rows_sha256"]), "earlier_input_sha256", p,
                "differs from the earlier cells file")
    stop()
    summaries = {name: load(ps) for name, (ps, pr) in paths.items()}
    for name in summaries:
        require(summaries[name].get("code_sha256") == committed["sources"]["0.1"]["code_sha256"],
                "code_sha256", name, "differs from the earlier runs")
    stop()
    for name, (alpha, block, ref, _) in NEW.items():
        # structure and values against both earlier runs
        for p, ref_alpha in OLD.items():
            compare_summaries(summaries[name], summaries[p], alpha, ref_alpha, block)

    runs = {}
    for name in ("0.1", "1"):
        runs[name] = recount(summaries[name], paths[name][1], OLD[name], ["11", "21"], [0, 1, 2])
    for name, (alpha, block, _, _) in NEW.items():
        runs[name] = recount(summaries[name], paths[name][1], alpha, [block], [0, 1, 2])
    for run in runs.values():
        for e in run["cells"].values():
            e["seed_range"], e["intact_minus_swapped"], e["intact_minus_deranged"] = summarise(e)

    # ---- the earlier runs reproduce their committed cells
    for p in OLD:
        mine = json.loads(json.dumps({k: runs[p][k] for k in ("cells", "controls", "fits")}))
        theirs = {k: committed["runs"][p][k] for k in ("cells", "controls", "fits")}
        leaves(theirs, mine, "identity_earlier_cells", (p,))
    stop()

    # ---- items, folds, donors, row by row
    for name, (alpha, block, _, _) in NEW.items():
        mine = row_table(paths[name][1], block)
        check("row_identity_rows", (name,), runs[name]["rows"], len(mine))
        for p in OLD:
            compare_rows(mine, paths[p][1], block, name, p)
    stop()

    # ---- penalties
    def penalties(name, block, source):
        e = runs[name]["cells"]["%s|S%s|R0|held_out_templates" % (source, block)]
        return {sd: {f["fold"]: f["penalties"] for f in sels} for sd, sels in e["selections"].items()}

    for name, (alpha, block, _, _) in NEW.items():
        for source in SOURCES:
            mine = penalties(name, block, source)
            for p, old in OLD.items():
                theirs = penalties(p, block, source)
                for sd in mine:
                    for fold in mine[sd]:
                        check("penalty_count", (name, p, source, sd, fold), len(theirs[sd][fold]), len(mine[sd][fold]))
                        for k, (x, y) in enumerate(zip(theirs[sd][fold], mine[sd][fold])):
                            check("penalty_per_unit", (name, p, source, sd, fold, k), alpha * x / old, y)
    stop()
    folds = sorted(penalties("0.1", "11", END)["0"])
    unit = {(p, b, f): penalties(p, b, END)["0"][f][0] / OLD[p] for p in OLD for b in ("11", "21") for f in folds}
    u = [unit["0.1", "21", f] / unit["0.1", "11", f] for f in folds]
    bounds = [min(u) / max(u), max(u) / min(u)]
    absolute = {}
    for name, (alpha, block, ref, ref_block) in NEW.items():
        new, old = penalties(name, block, END), penalties(ref, ref_block, END)
        by_seed = []
        for sd in sorted(new):
            for f in folds:
                ratio = new[sd][f][0] / old[sd][f][0]
                checked += 1
                checked_by["penalty_ratio_in_bounds"] += 1
                require(bounds[0] <= ratio <= bounds[1], "penalty_ratio_in_bounds", name, sd, f, ratio, bounds)
                by_seed.append(ratio)
        absolute[name] = {
            "relative_penalty": alpha, "sender_block": int(block),
            "counterpart_relative_penalty": OLD[ref], "counterpart_sender_block": int(ref_block),
            "absolute_by_fold": [new["0"][f][0] for f in folds],
            "counterpart_absolute_by_fold": [old["0"][f][0] for f in folds],
            "ratio_by_fold": [new["0"][f][0] / old["0"][f][0] for f in folds],
            "ratio_range": span(by_seed)}
    stop()

    # ---- absolute penalty of every source over its counterpart, one value per penalty of a fold
    ratios = {}
    for name, (alpha, block, ref, ref_block) in NEW.items():
        ratios[name] = {}
        for source in SOURCES:
            new, old = penalties(name, block, source), penalties(ref, ref_block, source)
            by_seed = {sd: [[x / y for x, y in zip(new[sd][f], old[sd][f])] for f in folds] for sd in sorted(new)}
            ratios[name][source] = {
                "ratio_by_fold": by_seed["0"],
                "ratio_range": span(v for folds_ in by_seed.values() for fold in folds_ for v in fold)}

    # ---- the comparison of the note
    def table(name, block, source):
        e = runs[name]["cells"]["%s|S%s|R0|held_out_templates" % (source, block)]
        seeds = sorted(e["per_seed"])
        contrast = e["intact_minus_swapped"]

        def values(v):
            return {"per_seed": v, "range": span(v)}

        r = {}
        for o in ORDERS:
            r[o] = {}
            for q in (0, 1):
                cell = {"intact_minus_swapped": values([contrast["per_seed"][s][o]["per_query"][q] for s in seeds])}
                for cond in ("intact", "swapped", "deranged"):
                    cell[cond] = values([e["per_seed"][s][cond][o][q]["correct"][0] for s in seeds])
                for field in ("binding", "presence"):
                    cell["intact_" + field] = values([e["per_seed"][s]["intact"][o][q][field] for s in seeds])
                r[o]["q%d" % q] = cell
            r[o]["intact_minus_swapped_both_queries"] = values(
                [contrast["per_seed"][s][o]["both_queries"] for s in seeds])
        r["positive_entries"] = [contrast["positive_entries"], contrast["entries"]]
        return r

    def tables(name, block):
        return {source: table(name, block, source) for source in SOURCES}

    matched = {}
    for name, (alpha, block, ref, ref_block) in NEW.items():
        key = "block%s_at_%s_vs_block%s_at_%s" % (block, alpha, ref_block, ref)
        matched[key] = {}
        for source in (END,):  # the pairs are matched on the End penalty only
            new, old = table(name, block, source), table(ref, ref_block, source)
            matched[key][source] = {
                o: {part: {m: {"new": new[o][part][m], "counterpart": old[o][part][m]} for m in new[o][part]}
                    if part.startswith("q") else {"new": new[o][part], "counterpart": old[o][part]}
                    for part in new[o]} for o in ORDERS}
    by_block = {}
    for block in ("11", "21"):
        by_block[block] = {p: tables(p, block) for p in OLD}
        for name, (alpha, b, _, _) in NEW.items():
            if b == block:
                by_block[block][str(alpha)] = tables(name, block)

    inputs = {os.path.basename(cells_path): sha(cells_path)}
    for name, (ps, pr) in paths.items():
        inputs[os.path.basename(ps)], inputs[os.path.basename(pr)] = hashes[name]
    require(len(inputs) == 9, "inputs", "two inputs have the same base name")
    stop()
    result = {
        "note": "comparison_at_matched_absolute_penalty.<pair>.delimiter_token.<sender order>: a new run beside the "
                "earlier cell at about the same absolute End penalty. The other sources are not matched (see "
                "absolute_penalty_ratio_by_source.<run>.<source>) and are not in that table. by_block_and_penalty.<block>.<relative penalty>."
                "<source>.<sender order>.<query>: one block at three relative penalties. Counts are out of 480, "
                "per_seed is ordered by seeds 0 to 2 (which share source states, outer folds and maps and are not "
                "replications). runs.<name>.cells are the full cells "
                "of the new runs; those of the earlier runs are in the earlier cells file. Every game grid has one "
                "value, so selections.game.grid_edge is true by construction.",
        "comparison_at_matched_absolute_penalty": matched,
        "by_block_and_penalty": by_block,
        "absolute_penalty_ratio_by_source": ratios,
        "end_absolute_penalty": {"pairs": absolute, "ratio_bounds": bounds,
                                 "per_unit_block21_over_block11_by_fold": u},
        "runs": {name: {"controls": runs[name]["controls"], "cells": runs[name]["cells"], "fits": runs[name]["fits"],
                        "measured_regimes": summaries[name]["measured_regimes"]} for name in NEW},
        "sources": {name: {"file": os.path.basename(ps), "rows_file": os.path.basename(pr),
                           "rows": runs[name]["rows"], "code_sha256": summaries[name]["code_sha256"],
                           "batched_forwards": summaries[name]["batched_forwards"],
                           "planned_forwards": summaries[name]["planned_forwards"]["total"],
                           "complete": summaries[name]["complete"],
                           "intact_by_alpha_recounted": runs[name]["curve_recounted"]}
                    for name, (ps, pr) in paths.items()},
        "inputs_sha256": inputs,
        "script_sha256": sha(os.path.abspath(__file__)),
        "recount": {"rows_read": sum(r["rows"] for r in runs.values()), "mismatch": len(mism),
                    "comparisons_by_category": by_category(), "rows_checked": dict(row_rules),
                    "missing_field": dict(missing), "not_recounted": dict(not_in_rows)},
    }
    with open(out, "x") as f:
        json.dump(result, f, indent=1, sort_keys=True)
    report_counts()
    print("rows read", result["recount"]["rows_read"], {n: r["rows"] for n, r in runs.items()})
    for name, a in absolute.items():
        print(name, "penalty ratio by fold", [round(x, 4) for x in a["ratio_by_fold"]], "bounds",
              [round(x, 4) for x in bounds])
        for source, e in ratios[name].items():
            print("   ", source, "ratio range", [round(x, 4) for x in e["ratio_range"]])


if __name__ == "__main__":
    main()
