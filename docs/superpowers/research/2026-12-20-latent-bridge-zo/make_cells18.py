# ruff: noqa  (one-off derivation script, kept verbatim for traceability)
"""Derive cells from the two compose_bridge runs at a fixed game penalty.

Two runs of the same code, held_out_templates only, each with a one-value
game grid: relative penalty 0.1 and relative penalty 1. One output file,
with the penalty as the first key.

Recounted from each per-row file, with the checks of make_cells15.py (any
difference stops the script): correct, total, accuracy, presence, binding,
other_present_rate, donor_follow, predicted_labels, mean_logp_correct and
delta_logp_vs_no_message of every source, sender block, condition, sender
order, query and seed, and of the controls; per colour pair and mean paired
differences; binding and presence point contrasts; intact_by_alpha at the
one grid value. The intact minus swapped count and every seed range of the
output are computed from those recounted counts, as are the intact minus
deranged ranges and the between-cell comparisons (between_cells).

Checked on every row (counted apart, in rows_checked):
- the position of the queried object in the sender sentence, read from
  sender_nouns, is the one the MENTION table gives for the sender order
  and query;
- the swapped donor pair of a row is its ordered pair reversed.

Checked against cells-compose-full4.json (the run that selected the penalty
by inner accuracy):
- code_sha256 is the same;
- a cell and seed whose four full4 folds all selected the penalty of a
  fixed run has the same counts in every condition. End at block 21 (0.1)
  and End at block 11 (1) must be among them;
- no_message, mean_only and the controls are the same in both runs;
- the End intact counts of both runs equal the full4 intact_by_alpha entry
  at that penalty, at both blocks;
- the absolute End penalty of each fold equals the relative penalty times
  the per-unit penalty of full4 for that block and fold.

NOT recounted, copied from the summary: bootstrap intervals and everything
in selections (inner games write no rows).

Usage: make_cells18.py <full4 cells json> <summary a0.1> <rows a0.1>
                       <summary a1> <rows a1> <out json> [--expect-cells N]
       make_cells18.py --self-test <full4 cells json> <summary a0.1>
                       <rows a0.1> <summary a1> <rows a1>
The output file must not exist. --expect-cells is the number of cells of
one run. The self-test runs the derivation once unchanged (must exit 0),
then once per injected fault on a temporary copy (must exit 1, with
the targeted kind among the mismatches, no kind of another check and
no output file).
"""
import gzip, hashlib, json, math, os, statistics, subprocess, sys, tempfile
from collections import Counter

PENALTIES = ("0.1", "1")
BLOCKS = ("11", "21")
END = "delimiter_token"
REPEATED = {"0.1": "21", "1": "11"}  # End cells that full4 already ran
ORDERS = ("forward", "reversed")
# (sender order, object index) by the position of the queried object
MENTION = {"first": (("forward", 0), ("reversed", 1)), "second": (("forward", 1), ("reversed", 0))}


def change_row(src, dst, condition, change):
    """Change one End row of a condition."""
    done = False
    with gzip.open(src, "rt") as f, gzip.open(dst, "wt", compresslevel=1) as g:
        for line in f:
            if not done:
                r = json.loads(line)
                if r["condition"] == condition and r.get("source") == END:
                    change(r)
                    line, done = json.dumps(r) + "\n", True
            g.write(line)
    if not done:
        sys.exit("self-test FAILED: no row to change for " + condition)


def flip(r):
    """Change the predicted label and the correctness together."""
    label = r["correct_label"]
    if r["correct"]:
        label = next(x for x in "ABCD" if x != label)
    r["predicted_label"], r["correct"] = label, not r["correct"]


def reverse_sender_nouns(r):
    r["sender_nouns"] = r["sender_nouns"][::-1]


def other_donor_colour(r):
    """Change the donor colour of the object that is not queried."""
    other = 1 - r["object_index"]
    r["donor_pair"][other] = next(c for c in r["candidates"] if c not in r["ordered_pair"])


def alter_json(src, dst, change):
    with open(src) as f:
        d = json.load(f)
    change(d)
    with open(dst, "w") as f:
        json.dump(d, f)


def self_test(full4, s01, r01, s1, r1):
    base = [full4, s01, r01, s1, r1]

    def bump_swapped(d):
        d["cells"][END + "|S21|R0|held_out_templates"]["per_seed"]["0"]["swapped"]["forward"][0]["correct"][0] += 1

    def bump_new_curve(d):
        d["cells"][END + "|S11|R0|held_out_templates"]["intact_by_alpha"]["1"]["0.1"]["reversed"][1]["correct"][0] += 1

    def other_alpha(d):
        d["per_seed"][0]["cells"][0]["regimes"]["held_out_templates"]["selections"][0]["game"]["alpha"] = 0.1

    # one changed row also changes the quantities derived from it: "correct" must
    # be reported, and nothing outside the recount of rows
    from_rows = {"correct", "accuracy", "binding", "presence", "other_present_rate", "predicted_labels",
                 "donor_follow", "mean_logp_correct", "delta_logp", "paired_mean", "paired_pair_accuracy",
                 "paired_binding", "paired_presence"}
    faults = [
        ("intact row changed in the 0.1 rows", 2, lambda a, b: change_row(a, b, "intact", flip),
         {"correct"}, from_rows),
        ("swapped row changed in the 1 rows", 4, lambda a, b: change_row(a, b, "swapped", flip),
         {"correct"}, from_rows),
        ("full4 swapped count of a repeated cell", 0,
         lambda a, b: alter_json(a, b, bump_swapped), {"identity_full4_per_seed"}, {"identity_full4_per_seed"}),
        ("full4 curve count of a new cell", 0,
         lambda a, b: alter_json(a, b, bump_new_curve), {"identity_full4_curve"}, {"identity_full4_curve"}),
        ("one fit of the 1 summary at another penalty", 3,
         lambda a, b: alter_json(a, b, other_alpha), {"fixed_penalty"}, {"fixed_penalty"}),
        ("sender nouns of one 0.1 row reversed", 2,
         lambda a, b: change_row(a, b, "intact", reverse_sender_nouns),
         {"mention_position"}, {"mention_position"}),
        ("swapped donor of one 1 row not the reversed pair", 4,
         lambda a, b: change_row(a, b, "swapped", other_donor_colour),
         {"swapped_donor_pair"}, {"swapped_donor_pair"}),
    ]
    all_ok = True
    with tempfile.TemporaryDirectory() as tmp:
        def run(args, name):
            out = os.path.join(tmp, name)
            p = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), *args, out],
                               capture_output=True, text=True)
            return p, os.path.exists(out)

        p, wrote = run(base, "good.json")
        ok = p.returncode == 0 and wrote
        all_ok &= ok
        print("unchanged inputs: exit", p.returncode, "ok" if ok else "FAILED")
        for n, (name, index, inject, required, allowed) in enumerate(faults):
            args = list(base)
            args[index] = os.path.join(tmp, "fault%d-%s" % (n, os.path.basename(base[index])))
            inject(base[index], args[index])
            p, wrote = run(args, "out%d.json" % n)
            found = [l for l in p.stdout.splitlines() if l.startswith("mismatch kinds ")]
            got = set(json.loads(found[0][len("mismatch kinds "):])) if found else set()
            ok = p.returncode == 1 and required <= got <= allowed and not wrote
            all_ok &= ok
            print("fault %d, %s: exit %d, kinds %s, required %s, %s"
                  % (n + 1, name, p.returncode, sorted(got), sorted(required), "detected" if ok else "FAILED"))
            if not ok:
                print(p.stdout[-3000:] + p.stderr[-2000:])
    print("self-test", "passed" if all_ok else "FAILED")
    sys.exit(0 if all_ok else 1)


if sys.argv[1:2] == ["--self-test"]:
    self_test(*sys.argv[2:])

full4_path, ps01, pr01, ps1, pr1, out = sys.argv[1:7]
extra = sys.argv[7:]
if extra and (len(extra) != 2 or extra[0] != "--expect-cells"):
    sys.exit("unknown arguments: %s" % " ".join(extra))
expect_cells = int(extra[1]) if extra else None
if os.path.exists(out):
    sys.exit("refusing to overwrite an existing output file: " + os.path.basename(out))
with open(full4_path) as f:
    full4 = json.load(f)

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


def report_counts():
    for m in mism[:10]:
        print("MISMATCH", *m)
    print("comparisons", checked, "mismatches", len(mism))
    print("comparisons by kind", dict(sorted(checked_by.items())))
    print("could not compare, field missing in rows", sum(missing.values()), dict(missing))
    if mism:
        print("mismatch kinds", json.dumps(sorted({m[0] for m in mism})))


def recount(ps, pr, penalty):
    """Recount one run against its per-row file, then derive its cells."""
    with open(ps) as f:
        d = json.load(f)
    n_before = len(mism)
    SOURCES = ("two_slot", "delimiter_token", "second_colour_token", "two_slot_positional")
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


    if mism or not checked:
        report_counts()
        sys.exit(1)

    # ---- the fixed design of these two runs
    alpha = float(penalty)
    require(d["game_alpha_grid"] == [alpha] and d["config"]["game_alphas"] == [alpha],
            "fixed_penalty", penalty, "grid", d["game_alpha_grid"])
    require(REGIMES == ["held_out_templates"], "regimes_measured", penalty, REGIMES)
    require(d["config"]["seeds"] == [0, 1, 2], "seed_list", penalty)
    require([str(b) for b in d["sender_blocks"]] == list(BLOCKS) and d["receiver_blocks"] == [0], "blocks", penalty)
    require(d["code_sha256"] == full4["source"]["code_sha256"], "code_sha256", penalty, "differs from full4")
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
    if expect_cells is not None and len(cells) != expect_cells:
        fail("cells", penalty, len(cells), "expected", expect_cells)
        report_counts()
        sys.exit(1)
    return {"d": d, "controls": controls, "cells": cells, "rows": n_rows, "fits": dict(edge),
            "curve_recounted": dict(curve_checked)}


runs = {"0.1": recount(ps01, pr01, "0.1"), "1": recount(ps1, pr1, "1")}
recount_comparisons = checked

# ---- identity with full4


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


identical_cells = {p: [] for p in PENALTIES}
for p in PENALTIES:
    run = runs[p]
    # seen_pairs is not measured here, so its threshold flags are None and are left out
    unmeasured = "seen_pairs_two_slot_at_least_0_80"
    drop = lambda c: {sd: {k: v for k, v in x.items() if k != unmeasured} for sd, x in c.items()}
    require(all(x[unmeasured] is None for x in run["controls"].values()), "unmeasured_flag", p)
    leaves(drop({sd: full4["controls"][sd] for sd in run["controls"]}), drop(run["controls"]),
           "identity_full4_controls", (p,))
    for k, e in run["cells"].items():
        ref = full4["cells"][k]
        source, block = k.split("|")[0], k.split("|")[1][1:]
        for sd in e["per_seed"]:
            for cond in ("no_message", "mean_only"):
                for name in ("per_seed", "per_seed_sender_order", "predicted_labels"):
                    leaves(ref[name][sd][cond], e[name][sd][cond], "identity_full4_floor", (p, k, sd, cond, name))
            selected = {str(f["game"]["alpha"]) for f in ref["selections"][sd]}
            if selected == {str(float(p))}:
                identical_cells[p].append([k, sd])
                for name in ("per_seed", "per_seed_sender_order", "delta_logp_vs_no_message",
                             "predicted_labels", "paired", "paired_per_query"):
                    leaves(ref[name][sd], e[name][sd], "identity_full4_" + name, (p, k, sd))
                leaves([f["penalties"] for f in ref["selections"][sd]],
                       [f["penalties"] for f in e["selections"][sd]], "identity_full4_penalties", (p, k, sd))
            elif source == END and block == REPEATED[p]:
                fail("identity_full4_selection", p, k, sd, "full4 selected", sorted(selected))
            if source == END:
                curve = ref["intact_by_alpha"][sd][str(float(p))]
                for o in ORDERS:
                    for q in (0, 1):
                        for field, value in curve[o][q].items():
                            now = e["per_seed"][sd]["intact"][o][q]
                            if field == "mean_logp_correct":
                                value_now = e["intact_by_alpha"][sd][str(float(p))][o][q][field]
                            else:
                                value_now = now[field]
                            leaves(value, value_now, "identity_full4_curve", (p, k, sd, o, q, field))
    for sd in ("0", "1", "2"):
        require([END + "|S%s|R0|held_out_templates" % REPEATED[p], sd] in identical_cells[p],
                "identity_full4_selection", p, "repeated End cell not compared, seed", sd)

# ---- absolute End penalties: relative penalty times the per-unit penalty of full4
unit = {}
for b in BLOCKS:
    for sel in full4["cells"][END + "|S%s|R0|held_out_templates" % b]["selections"]["0"]:
        unit[b, sel["fold"]] = sel["penalties"][0] / sel["game"]["alpha"]
absolute = {}
for p in PENALTIES:
    for b in BLOCKS:
        e = runs[p]["cells"][END + "|S%s|R0|held_out_templates" % b]
        for sd, sels in e["selections"].items():
            for sel in sels:
                check("absolute_penalty", (p, b, sd, sel["fold"]), float(p) * unit[b, sel["fold"]],
                      sel["penalties"][0])
        absolute.setdefault(p, {})[b] = [round(f["penalties"][0], 4) for f in e["selections"]["0"]]
ratios = [unit["21", i] / unit["11", i] for i in range(4)]

if mism:
    report_counts()
    sys.exit(1)

# ---- contrasts and seed ranges, from the recounted counts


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


result = {"full4_cells": {"file": os.path.basename(full4_path), "sha256": sha(full4_path)},
          "runs": {}, "sources": {},
          "end_absolute_penalty_by_fold": absolute,
          "end_absolute_penalty_ratio_block21_over_block11_by_fold": [round(x, 2) for x in ratios],
          "identity_with_full4": {"cells_and_seeds_identical_in_all_conditions": identical_cells,
                                  "comparisons": {k: v for k, v in sorted(checked_by.items())
                                                  if k.startswith("identity_full4")}},
          "note": "runs.<relative penalty>.cells.<source|S<block>|R<block>|<regime>>. Query lists are "
                  "indexed by object_index. correct = [count, total] in per_seed, a count in seed_range. "
                  "intact_minus_swapped = correct answers with the intact donor minus with the swapped donor, "
                  "same rows. Mention 'second' = (forward, query 1) and (reversed, query 0). Ranges are over "
                  "seeds 0 to 2, which share source states, outer folds and maps and are not replications. "
                  "Every game grid has one value, so selections.game.grid_edge is true by construction."}
for p, (ps, pr) in (("0.1", (ps01, pr01)), ("1", (ps1, pr1))):
    run = runs[p]
    d = run["d"]
    result["sources"][p] = {"file": os.path.basename(ps), "sha256": sha(ps), "rows_file": os.path.basename(pr),
                            "rows_sha256": sha(pr), "rows": run["rows"], "batched_forwards": d["batched_forwards"],
                            "planned_forwards": d["planned_forwards"]["total"], "complete": d["complete"],
                            "code_sha256": d["code_sha256"], "intact_by_alpha_recounted": run["curve_recounted"]}
    for e in run["cells"].values():
        e["seed_range"], e["intact_minus_swapped"], e["intact_minus_deranged"] = summarise(e)
    result["runs"][p] = {"controls": run["controls"], "cells": run["cells"], "fits": run["fits"],
                         "measured_regimes": d["measured_regimes"]}


def compared(pairs):
    """Differences of recounted contrasts between two cells."""
    v = [a - b for a, b in pairs]
    return {"values": v, "range": span(v), "positive": sum(x > 0 for x in v), "comparisons": len(v)}


def contrast(p, b, seed, order):
    return result["runs"][p]["cells"][END + "|S%s|R0|held_out_templates" % b]["intact_minus_swapped"][
        "per_seed"][seed][order]


at_seed_order = [(s, o) for s in ("0", "1", "2") for o in ORDERS]
result["between_cells"] = {
    "note": "End contrast (intact minus swapped) of one cell minus another, same seed and order. "
            "values are ordered by seed, then sender order, then query.",
    "penalty_0.1_minus_1_both_queries": {
        b: compared((contrast("0.1", b, s, o)["both_queries"], contrast("1", b, s, o)["both_queries"])
                    for s, o in at_seed_order) for b in BLOCKS},
    "block_21_minus_11_at_0.1_both_queries":
        compared((contrast("0.1", "21", s, o)["both_queries"], contrast("0.1", "11", s, o)["both_queries"])
                 for s, o in at_seed_order),
    "block_21_minus_11_at_0.1_per_query":
        compared((contrast("0.1", "21", s, o)["per_query"][q], contrast("0.1", "11", s, o)["per_query"][q])
                 for s, o in at_seed_order for q in (0, 1))}
result["end_absolute_penalty_ratio_block21_at_0.1_over_block11_at_1_by_fold"] = [
    round(0.1 * unit["21", i] / unit["11", i], 2) for i in range(4)]
result["script_sha256"] = sha(os.path.abspath(__file__))
result["recount"] = {"comparisons": recount_comparisons, "mismatch": len(mism),
                     "rows_checked": dict(row_rules), "missing_field": dict(missing), "not_recounted": dict(not_in_rows),
                     "comparisons_by_kind": {k: v for k, v in sorted(checked_by.items())
                                             if not k.startswith("identity_full4")}}
with open(out, "x") as f:
    json.dump(result, f, indent=1, sort_keys=True)
report_counts()
print("recount comparisons", recount_comparisons)
print("rows checked", dict(row_rules))
print("not recounted, no rows by design", dict(not_in_rows))
for p in PENALTIES:
    print("penalty", p, "rows", runs[p]["rows"], "cells", len(runs[p]["cells"]), "fits", runs[p]["fits"],
          "cells x seed identical to full4 in all conditions", len(identical_cells[p]))
    for k, sd in identical_cells[p]:
        if sd == "0":
            print("   ", k)
    for key in ("sha256", "rows_sha256"):
        print("   ", key, result["sources"][p][key])
print("End absolute penalty ratio block 21 / block 11 by fold", [round(x, 2) for x in ratios])
