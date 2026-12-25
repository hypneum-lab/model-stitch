# ruff: noqa  (one-off derivation script, kept verbatim for traceability)
"""Derive cells for the earlier modules of the latent-bridge-zo pilot.

One block per module under "modules": stage0, namepos, posctl, anchors,
vocab_bridge, twoobj_first (the first two-object run) and dims (no full run).

Every count carries a status:
- recounted: recomputed from finer counts of the same raw file (rows,
  rotations, confusion tables or per-seed counts) and compared to the value the
  file stores. Any difference stops the script.
- copied: copied from the file, which holds nothing finer for it.
- summed: sum over seeds made here; the file stores no such aggregate.
- derived: entry of a "summary" block, an extreme or a value taken from the
  counts above.

A cell entry is {field: {"seeds": [...], "seeds_status": s, "pooled": x,
"pooled_status": t}}; seed lists follow the module's "seeds".

Copied counts are only checked for coherence (predicted labels add up to the
row total). Model paths of the raw configs are not copied.

Usage: make_cells17.py <results dir> <out json>
       make_cells17.py --self-test <results dir>
The output file must not exist. The self-test derives the clean inputs, then
injects faults one at a time into the loaded data and passes only if every one
of them is detected.
"""
import hashlib, json, os, sys, tempfile
from collections import Counter

FILES = {
    "stage0": "stage0-map2-20261218T234513.json",
    "namepos": "namepos-full-20261219T023743.json",
    "posctl": "posctl-full-20261219T043214.json",
    "anchors": "anchors-full-20261219T110104.json",
    "vocab_bridge": "vocab_bridge-full-20261219T130609.json",
    "twoobj_first": "twoobj-full-20261219T160535.json",
    "dims": "dims-smoke-20261219T044536.json",
}
# hashed and listed, no cell derived from them
NOT_DERIVED = {
    "stage0-smoke-20261218T233419.json": "stage0 smoke run",
    "stage0-mem-20261218T234405.json": "stage0 memory run, one seed",
    "namepos-smoke-20261219T014115.json": "namepos smoke run",
    "posctl-smoke-20261219T043145.json": "posctl smoke run",
    "anchors-smoke-20261219T105939.json": "anchors smoke run",
    "vocab_bridge-smoke-20261219T130513.json": "vocab_bridge smoke run",
    "twoobj-smoke-20261219T160459.json": "twoobj_first smoke run",
}
SEEDS = [0, 1, 2, 3, 4]
LABELS = "ABCD"


class CheckError(Exception):
    pass


def require(ok, *what):
    """Explicit check, kept under python -O."""
    if not ok:
        raise CheckError(" ".join(str(w) for w in what))


def same(kind, where, stored, recomputed):
    require(stored == recomputed, "MISMATCH", kind, where, "file", stored, "recount", recomputed)


def field(seeds, seeds_status, pooled=None, pooled_status="summed"):
    e = {"seeds": seeds, "seeds_status": seeds_status}
    if pooled is None and pooled_status == "summed":
        pooled = sum(seeds)
    e["pooled"], e["pooled_status"] = pooled, pooled_status
    return e


def put(cells, key, value):
    require(key not in cells, "duplicate cell", key)
    cells[key] = value


def coherent(where, c):
    require(0 <= c["correct"] <= c["total"] and c["total"] > 0, "invalid counts", where)
    require(sum(c["predicted_labels"]) == c["total"], "predicted labels do not add up", where)


def aligned(where, per_seed):
    """per_seed: one {key: value} per seed; all must hold the same keys."""
    keys = list(per_seed[0])
    for i, d in enumerate(per_seed):
        require(list(d) == keys, "cell grid differs between seeds", where, i)
    return keys


def keyed(rows, key, where):
    out = {}
    for r in rows:
        put(out, key(r), r)
    require(out, "no cells", where)
    return out


def bounds(cells, keys, name="correct"):
    """Extremes of a pooled count over some cells, with the cell that holds it."""
    keys = list(keys)
    require(keys, "empty summary selection")
    out = {}
    for label, pick in (("min", min), ("max", max)):
        k = pick(keys, key=lambda k: cells[k][name]["pooled"])
        out[label] = {"value": cells[k][name]["pooled"], "total": cells[k]["total"]["pooled"],
                      "cell": k, "status": "derived"}
    out["n_cells"] = {"value": len(keys), "status": "derived"}
    return out


def gap_bounds(cells, pairs):
    """Extremes of pooled correct(a) - correct(b) over cell pairs."""
    require(pairs, "empty summary selection")
    gaps = []
    for a, b in pairs:
        same("paired totals", (a, b), cells[a]["total"]["pooled"], cells[b]["total"]["pooled"])
        gaps.append((cells[a]["correct"]["pooled"] - cells[b]["correct"]["pooled"], a, b))
    out = {}
    for label, pick in (("min", min), ("max", max)):
        g, a, b = pick(gaps)
        out[label] = {"value": g, "total": cells[a]["total"]["pooled"], "cell": a, "minus": b,
                      "status": "derived"}
    return out


# ---- stage 0
def stage0(d):
    require(d["complete"] is True, "stage0 not complete")
    require(d["config"]["seeds"] == SEEDS, "stage0 seeds")
    for s in "abc":
        require(d["completed"][s] == SEEDS, "stage0 missing seeds for stage", s)
    cells = {}
    for c in d["cells"]:
        if c["stage"] == "a":
            key = "competence|%s" % c["condition"]
        elif c["stage"] == "b":
            key = "self_graft|%s|S%d|R%d|%s" % (c["mode"], c["source_layer"], c["target_layer"], c["condition"])
        else:
            require(c["stage"] == "c", "unknown stage", c["stage"])
            key = "probe|%s|%d" % (c["model"], c["layer"])
        ps, pooled = c["per_seed"], c["pooled"]
        same("seeds", key, [r["seed"] for r in ps], SEEDS)
        names = ["correct", "total"]
        if c["stage"] == "b":
            names += ["source_target_present", "source_target_chosen"]
        if c["stage"] != "c":
            for r in ps:
                coherent(key, r)
            same("predicted_labels", key, pooled["predicted_labels"],
                 [sum(r["predicted_labels"][i] for r in ps) for i in range(len(LABELS))])
        entry = {}
        for n in names:
            total = sum(r[n] for r in ps)
            same(n, key, pooled[n], total)
            entry[n] = field([r[n] for r in ps], "copied", total, "recounted")
        put(cells, key, entry)
    b = [k for k in cells if k.startswith("self_graft|")]
    # two modes x intact/deranged over every pair of grid blocks
    same("grid", "stage0 self_graft", len(b), 4 * len(d["layer_grid"]["layers"]) ** 2)
    for model in ("sender", "receiver"):
        same("grid", "stage0 probe " + model, sum(k.startswith("probe|%s|" % model) for k in cells),
             d["models"][model]["n_layers"])
    same("grid", "stage0 competence", sum(k.startswith("competence|") for k in cells), 2)
    intact = [k for k in b if k.endswith("|intact")]
    probes = lambda m: [k for k in cells if k.startswith("probe|%s|" % m)]
    summary = {
        "self_graft_intact": bounds(cells, intact),
        "self_graft_deranged": bounds(cells, [k for k in b if k.endswith("|deranged")]),
        "self_graft_intact_minus_deranged": gap_bounds(
            cells, [(k, k[: -len("intact")] + "deranged") for k in intact]),
        "probe_sender": bounds(cells, probes("sender")),
        "probe_receiver": bounds(cells, probes("receiver")),
    }
    return {"seeds": SEEDS, "n_episodes_per_seed": d["config"]["n_episodes"], "cells": cells, "summary": summary}


# ---- name position
def rotation_recount(where, c, names):
    rot = c["per_rotation"]
    same("rotations", where, [r["rotation"] for r in rot], list(range(len(LABELS))))
    for r in rot:
        coherent(where, r)
    for n in names:
        same(n, where, c[n], sum(r[n] for r in rot))
    same("predicted_labels", where, c["predicted_labels"],
         [sum(r["predicted_labels"][i] for r in rot) for i in range(len(LABELS))])


def namepos(d):
    require(d["complete"] is True, "namepos not complete")
    require(d["config"]["seeds"] == SEEDS, "namepos seeds")
    ps = d["per_seed"]
    same("seeds", "namepos", [s["seed"] for s in ps], SEEDS)
    per_seed = []
    for s in ps:
        rows = [("baseline|" + n, c) for n, c in s["baselines"].items()]
        rows += [("graft|%s|S%d|R%d|%s" % (c["mode"], c["source_layer"], c["target_layer"], c["condition"]), c)
                 for c in s["cells"]]
        per_seed.append({k: v for k, v in keyed(rows, lambda r: r[0], "namepos").items()})
        same("planned cells", s["seed"], len(s["cells"]), 3 * len(d["layer_grid"]))
    cells = {}
    for key in aligned("namepos", per_seed):
        rows = [p[key][1] for p in per_seed]
        names = ["correct", "total"]
        if key.endswith("|deranged"):
            names += ["source_target_present", "source_target_chosen"]
        for s, c in zip(SEEDS, rows):
            rotation_recount((key, s), c, names)
        cells[key] = {n: field([c[n] for c in rows], "recounted") for n in names}
    dose_seed = []
    for s in ps:
        flat = {}
        for cell in s["dose_response"]:
            for curve in cell["curves"]:
                for p in curve["points"]:
                    put(flat, "%s|S%d|R%d|%s|%.1f" % (cell["mode"], cell["source_layer"], cell["target_layer"],
                                                      curve["variant"], p["alpha"]), p)
        require(flat, "namepos dose response missing", s["seed"])
        dose_seed.append(flat)
    dose = {}
    for key in aligned("namepos dose", dose_seed):
        rows = [p[key] for p in dose_seed]
        names = [n for n in ("target_chosen", "decoy_chosen", "total") if n in rows[0]]
        dose[key] = {n: field([c[n] for c in rows], "copied") for n in names}
    graft = [k for k in cells if k.startswith("graft|")]
    diag = [k for k in graft if k.split("|")[2][1:] == k.split("|")[3][1:]]
    pick = lambda mode, cond, keys: [k for k in keys if k.split("|")[1] == mode and k.endswith("|" + cond)]
    deep = [k for k in pick("replace", "intact", diag) if int(k.split("|")[2][1:]) >= 18]
    summary = {
        "replace_intact": bounds(cells, pick("replace", "intact", graft)),
        "replace_deranged": bounds(cells, pick("replace", "deranged", graft)),
        "replace_random": bounds(cells, pick("replace", "random", graft)),
        "add_norm_intact": bounds(cells, pick("add_norm", "intact", graft)),
        "replace_intact_same_depth_from_18": bounds(cells, deep),
    }
    return {"seeds": SEEDS, "n_episodes_per_seed": d["config"]["n_episodes"], "rows_per_episode": len(LABELS),
            "cells": cells, "dose_response": dose, "summary": summary}


# ---- final-token positive control
def table_recount(where, c):
    t = c["pred_vs_correct"]
    same("correct", where, c["correct"], sum(t[i][i] for i in range(len(LABELS))))
    same("total", where, c["total"], sum(map(sum, t)))
    same("predicted_labels", where, c["predicted_labels"], [sum(r) for r in t])
    s = c["pred_vs_source"]
    same("source_answer_chosen", where, c["source_answer_chosen"], sum(s[i][i] for i in range(len(LABELS))))
    same("source table rows", where, c["predicted_labels"], [sum(r) for r in s])


def posctl(d):
    require(d["complete"] is True, "posctl not complete")
    require(d["config"]["seeds"] == SEEDS, "posctl seeds")
    ps = d["per_seed"]
    same("seeds", "posctl", [s["seed"] for s in ps], SEEDS)
    key_of = lambda c: "graft|%s|S%d|R%d|%s" % (c["mode"], c["source_layer"], c["target_layer"], c["condition"])
    per_seed = []
    for s in ps:
        for name, c in s["baselines"].items():
            rows = c["rows"]
            for r in rows:
                require(r["correct"] == (r["predicted_label"] == r["correct_label"]), "posctl row flag", name)
            same("correct", name, c["correct"], sum(r["correct"] for r in rows))
            same("total", name, c["total"], len(rows))
            n = Counter(r["predicted_label"] for r in rows)
            same("predicted_labels", name, c["predicted_labels"], [n[x] for x in LABELS])
        flat = {"baseline|" + n: c for n, c in s["baselines"].items()}
        for c in s["cells"]:
            table_recount((key_of(c), s["seed"]), c)
            put(flat, key_of(c), c)
        per_seed.append(flat)
    pooled = {"baseline|" + n: c for n, c in d["pooled"]["baselines"].items()}
    for c in d["pooled"]["cells"]:
        put(pooled, key_of(c), c)
    keys = aligned("posctl", per_seed)
    same("pooled cells", "posctl", sorted(pooled), sorted(keys))
    cells = {}
    for key in keys:
        rows = [p[key] for p in per_seed]
        names = ["correct", "total"]
        if key.startswith("graft|"):
            names += ["source_answer_chosen", "source_answer_differs", "source_answer_chosen_when_differs"]
        entry = {}
        for n in names:
            total = sum(c[n] for c in rows)
            same("pooled " + n, key, pooled[key][n], total)
            status = "copied" if n.endswith("differs") else "recounted"
            entry[n] = field([c[n] for c in rows], status, total, "recounted")
        cells[key] = entry
    graft = [k for k in cells if k.startswith("graft|")]
    # two modes x intact/deranged per block of the grid
    same("grid", "posctl", len(graft), 4 * len(d["layer_grid"]))
    block = lambda k: int(k.split("|")[2][1:])
    pick = lambda cond, lo, hi: [k for k in graft if k.endswith("|" + cond) and lo <= block(k) <= hi]
    replace = lambda keys: [k for k in keys if k.split("|")[1] == "replace"]
    summary = {
        "intact_blocks_0_to_15": bounds(cells, pick("intact", 0, 15)),
        "intact_blocks_16_to_20": bounds(cells, pick("intact", 16, 20)),
        "replace_intact_blocks_21_to_27": bounds(cells, replace(pick("intact", 21, 27))),
        "add_norm_intact_blocks_21_to_27": bounds(cells, [k for k in pick("intact", 21, 27) if "|add_norm|" in k]),
        "replace_deranged_follows_source_blocks_21_to_27": bounds(
            cells, replace(pick("deranged", 21, 27)), "source_answer_chosen_when_differs"),
        "source_answer_differs_blocks_21_to_27": bounds(
            cells, replace(pick("deranged", 21, 27)), "source_answer_differs"),
    }
    return {"seeds": SEEDS, "n_episodes_per_seed": d["config"]["n_episodes"],
            "donor": "state computed on the full text, candidates included",
            "cells": cells, "summary": summary}


# ---- anchors
ANCHOR_CONDITIONS = ("intact", "deranged", "receiver_anchors_permuted", "random", "constant", "no_message")


def conf_key(c):
    return "%s|S%d|R%d|%s|%s" % (c["variant"], c["sender_layer"], c["receiver_layer"], c["mode"], c["weighting"])


def anchors(d):
    require(d["complete"] is True, "anchors not complete")
    require(d["config"]["seeds"] == SEEDS, "anchors seeds")
    same("seeds", "anchors", [s["seed"] for s in d["per_seed"]], SEEDS)
    cells, raw = {}, {}
    for cell in d["cells"]:
        k = conf_key(cell["configuration"])
        put(raw, k, cell)
        rows = cell["per_seed"]
        same("seeds", k, [r["seed"] for r in rows], SEEDS)
        conditions = aligned(k, [r["conditions"] for r in rows])
        expected = ("intact", "deranged", "no_message") if k.startswith("self_graft|") else ANCHOR_CONDITIONS
        same("conditions", k, sorted(conditions), sorted(expected))
        for cond in conditions:
            cs = [r["conditions"][cond] for r in rows]
            for c in cs:
                coherent((k, cond), c)
            names = ["correct", "total"]
            if cond == "deranged":
                names += ["source_target_present", "source_target_chosen"]
            put(cells, k + "|" + cond, {n: field([c[n] for c in cs], "copied") for n in names})
    ns, nr = len(d["config"]["sender_layers"]), len(d["config"]["receiver_layers"])
    same("grid", "anchors", dict(Counter(k.split("|")[0] for k in raw)),
         {"pool": 10 * ns * nr, "leak": 10 * ns * nr, "same_model_pool": 10 * nr,
          "same_model": 2 * nr, "self_graft": 2 * nr})
    silent = [cells[k]["correct"]["seeds"] for k in cells if k.endswith("|no_message")]
    require(all(x == silent[0] for x in silent), "no_message differs between cells")
    sel, conf = d["selection_seeds"], d["confirmation_seeds"]
    same("selection seeds", "anchors", [sel, conf], [[0, 1], [2, 3, 4]])

    def gap(k, seeds):
        acc = {}
        for cond in ("intact", "deranged", "receiver_anchors_permuted", "random"):
            cs = cells[k + "|" + cond]
            acc[cond] = (sum(cs["correct"]["seeds"][s] for s in seeds)
                         / sum(cs["total"]["seeds"][s] for s in seeds))
        return acc["intact"] - max(acc["deranged"], acc["receiver_anchors_permuted"], acc["random"])

    selection, selected = {}, {}
    for e in d["selection_table"]:
        k = conf_key(e["configuration"])
        entry = {}
        for name, cond in (("intact_correct", "intact"), ("deranged_correct", "deranged")):
            v = sum(cells[k + "|" + cond]["correct"]["seeds"][s] for s in sel)
            same(name, k, e[name], v)
            entry[name] = {"value": v, "status": "recounted"}
        total = sum(cells[k + "|intact"]["total"]["seeds"][s] for s in sel)
        same("total", k, e["total"], total)
        entry["total"] = {"value": total, "status": "recounted"}
        v = (e["intact_correct"] - e["deranged_correct"]) / total
        same("intact_minus_deranged", k, e["intact_minus_deranged"], v)
        entry["intact_minus_deranged"] = {"value": v, "status": "recounted"}
        put(selection, k, entry)
    stored = {conf_key(e["configuration"]): e for e in d["selection_table"]}
    variants = ("pool", "leak")
    same("selection table cells", "anchors", sorted(selection),
         sorted(k for k in raw if k.split("|")[0] in variants))
    for variant in variants:
        order = [k for k in raw if k.startswith(variant + "|")]
        best = max(order, key=lambda k: selection[k]["intact_minus_deranged"]["value"])
        same("selected configuration", variant, conf_key(d["selected_configurations"][variant]), best)
        selected[variant] = {"value": best, "status": "recounted"}
        same("intact_minus_max_controls", best, stored[best]["intact_minus_max_controls"], gap(best, sel))
        selection[best]["intact_minus_max_controls"] = {"value": gap(best, sel), "status": "recounted"}
    confirmation = {}
    for table in ("confirmation_table", "matched_leak_confirmation"):
        out = {}
        for e in d[table]:
            k = conf_key(e["configuration"])
            s = e["seed"]
            require(s in conf, "seed outside confirmation", k, s)
            row = raw[k]["per_seed"][s]["conditions"]
            same(table, (k, s), e["conditions"], row)
            v = gap(k, [s])
            same("intact_minus_max_controls", (k, s), e["intact_minus_max_controls"], v)
            entry = {c: {"value": row[c]["correct"], "status": "copied"} for c in row}
            entry["total"] = {"value": row["intact"]["total"], "status": "copied"}
            entry["intact_minus_max_controls"] = {"value": v, "status": "recounted"}
            put(out, "%s|seed%d" % (k, s), entry)
        same(table + " rows", "anchors", len(out), 6 if table == "confirmation_table" else 3)
        confirmation[table] = out
    retrieval = {}
    per_seed = [keyed(s["leave_one_template_out_retrieval"], lambda r: "%s|%d" % (r["model"], r["layer"]),
                      "retrieval") for s in d["per_seed"]]
    for k in aligned("retrieval", per_seed):
        retrieval[k] = {n: field([p[k][n] for p in per_seed], "copied", pooled_status="summed")
                        for n in ("correct", "total")}
    summary = {}
    for variant in ("self_graft", "same_model", "same_model_pool", "pool", "leak"):
        intact = [k for k in cells if k.startswith(variant + "|") and k.endswith("|intact")]
        summary[variant + "_intact"] = bounds(cells, intact)
        summary[variant + "_intact_minus_deranged"] = gap_bounds(
            cells, [(k, k[: -len("intact")] + "deranged") for k in intact])
    summary["no_message"] = bounds(cells, [k for k in cells if k.endswith("|no_message")])
    return {"seeds": SEEDS, "n_episodes_per_seed": d["config"]["n_episodes"], "cells": cells,
            "selection_seeds": sel, "confirmation_seeds": conf, "selected": selected,
            "selection_table": selection, "retrieval": retrieval, **confirmation, "summary": summary}


# ---- vocabulary bridge
SHARED = ("no_message", "filler_own", "text", "literal_name", "literal_name_raw")
MOVING = ("top_1", "top_1_raw", "intact", "deranged")


def vocab_bridge(d):
    require(d["complete"] is True, "vocab_bridge not complete")
    require(d["completed_seeds"] == SEEDS and d["config"]["seeds"] == SEEDS, "vocab_bridge seeds")
    n_cells = 2 * len(d["config"]["sender_layers"]) * len(d["variants"]) * len(d["temperatures"])
    same("cells", "vocab_bridge", len(d["cells"]), n_cells)
    cells, shared, hard = {}, {}, {}
    for cell in d["cells"]:
        base = "%s|%s|S%d" % (cell["variant"], cell["site"], cell["sender_layer"])
        k = "%s|tau%g" % (base, cell["tau"])
        rows = cell["per_seed"]
        same("seeds", k, [r["seed"] for r in rows], SEEDS)
        for r in rows:
            same("conditions", k, sorted(r["conditions"]), sorted(SHARED + MOVING))
            for cond, c in r["conditions"].items():
                coherent((k, cond), c)
        for cond in SHARED + MOVING:
            cs = [r["conditions"][cond] for r in rows]
            names = ["correct", "total"]
            if cond == "deranged":
                names += ["source_target_present", "source_target_chosen"]
            entry = {n: field([c[n] for c in cs], "copied") for n in names}
            if cond in SHARED:
                if cond in shared:
                    same("shared control", (k, cond), shared[cond], entry)
                shared[cond] = entry
            else:
                if cond.startswith("top_1"):
                    same("hard token across tau", (base, cond), hard.setdefault((base, cond), entry), entry)
                put(cells, k + "|" + cond, entry)
    summary = {}
    for variant in d["variants"]:
        for site in d["sites"]:
            intact = [k for k in cells if k.startswith("%s|%s|" % (variant, site)) and k.endswith("|intact")]
            tag = "%s|%s" % (variant, site)
            summary[tag + "|intact"] = bounds(cells, intact)
            summary[tag + "|intact_minus_deranged"] = gap_bounds(
                cells, [(k, k[: -len("intact")] + "deranged") for k in intact])
    return {"seeds": SEEDS, "n_episodes_per_seed": d["config"]["n_episodes"], "rows_per_episode": d["rotations"],
            "shared_controls": shared, "cells": cells,
            "taboo_strict_token_counts": {"value": d["taboo_strict_counts"], "status": "copied"},
            "summary": summary}


# ---- first two-object run
def rows_recount(where, c, donors):
    rows = c["rows"]
    for r in rows:
        require(r["correct"] == (r["predicted_label"] == r["correct_label"]), "row flag", where)
    same("per_query objects", where, [q["object_index"] for q in c["per_query"]], [0, 1])
    for stored, sub in [(c, rows)] + [(q, [r for r in rows if r["object_index"] == q["object_index"]])
                                      for q in c["per_query"]]:
        same("correct", where, stored["correct"], sum(r["correct"] for r in sub))
        same("total", where, stored["total"], len(sub))
        n = Counter(r["predicted_label"] for r in sub)
        same("predicted_labels", where, stored["predicted_labels"], [n[x] for x in LABELS])
        if donors:
            same("donor chosen", where, stored["source_answer_chosen"],
                 sum(r["predicted_label"] == r["donor_label"] for r in sub))


def twoobj_first(d):
    require(d["complete"] is True, "twoobj not complete")
    require(d["config"]["seeds"] == SEEDS, "twoobj seeds")
    ps = d["per_seed"]
    same("seeds", "twoobj", [s["seed"] for s in ps], SEEDS)
    same("forwards", "twoobj", d["planned_forward_passes"], sum(s["batched_forwards"] for s in ps))
    per_seed = []
    for s in ps:
        flat = {}
        for name, c in s["baselines"].items():
            put(flat, "baseline|" + name, (c, False))
        for c in s["cells"]:
            key = "%s|%s|S%d|R%d|%s" % (c["slot"], c["mode"], c["source_layer"], c["target_layer"], c["condition"])
            put(flat, key, (c, c["condition"] != "random"))
        for key, (c, donors) in flat.items():
            rows_recount((key, s["seed"]), c, donors)
        per_seed.append(flat)
    cells = {}
    for key in aligned("twoobj", per_seed):
        rows = [p[key][0] for p in per_seed]
        entry = {n: field([c[n] for c in rows], "recounted") for n in ("correct", "total")}
        for i in (0, 1):
            entry["correct_query%d" % i] = field([c["per_query"][i]["correct"] for c in rows], "recounted")
        if per_seed[0][key][1]:
            entry["donor_chosen"] = field([c["source_answer_chosen"] for c in rows], "recounted")
        cells[key] = entry
    # one_slot: 2 modes x 6 conditions, two_slot: 2 modes x 5 conditions, 4 baselines
    c = d["config"]
    same("grid", "twoobj", len(cells), 12 * len(c["src_layers"]) * len(c["tgt_layers"])
         + 10 * len(d["two_slot_layers"]) + 4)
    pick = lambda slot, cond: [k for k in cells if k.startswith(slot + "|") and k.endswith("|" + cond)]
    one = pick("one_slot", "intact")
    summary = {
        "one_slot_intact": bounds(cells, one),
        "one_slot_deranged": bounds(cells, pick("one_slot", "deranged")),
        "one_slot_random": bounds(cells, pick("one_slot", "random")),
        "one_slot_intact_minus_deranged": gap_bounds(
            cells, [(k, k[: -len("intact")] + "deranged") for k in one]),
        "two_slot_replace_intact": bounds(cells, [k for k in pick("two_slot", "intact") if "|replace|" in k]),
        "two_slot_add_norm_intact": bounds(cells, [k for k in pick("two_slot", "intact") if "|add_norm|" in k]),
    }
    return {"seeds": SEEDS, "profiles": d["config"]["n_profiles"], "cells": cells, "summary": summary}


def dims(d):
    """Only a smoke run has a result file: recorded, no cell derived."""
    require(d["complete"] is True, "dims smoke not complete")
    return {"status": "smoke run only; no result file for the full run, no cell derived",
            "seeds": d["completed"], "smoke": d["config"].get("smoke")}


DERIVE = {"stage0": stage0, "namepos": namepos, "posctl": posctl, "anchors": anchors,
          "vocab_bridge": vocab_bridge, "twoobj_first": twoobj_first, "dims": dims}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_files(results):
    missing = [f for f in list(FILES.values()) + list(NOT_DERIVED) if not os.path.isfile(os.path.join(results, f))]
    require(not missing, "missing input files:", missing)


def load(results, name):
    with open(os.path.join(results, FILES[name])) as f:
        return json.load(f)


def count_status(node, tally):
    """Count the numbers carried by each status."""
    if not isinstance(node, dict):
        return
    if "seeds_status" in node:
        tally[node["seeds_status"]] += len(node["seeds"])
        tally[node["pooled_status"]] += 1
    elif "status" in node and "value" in node:
        v = node["value"]
        tally[node["status"]] += len(v) if isinstance(v, dict) else 1
    else:
        for v in node.values():
            count_status(v, tally)


def dumps(node, depth=0):
    """Indented down to the cells, one line per cell."""
    if isinstance(node, dict) and node and depth < 4:
        pad = " " * (depth + 1)
        body = ",\n".join(pad + json.dumps(k) + ": " + dumps(node[k], depth + 1) for k in sorted(node))
        return "{\n" + body + "\n" + " " * depth + "}"
    return json.dumps(node, sort_keys=True, allow_nan=False)


def derive(results, out):
    require(not os.path.exists(out), "refusing to overwrite an existing output file:", os.path.basename(out))
    check_files(results)
    modules, inputs, tallies = {}, {}, {}
    for name, fn in DERIVE.items():
        path = os.path.join(results, FILES[name])
        digest = sha(path)
        d = load(results, name)
        modules[name] = fn(d)
        inputs[FILES[name]] = {"module": name, "sha256": digest, "code_sha256": d.get("code_sha256")}
        del d
        tallies[name] = Counter()
        count_status(modules[name], tallies[name])
    for f, role in NOT_DERIVED.items():
        inputs[f] = {"role": role, "sha256": sha(os.path.join(results, f))}
    doc = {
        "note": "Status of every count: recounted, copied, summed or derived (see make_cells17.py). "
                "Seed lists follow each module's seeds. Seeds share source material and are not "
                "replications. code_sha256 is null when the raw file records none.",
        "inputs": inputs,
        "status_counts": {m: dict(t) for m, t in tallies.items()},
        "modules": modules,
    }
    text = dumps(doc) + "\n"
    require(json.loads(text) == json.loads(json.dumps(doc)), "serialisation round trip")
    with open(out, "x") as f:
        f.write(text)
    for m, t in tallies.items():
        print(m, "cells", len(modules[m].get("cells", {})), "values", dict(sorted(t.items())))
    for f, v in sorted(inputs.items()):
        print("sha256", v["sha256"], f)


# ---- self-test
def bump(node, key):
    old = node[key]
    node[key] = old + 1
    return lambda: node.__setitem__(key, old)


def drop(seq):
    last = seq.pop()
    return lambda: seq.append(last)


def setv(node, key, value):
    old = node[key]
    node[key] = value
    return lambda: node.__setitem__(key, old)


def cut(*spots):
    """Remove one element from each (list, index)."""
    old = [(seq, i, seq.pop(i)) for seq, i in spots]
    return lambda: [seq.insert(i, x) for seq, i, x in reversed(old)]


def flip_row(rows):
    """Change one prediction and its correctness together: the row stays coherent."""
    r = rows[0]
    old = dict(r)
    label = r["correct_label"]
    if r["correct"]:
        label = next(x for x in LABELS if x != label)
    r["predicted_label"], r["correct"] = label, not r["correct"]
    return lambda: r.update(old)


FAULTS = {
    "stage0": [
        ("pooled count off by one", "MISMATCH correct", lambda d: bump(d["cells"][0]["pooled"], "correct")),
        ("missing seed", "missing seeds", lambda d: drop(d["completed"]["b"])),
        ("cell removed", "MISMATCH grid",
         lambda d: cut((d["cells"], next(i for i, c in enumerate(d["cells"]) if c["stage"] == "b")))),
    ],
    "namepos": [
        ("rotation count off by one", "MISMATCH correct",
         lambda d: bump(d["per_seed"][2]["cells"][5]["per_rotation"][1], "correct")),
        ("incomplete run", "not complete", lambda d: setv(d, "complete", False)),
        ("cell removed", "MISMATCH planned cells", lambda d: cut(*[(s["cells"], 0) for s in d["per_seed"]])),
    ],
    "posctl": [
        ("confusion table off by one", "MISMATCH correct",
         lambda d: bump(d["per_seed"][1]["cells"][3]["pred_vs_correct"][0], 0)),
        ("missing seed", "MISMATCH seeds", lambda d: drop(d["per_seed"])),
        ("cell removed everywhere", "MISMATCH grid",
         lambda d: cut((d["pooled"]["cells"], 0), *[(s["cells"], 0) for s in d["per_seed"]])),
    ],
    "anchors": [
        ("selection aggregate off by one", "MISMATCH intact_correct",
         lambda d: bump(d["selection_table"][0], "intact_correct")),
        ("missing seed in a cell", "MISMATCH seeds", lambda d: drop(d["cells"][7]["per_seed"])),
        ("cell removed", "MISMATCH grid",
         lambda d: cut((d["cells"], next(i for i, c in enumerate(d["cells"])
                                         if c["configuration"]["variant"] == "self_graft")))),
        ("no_message differs in one cell", "no_message differs",
         lambda d: bump(next(c for c in d["cells"] if c["configuration"]["variant"] == "self_graft")
                        ["per_seed"][0]["conditions"]["no_message"], "correct")),
    ],
    "vocab_bridge": [
        ("shared control differs in one cell", "MISMATCH shared control",
         lambda d: bump(d["cells"][9]["per_seed"][0]["conditions"]["no_message"], "correct")),
        ("missing cell", "MISMATCH cells", lambda d: drop(d["cells"])),
    ],
    "twoobj_first": [
        ("one row flipped", "MISMATCH correct", lambda d: flip_row(d["per_seed"][0]["cells"][0]["rows"])),
        ("missing forwards", "MISMATCH forwards", lambda d: bump(d["per_seed"][4], "batched_forwards")),
        ("cell removed everywhere", "MISMATCH grid", lambda d: cut(*[(s["cells"], 0) for s in d["per_seed"]])),
    ],
    "dims": [("incomplete run", "not complete", lambda d: setv(d, "complete", False))],
}


def expect(label, fragment, call):
    try:
        call()
    except CheckError as e:
        ok = fragment in str(e)
        print("detected" if ok else "WRONG ERROR", "-", label, "-", str(e)[:150])
        return ok
    print("NOT DETECTED -", label)
    return False


def self_test(results):
    check_files(results)
    results_ok, n = True, 0
    for name, faults in FAULTS.items():
        d = load(results, name)
        DERIVE[name](d)  # known good: raises if the clean file fails
        print("clean", name, "passes")
        for label, fragment, inject in faults:
            restore = inject(d)
            results_ok &= expect(name + ": " + label, fragment, lambda: DERIVE[name](d))
            restore()
            n += 1
        DERIVE[name](d)
        del d
    with tempfile.TemporaryDirectory() as tmp:
        results_ok &= expect("missing input file", "missing input files", lambda: check_files(tmp))
        out = os.path.join(tmp, "cells.json")
        open(out, "w").close()
        results_ok &= expect("existing output", "refusing to overwrite", lambda: derive(results, out))
        n += 2
    print("self-test", "passed" if results_ok else "FAILED", "-", n, "faults")
    return 0 if results_ok else 1


def main(argv):
    if len(argv) == 2 and argv[0] == "--self-test":
        return self_test(argv[1])
    if len(argv) != 2 or argv[0].startswith("-"):
        print("usage: make_cells17.py <results dir> <out json> | --self-test <results dir>")
        return 2
    try:
        derive(*argv)
    except CheckError as e:
        print(e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
