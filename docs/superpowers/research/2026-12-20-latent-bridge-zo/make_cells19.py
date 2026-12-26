# ruff: noqa  (one-off derivation script, kept verbatim for traceability)
"""Derive cells for a "site9" run of the described-concept task and set
them beside the reference run (full8).

Usage: make_cells19.py <summary.json> <rows.jsonl.gz> <out.json>
           [<full8_summary.json> <full8_rows.jsonl.gz> <full8_cells.json>]

A site9 run is full8 with one other sender site or block; both are read
from the summary. The three full8 arguments are required unless the
summary is a smoke run.

The derivation is the one of make_cells13.py, which is loaded from the
same directory and run unchanged (same tables, same bootstrap over
concepts, same draws and seed). Applied to the full8 raw files it must
give the committed full8 cells again (floats within 1e-9).

Recounted from the per-row file and compared with the summary, stopping
on any difference: the controls and every cell condition (including the
mean of the four deranged draws and no_message) with n, correct,
accuracy, mean log probability and accuracy by correct label; the
zero-overlap tables; the description text outside the prescreen frames
and the indices of those frames; the zero-overlap fraction of each
regime; the seen positive control; and the point estimate and cluster
number of every paired contrast. The sections, cells and contrast names
expected in each regime are derived from the config, and a missing or
unknown one stops the script, as does an unknown key in a recounted
entry. Against full8 the number of entries of each kind must be equal.

Not recounted (NOT_COMPARED below lists the keys): the intervals of the
paired contrasts, the per-regime gate checks, the per-fold reports
(zero_overlap_fraction, overlap histograms, training counts, splits),
the prescreen scores and other top-level checks, penalty selection and
the inner-criterion word choice (fits), rank, the fitted-variant
threshold, interpretation strings, forward counts, items, lexical group
indices, config and code_sha256.

Derived from the rows by make_cells13.py with no summary counterpart:
predicted_A, correct_and_n_by_seed, not_A_rows, correct_by_type,
donor_following, the paired contrasts over concepts and the
paraphrase-minus-clean differences on zero-overlap rows.

Against full8: rows that do not read the run's sender state (text
controls, sender playing from text, word-as-text controls, no message,
the seen-description control cell) must be identical, and the other row
fields must be identical everywhere. Lens ranks are compared on the
site/block keys that both runs captured. Scores that read the sender
state are reported side by side under "sender_state_vs_full8", with
paired differences over concepts. Modules whose sha256 differs are
listed in "code_files_differing"; one that concept_bridge.py imports,
directly or not, stops the script.

Cell keys are those of make_cells13.py with the sender site added,
"S<block>@<site>/<target>": the seen-description control cell keeps the
task's first site whatever the site of the run.
"""
import collections
import contextlib
import gzip
import importlib.util
import io
import json
import os
import random
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "make_cells13", os.path.join(HERE, "make_cells13.py"))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

SEED = 20261223
# row fields keyed by the captured "site/block" states
LENS = ("lens_rank", "lens_rank_by_spelling")
PRESCREEN_FRAMES = (0, 1, 2, 3)
# concept_bridge.py and every package module it imports, directly or not
IMPORTED = frozenset(
    name + ".py" for name in (
        "__init__", "concept_bridge", "concept_data", "episodes", "graft",
        "hf_backend", "namepos", "posctl", "ridge_bridge", "stage0",
        "twoobj", "vocab_bridge"))
# summary keys that are present but not recounted, by level
NOT_COMPARED = {
    "summary": {
        "complete", "config", "game_alpha_grid", "reading_notes",
        "outcome_guide", "code_sha256", "seed_dependence", "checks",
        "tokenizer_sha256", "models", "planned_batched_forwards",
        "cluster_unit", "site_definitions", "frames", "items",
        "untested_lexical_group_indices", "batched_forwards"},
    "seed": {
        "complete", "planned_batched_forwards", "lexical_group_indices",
        "lexical_groups_total", "control_forwards", "batched_forwards"},
    "regime": {"checks", "folds"},
    "cell": {"fits", "rank", "fitted_variant_threshold"},
    "entry": {"interpretation"},
}


def require(ok, message):
    if not ok:
        sys.exit("STOP: " + message)


def load(summary_path, rows_path):
    with open(summary_path) as f:
        summary = json.load(f)
    rows, markers = [], []
    with gzip.open(rows_path, "rt") as f:
        for line in f:
            r = json.loads(line)
            if "regime" in r:
                rows.append(r)
            else:
                markers.append(r["seed_complete"])
    require(summary["complete"], "summary is not complete")
    require(sorted(markers) == sorted(summary["config"]["seeds"]),
            f"seed markers {markers} do not match the configured seeds")
    return summary, rows


def derive(summary_path, rows_path, tmp):
    out = os.path.join(tmp, "base.json")
    argv = sys.argv
    sys.argv = ["make_cells13.py", summary_path, rows_path, out]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            base.main()
    finally:
        sys.argv = argv
    with open(out) as f:
        return json.load(f)


# ---- recount against the summary ------------------------------------
def stats(rows, name):
    if name == "deranged":
        draws = [r["scores"][f"deranged/{d}"] for r in rows for d in range(4)]
    else:
        draws = [r["scores"][name] for r in rows]
    by_label = {}
    for label in "ABCD":
        sub = [r for r in rows if r["correct_label"] == label]
        if name == "deranged":
            hits = [r["scores"][f"deranged/{d}"]["correct"]
                    for r in sub for d in range(4)]
        else:
            hits = [r["scores"][name]["correct"] for r in sub]
        by_label[label] = sum(hits) / len(hits) if hits else None
    n, correct = len(draws), sum(s["correct"] for s in draws)
    out = {"accuracy": correct / n,
           "logp_correct": sum(s["logp_correct"] for s in draws) / n,
           "accuracy_by_correct_label": by_label}
    if name == "deranged":
        out.update(n=len(rows), n_draws=n, correct_draws=correct)
    else:
        out.update(n=n, correct=correct)
    return out


def close(a, b, tol=1e-9):
    if isinstance(a, dict):
        return (isinstance(b, dict) and a.keys() == b.keys()
                and all(close(a[k], b[k], tol) for k in a))
    if isinstance(a, list):
        return (isinstance(b, list) and len(a) == len(b)
                and all(close(x, y, tol) for x, y in zip(a, b)))
    if isinstance(a, float) or isinstance(b, float):
        return (isinstance(a, (int, float)) and isinstance(b, (int, float))
                and abs(a - b) <= tol)
    return a == b


def expected_names(config, regime, target):
    """Paired and zero-overlap paired contrasts a cell must hold."""
    paired, zero = {"deranged", "no_message"}, set()
    if regime == "lexical_clean" and config["keyword_baseline"]:
        words = config["keyword_words"]
        paired |= {"keyword_map", "keyword_state"}
        paired |= {f"keyword_map/{w}" for w in words if w != "last"}
        if {"last", "penultimate", "antepenultimate"} <= set(words):
            paired |= {"keyword_inner_best", "keyword_test_max"}
        if "bag" in words:
            paired.add("bag_minus_last")
    if regime == "lexical_paraphrase":
        zero = paired | {"shuffled_fit", f"mean_only/{target}"}
        paired = set(zero)
        if "lexical_clean" in config["regimes"]:
            paired.add("paraphrase_minus_clean")
    return paired, zero


def require_keys(where, got, needed, optional=()):
    missing = set(needed) - set(got)
    unknown = set(got) - set(needed) - set(optional)
    require(not missing and not unknown,
            f"{where}: missing keys {sorted(missing)}, "
            f"unknown keys {sorted(unknown)}")


def recount(summary, rows):
    groups = collections.defaultdict(list)
    for r in rows:
        ck = ((r["site"], r["sender_layer"], r["target_layer"])
              if "site" in r else None)
        groups[(r["seed"], r["regime"], ck)].append(r)
    checked = collections.Counter()
    bad = []
    seen_groups = set()
    config = summary["config"]
    site, block = sender_of(summary)
    control = config.get("control_sender_layer")
    control = 11 if control is None else control
    require_keys("summary", summary, {"per_seed"}, NOT_COMPARED["summary"])
    require(sorted(p["seed"] for p in summary["per_seed"])
            == sorted(config["seeds"]), "per_seed does not match the seeds")

    def check(kind, where, expected, got):
        checked[kind] += 1
        if not close(expected, got):
            bad.append(f"{kind} {where}: summary {expected} rows {got}")

    def table(kind, where, entries, sel, names):
        require(set(entries) == set(names),
                f"{where}: {kind}: summary conditions {sorted(entries)} "
                f"differ from row conditions {sorted(names)}")
        for name, v in entries.items():
            got = stats(sel, name)
            if name == "deranged" and kind.startswith("zero_overlap"):
                # summary() truncates the sum of the per-row mean over draws
                got["correct"] = got.pop("correct_draws") // 4
                del got["n_draws"]
            optional = set()
            if (kind, name) in (("controls", "description_text"),
                                ("controls", "keyword_text"),
                                ("cell_conditions", "keyword_test_max")):
                optional |= NOT_COMPARED["entry"]
            if (kind, name) == ("controls", "description_text"):
                # recounted separately
                optional |= {"outside_prescreen_frames",
                             "outside_prescreen_frame_indices"}
            require_keys(f"{where}: {kind}/{name}", v, got, optional)
            check(kind, f"{where}/{name}", {k: v[k] for k in got}, got)

    def contrast(kind, where, v, sel, delta):
        by = collections.defaultdict(list)
        for r in sel:
            by[r["concept"]].append(delta(r))
        got = [sum(sum(x[i] for x in d) / len(d) for d in by.values())
               / len(by) for i in (0, 1)]
        require_keys(where, v,
                     {"unit", "n_clusters", "accuracy", "logp_correct"})
        require(v["unit"] == "concept", f"{where}: unit {v['unit']}")
        for metric in ("accuracy", "logp_correct"):
            require_keys(f"{where}/{metric}", v[metric], {"delta", "ci95"})
        check(kind, where,
              [v["n_clusters"], v["accuracy"]["delta"],
               v["logp_correct"]["delta"]], [len(by)] + got)

    def diff(a, b):
        def value(r, name):
            if name == "deranged":
                s = [r["scores"][f"deranged/{d}"] for d in range(4)]
                return (sum(x["correct"] for x in s) / 4,
                        sum(x["logp_correct"] for x in s) / 4)
            s = r["scores"][name]
            return (s["correct"], s["logp_correct"])
        return lambda r: [x - y for x, y in zip(value(r, a), value(r, b))]

    for ps in summary["per_seed"]:
        seed = ps["seed"]
        require_keys(f"seed {seed}", ps,
                     {"seed", "regimes", "seen_positive_control_passed"},
                     NOT_COMPARED["seed"])
        require(set(ps["regimes"]) == set(config["regimes"]),
                f"seed {seed}: regimes {sorted(ps['regimes'])} differ from "
                f"the config {sorted(config['regimes'])}")
        for rn, reg in ps["regimes"].items():
            require(rn in ("seen_descriptions", "lexical_clean",
                           "lexical_paraphrase"), f"unknown regime {rn}")
            needed = {"cells", "controls"}
            if rn == "lexical_clean":
                needed.add("zero_overlap_fraction")
            if rn == "lexical_paraphrase":
                needed.add("zero_overlap_only")
            require_keys(f"seed {seed} {rn}", reg, needed,
                         NOT_COMPARED["regime"])
            wanted = ([(config["first_site"], control, "embed")]
                      if rn == "seen_descriptions" else
                      [(site, block, t) for t in config["target_layers"]])
            got_cells = [(c["site"], c["sender_layer"], c["target_layer"])
                         for c in reg["cells"]]
            require(sorted(map(str, got_cells)) == sorted(map(str, wanted)),
                    f"seed {seed} {rn}: cells {got_cells}, expected {wanted}")
            ctrl = groups[(seed, rn, None)]
            seen_groups.add((seed, rn, None))
            require(ctrl, f"no control rows for seed {seed} {rn}")
            where = f"seed {seed} {rn}"
            names = ctrl[0]["scores"]
            table("controls", where, reg["controls"], ctrl, names)
            zero = [r for r in ctrl if r["content_overlap"] == 0]
            if "zero_overlap_only" in needed:
                table("zero_overlap_controls", where,
                      reg["zero_overlap_only"], zero, names)
            if "zero_overlap_fraction" in needed:
                check("zero_overlap_fraction", where,
                      reg["zero_overlap_fraction"], len(zero) / len(ctrl))
            ceiling = reg["controls"]["description_text"]
            require_keys(f"{where}: description_text", ceiling, {
                "outside_prescreen_frames",
                "outside_prescreen_frame_indices"}, set(ceiling))
            unused = sorted({r["frame"] for r in ctrl}
                            - set(PRESCREEN_FRAMES))
            require(ceiling["outside_prescreen_frame_indices"] == unused,
                    f"{where}: outside_prescreen_frame_indices differ")
            outside = ceiling["outside_prescreen_frames"]
            require(isinstance(outside, dict) == bool(unused),
                    f"{where}: outside_prescreen_frames missing or unexpected")
            if unused:
                got = stats([r for r in ctrl if r["frame"] in unused],
                            "description_text")
                require_keys(f"{where}: outside_prescreen_frames", outside, {
                    "n", "correct", "accuracy", "logp_correct",
                    "accuracy_by_correct_label"})
                check("outside_prescreen_frames", where, outside,
                      {k: got[k] for k in outside})
            at = {(r["fold"], r["concept"], r["frame"]): r for r in ctrl}
            require(len(at) == len(ctrl), f"{where}: duplicate control rows")
            for c in reg["cells"]:
                ck = (c["site"], c["sender_layer"], c["target_layer"])
                seen_groups.add((seed, rn, ck))
                # cell rows completed with the shared scores of their row
                sel = []
                for r in groups[(seed, rn, ck)]:
                    shared = at[(r["fold"], r["concept"], r["frame"])]
                    sel.append(dict(r, scores=dict(shared["scores"],
                                                   **r["scores"])))
                where = f"seed {seed} {rn} {ck}"
                needed = {"site", "sender_layer", "target_layer",
                          "conditions", "paired"}
                if rn == "lexical_paraphrase":
                    needed |= {"zero_overlap_only", "zero_overlap_paired"}
                require_keys(where, c, needed, NOT_COMPARED["cell"])
                paired_names, zero_names = expected_names(
                    config, rn, c["target_layer"])
                require(set(c["paired"]) == paired_names,
                        f"{where}: paired names {sorted(c['paired'])}, "
                        f"expected {sorted(paired_names)}")
                found = set(c.get("zero_overlap_paired", {}))
                require(found == zero_names,
                        f"{where}: zero_overlap_paired names {sorted(found)}, "
                        f"expected {sorted(zero_names)}")
                require(len(sel) == len(ctrl),
                        f"{where}: {len(sel)} cell rows, {len(ctrl)} expected")
                own = set(groups[(seed, rn, ck)][0]["scores"])
                names = own | {"deranged", "no_message"}
                t = f"mean_only/{c['target_layer']}"
                zero = [r for r in sel if r["content_overlap"] == 0]
                entries = c["conditions"]
                table("cell_conditions", where, entries, sel, names)
                if "zero_overlap_only" in needed:
                    extra = {t} if rn == "lexical_paraphrase" else set()
                    table("zero_overlap_conditions", where,
                          c["zero_overlap_only"], zero, names | extra)
                for name, v in c["paired"].items():
                    if name == "paraphrase_minus_clean":
                        clean = collections.defaultdict(list)
                        for r in groups[(seed, "lexical_clean", ck)]:
                            s = r["scores"]["intact"]
                            clean[r["concept"]].append(
                                (s["correct"], s["logp_correct"]))
                        para = collections.Counter(r["concept"] for r in sel)

                        def delta(r, clean=clean, para=para):
                            s = r["scores"]["intact"]
                            d = clean[r["concept"]]
                            return [x - sum(y[i] for y in d) / len(d)
                                    for i, x in enumerate(
                                        (s["correct"], s["logp_correct"]))]

                        require(set(clean) == set(para),
                                f"{where}: clean and paraphrase concepts")
                    elif name == "bag_minus_last":
                        delta = diff("keyword_map/bag", "keyword_map")
                    else:
                        delta = diff("intact", name)
                    # per-baseline entries are keyed by unit, the two
                    # named contrasts are stored bare
                    if name not in ("bag_minus_last",
                                    "paraphrase_minus_clean"):
                        require_keys(f"{where}/{name}", v, {"concept"})
                        v = v["concept"]
                    contrast("paired", f"{where}/{name}", v, sel, delta)
                for name, v in c.get("zero_overlap_paired", {}).items():
                    contrast("zero_overlap_paired", f"{where}/{name}", v,
                             zero, diff("intact", name))
                if rn == "seen_descriptions":
                    check("seen_positive_control", where,
                          ps["seen_positive_control_passed"],
                          stats(sel, "intact")["accuracy"] >= 0.9)
    unread = [k for k, v in groups.items() if v and k not in seen_groups]
    require(not unread, f"rows without a summary entry: {unread[:5]}")
    require(not bad, f"{len(bad)} mismatch(es) in "
            f"{sum(checked.values())} summary entries; first: "
            + " | ".join(bad[:3]))
    return dict(checked)


# ---- cross-check against full8 --------------------------------------
def with_first_site(summary, first_site):
    """The summary with the site of its seen-description control cell."""
    return dict(summary,
                config=dict(summary["config"], first_site=first_site))


def sender_of(summary):
    sites = summary["config"]["sites"]
    layers = summary["config"]["sender_layers"]
    require(sites and len(sites) == 1 and len(layers) == 1,
            f"expected one sender site and block, got {sites} {layers}")
    return sites[0], layers[0]


def reads_run_state(r):
    return "site" in r and r["regime"] != "seen_descriptions"


def row_key(r):
    return (r["seed"], r["regime"], r["fold"], r["concept"], r["frame"],
            str(r.get("target_layer", "")))


def compare_rows(rows, ref_rows):
    mine = {row_key(r): r for r in rows}
    ref = {row_key(r): r for r in ref_rows}
    require(len(mine) == len(rows) and len(ref) == len(ref_rows),
            "duplicate row keys")
    require(mine.keys() == ref.keys(), "row keys differ from full8")
    count = collections.Counter()
    lens_keys = {field: set() for field in LENS}
    for k, a in mine.items():
        b = ref[k]
        skip = set(LENS)
        if reads_run_state(a):
            skip |= {"scores", "site", "sender_layer"}
            require(a["scores"].keys() == b["scores"].keys(),
                    f"row {k}: conditions differ from full8")
            count["metadata_identical_scores_reported"] += 1
        else:
            count["identical_including_scores"] += 1
        require(a.keys() == b.keys(), f"row {k}: fields differ from full8")
        for field in a.keys() - skip:
            require(a[field] == b[field],
                    f"row {k}: field {field} differs from full8")
        for field in LENS:
            common = a[field].keys() & b[field].keys()
            require(common, f"row {k}: no common key in {field}")
            for key in common:
                require(a[field][key] == b[field][key],
                        f"row {k}: {field} {key} differs from full8")
            lens_keys[field] |= common
    return dict(count), {f: sorted(v) for f, v in lens_keys.items()}


def differing_modules(code, ref_code):
    out = sorted(k for k in set(code) | set(ref_code)
                 if code.get(k) != ref_code.get(k))
    imported = sorted(set(out) & IMPORTED)
    require(not imported, f"imported modules differ from full8: {imported}")
    return out


def add_sites(out, run_site, first_site):
    """Add the sender site to every make_cells13 cell key."""
    def key(regime, ck):
        if not ck.startswith("S"):
            return ck
        layer, rest = ck.split("/", 1)
        at = first_site if regime == "seen_descriptions" else run_site
        return f"{layer}@{at}/{rest}"

    for name in ("tables", "paired_over_concepts", "extra"):
        out[name] = {
            tag: {key(tag, ck): v for ck, v in cells.items()}
            for tag, cells in out[name].items()}
    name = "paraphrase_minus_clean_intact_accuracy"
    out[name] = {
        subset: {key("lexical_paraphrase", ck): v for ck, v in cells.items()}
        for subset, cells in out[name].items()}
    by_seed = {}
    for k, v in out["correct_and_n_by_seed"].items():
        regime, rest = k.split("/", 1)
        by_seed[f"{regime}/{key(regime, rest)}"] = v
    out["correct_and_n_by_seed"] = by_seed
    name = "keyword_inner_best_word_by_fold"
    out[name] = {key("lexical_clean", k): v for k, v in out[name].items()}


def compare_cells(d, ref, block, ref_block):
    done = []

    def same(name, a, b):
        require(a == b, f"cell {name} differs from full8")
        done.append(name)

    for key in ("bag_versus_description", "forwards", "items",
                "lexical_clean_fitted_concepts_per_fold", "lexical_concepts",
                "lexical_groups_by_seed", "rows",
                "paraphrase_content_overlap_histogram",
                "same_final_word_rows", "seen_positive_control_passed"):
        same(key, d[key], ref[key])
    require(d["tables"].keys() == ref["tables"].keys(), "table names differ")
    for rn in sorted(d["tables"]):
        same(f"tables/{rn}/controls", d["tables"][rn]["controls"],
             ref["tables"][rn]["controls"])
    same("tables/seen_descriptions", d["tables"]["seen_descriptions"],
         ref["tables"]["seen_descriptions"])

    def shared(t):
        return {k: v for k, v in t["correct_and_n_by_seed"].items()
                if "/controls/" in k or k.startswith("seen_descriptions/")}

    same("correct_and_n_by_seed/{controls,seen_descriptions}", shared(d),
         shared(ref))
    for tag, cells in sorted(d["paired_over_concepts"].items()):
        for ck in sorted(cells):
            target = ck.split("/")[1]
            a, b = f"S{block}/{target}", f"S{ref_block}/{target}"
            name = "mean_only_minus_no_message"
            same(f"paired_over_concepts/{tag}/{target}/{name}",
                 cells[a][name],
                 ref["paired_over_concepts"][tag][b][name])
            x, y = d["extra"][tag][a], ref["extra"][tag][b]
            for n in ("n", "no_message", "mean_only"):
                same(f"extra/{tag}/{target}/not_A_rows/{n}",
                     x["not_A_rows"][n], y["not_A_rows"][n])

            def by_type(e):
                return {ty: {n: v[n] for n in ("no_message", "mean_only")}
                        for ty, v in e["correct_by_type"].items()}

            same(f"extra/{tag}/{target}/correct_by_type/no_message,mean_only",
                 by_type(x), by_type(y))
    return done


def side_by_side(rows, ref_rows):
    ref = {row_key(r): r for r in ref_rows}
    cells = collections.defaultdict(list)
    for r in rows:
        if reads_run_state(r):
            pair = (r, ref[row_key(r)])
            target = str(r["target_layer"])
            cells[(r["regime"], target)].append(pair)
            if (r["regime"] == "lexical_paraphrase"
                    and r["content_overlap"] == 0):
                cells[(r["regime"] + "_zero_overlap", target)].append(pair)
    rng = random.Random(SEED)
    out = {}
    for (tag, target), pairs in sorted(cells.items()):
        names = sorted(pairs[0][0]["scores"]) + ["deranged"]
        block = out.setdefault(tag, {}).setdefault(target, {})
        for name in names:
            sides = {}
            for i, side in enumerate(("site9", "full8")):
                v = stats([p[i] for p in pairs], name)
                del v["accuracy_by_correct_label"]
                sides[side] = v
            keys = [f"deranged/{k}" for k in range(4)] \
                if name == "deranged" else [name]
            diff = {}
            for metric in ("correct", "logp_correct"):
                acc = collections.defaultdict(lambda: [0.0, 0])
                for a, b in pairs:
                    for k in keys:
                        acc[a["concept"]][0] += (a["scores"][k][metric]
                                                 - b["scores"][k][metric])
                        acc[a["concept"]][1] += 1
                diff["accuracy" if metric == "correct" else metric] = \
                    base.boot(acc, rng)
            sides["site9_minus_full8"] = diff
            block[name] = sides
    return out


def main():
    require(len(sys.argv) in (4, 7), "expected 3 or 6 arguments")
    summary_path, rows_path, out_path = sys.argv[1:4]
    summary, rows = load(summary_path, rows_path)
    site, block = sender_of(summary)
    require(all(r["site"] == site and r["sender_layer"] == block
                for r in rows if reads_run_state(r)),
            "cell rows do not carry the summary's site and block")
    smoke = summary["config"]["smoke"]
    require(len(sys.argv) == 7 or smoke, "full8 files are required")
    first_site = next(iter(summary["site_definitions"]))
    checked = recount(with_first_site(summary, first_site), rows)

    inputs = [summary_path, rows_path, *sys.argv[4:], base.__file__,
              os.path.abspath(__file__)]
    with tempfile.TemporaryDirectory(
            dir=os.path.dirname(os.path.abspath(out_path))) as tmp:
        out = derive(summary_path, rows_path, tmp)
        require(out["recount"]["mismatches"] == 0, "make_cells13 mismatch")
        reference = None
        if len(sys.argv) == 7:
            ref_summary_path, ref_rows_path, ref_cells_path = sys.argv[4:]
            ref_summary, ref_rows = load(ref_summary_path, ref_rows_path)
            ref_site, ref_block = sender_of(ref_summary)
            require((site, block) != (ref_site, ref_block),
                    "run has the sender state of the reference")
            ignored = ("sender_layers", "sites", "out", "rows_out")
            a, b = ({k: v for k, v in s["config"].items() if k not in ignored}
                    for s in (summary, ref_summary))
            require(a == b, "config differs from full8 beyond sender state: "
                    + str(sorted(k for k in set(a) | set(b)
                                 if a.get(k) != b.get(k))))
            for key in ("items", "frames", "tokenizer_sha256", "models"):
                require(summary[key] == ref_summary[key],
                        f"{key} differs from full8")
            ref_checked = recount(
                with_first_site(ref_summary, first_site), ref_rows)
            require(checked == ref_checked,
                    "entry counts by kind differ from full8: run "
                    f"{checked}, full8 {ref_checked}")
            differing = differing_modules(summary["code_sha256"],
                                          ref_summary["code_sha256"])
            ref = derive(ref_summary_path, ref_rows_path, tmp)
            with open(ref_cells_path) as f:
                published = json.load(f)
            require(close(published, ref),
                    "full8 raw files do not give the full8 cells")
            row_counts, lens_keys = compare_rows(rows, ref_rows)
            compared = compare_cells(out, ref, block, ref_block)
            reference = {
                "site": ref_site, "sender_block": ref_block,
                "code_sha256": ref_summary["code_sha256"],
                "published_cells_reproduced": True,
                "rows_compared": row_counts,
                "recount_by_kind": ref_checked,
                "lens_keys_compared": lens_keys,
                "blocks_implied_by_identical_rows": {
                    "note": "named blocks of the output equal to full8; "
                            "they follow from the identical rows and are "
                            "not independent checks",
                    "blocks": compared}}
            out["code_files_differing"] = differing
            out["sender_state_vs_full8"] = side_by_side(rows, ref_rows)

    add_sites(out, site, first_site)
    out.update(
        smoke=smoke,
        site=site, sender_block=block, code_sha256=summary["code_sha256"],
        reference=reference,
        inputs={os.path.basename(p): base.sha(p) for p in inputs},
        recount={"rows_read": len(rows),
                 "summary_entries_checked": sum(checked.values()),
                 "by_kind": checked, "mismatches": 0})
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
        f.write("\n")
    print("rows", len(rows), "summary entries compared",
          sum(checked.values()), "-", 0, "mismatch")
    print("by kind", checked)
    if reference:
        print("full8 rows", reference["rows_compared"])
        print("code files differing", out["code_files_differing"])


if __name__ == "__main__":
    main()
