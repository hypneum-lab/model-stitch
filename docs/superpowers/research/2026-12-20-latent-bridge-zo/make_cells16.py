"""Not-A floors of sections 2j to 2m, under both definitions in use.

The floor is the expected number of correct answers, on the rows whose
correct label is not A, of an answerer that ignores the row and keeps a
given set of predicted-label shares. Take a set of rows S (one regime,
site, sender block, target, seed or all seeds pooled) and one condition.
N = |S|; g_l = rows of S whose correct label is l; M = N - g_A;
p_l = rows of S where the condition predicts l; q_l = the same count
restricted to the M rows whose correct label is not A.

    floor_shares_all_rows   = sum over l in {B, C, D} of (p_l / N) * g_l
    floor_shares_not_A_rows = sum over l in {B, C, D} of (q_l / M) * g_l

rate_* is the floor divided by M. A pooled entry takes its counts over
the pooled rows; it is not computed as the sum of the per-seed floors.

Published originals, each of which this script must reproduce:
2j (make_cells10.py)  rate (1 - p_A / N) / 3, which is rate_shares_all_rows
                      when g_B = g_C = g_D (checked);
2k (make_cells11.py)  floor_shares_all_rows;
2l (make_cells12.py)  floor_shares_not_A_rows;
2m (make_cells13.py)  floor_shares_not_A_rows.

Every score of every row read must have correct equal to
(predicted_label == correct_label); a row that does not raises.

The not-A row counts and correct counts recounted from the per-row files
are compared with the existing cells files wherever those hold them;
other entries have no counterpart there. The first 12 differences are
printed and the script exits 1 without writing the output.

Usage: make_cells16.py <rows dir> <cells dir> <out json>
       make_cells16.py --self-test <rows dir> <cells dir>
The output file must not exist. The self-test runs the derivation on the
real inputs (must exit 0), then on temporary copies with one injected
fault each (each must exit 1 on the expected mismatch or error). The
copies are made under the current directory.
"""
import collections
import gzip
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

LABELS = "ABCD"
SEEDS = (0, 1, 2, 3, 4)
# section: (per-row file, existing cells file)
INPUTS = {
    "2j": ("concept_bridge-full7-category-rows-20261221.jsonl.gz",
           "cells-concept-category-holdout.json"),
    "2k": ("concept_bridge-full7-described-rows-20261221.jsonl.gz",
           "cells-concept-described-lexical.json"),
    "2l": ("concept_bridge-full8-category-rows-20261222.jsonl.gz",
           "cells-concept-category-lexicon.json"),
    "2m": ("concept_bridge-full8-described-rows-20261222.jsonl.gz",
           "cells-concept-described-words.json"),
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Checks:
    def __init__(self):
        self.done = collections.Counter()
        self.bad = []

    def equal(self, kind, where, published, recounted):
        self.done[kind] += 1
        if isinstance(published, float) or isinstance(recounted, float):
            ok = math.isclose(published, recounted, rel_tol=0, abs_tol=1e-9)
        else:
            ok = published == recounted
        if not ok:
            self.bad.append((kind, where, "published", published,
                             "recounted", recounted))


def join_rows(path, section):
    """Cell rows with the control scores of the same test row merged in."""
    ident = (("seed", "regime", "fold", "exemplar", "frame")
             if section in ("2j", "2l") else
             ("seed", "regime", "fold", "concept", "variant", "frame"))
    controls, cell_rows = {}, []
    with gzip.open(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            if "regime" not in r:
                continue
            for name, s in r["scores"].items():
                if bool(s["correct"]) != (s["predicted_label"]
                                          == r["correct_label"]):
                    raise ValueError(f"inconsistent correct flag {name}")
            key = tuple(r[n] for n in ident)
            if "site" in r:
                cell_rows.append((key, r))
            elif key in controls:
                raise ValueError(f"duplicate control row {path} {key}")
            else:
                controls[key] = r
    cells = collections.defaultdict(dict)
    for key, r in cell_rows:
        c = controls.get(key)
        if (c is None or c["candidates"] != r["candidates"]
                or c["correct_label"] != r["correct_label"]):
            raise ValueError(f"no matching control row {path} {key}")
        cell = (r["regime"], r["site"], r["sender_layer"],
                str(r["target_layer"]))
        if key in cells[cell]:
            raise ValueError(f"duplicate cell row {path} {key}")
        scores = dict(c["scores"])
        scores.update(r["scores"])
        cells[cell][key] = (r["seed"], r["correct_label"],
                            r.get("content_overlap"), scores)
    return cells


def entry(rows, name):
    """Counts and both floors of one condition over one set of rows."""
    gold, p, q = (collections.Counter() for _ in range(3))
    hit = 0
    for _, label, _, scores in rows:
        s = scores[name]
        gold[label] += 1
        p[s["predicted_label"]] += 1
        if label != "A":
            q[s["predicted_label"]] += 1
            hit += bool(s["correct"])
    n = len(rows)
    m = n - gold["A"]
    all_rows = sum(p[x] * gold[x] for x in "BCD") / n
    not_a = sum(q[x] * gold[x] for x in "BCD") / m
    return {"n": n, "not_A_rows": m, "not_A_correct": hit,
            "correct_labels": [gold[x] for x in LABELS],
            "predicted_all_rows": [p[x] for x in LABELS],
            "predicted_not_A_rows": [q[x] for x in LABELS],
            "floor_shares_all_rows": all_rows,
            "floor_shares_not_A_rows": not_a,
            "rate_shares_all_rows": all_rows / m,
            "rate_shares_not_A_rows": not_a / m}


def by_seed(rows, name):
    out = {str(s): entry([v for v in rows if v[0] == s], name)
           for s in SEEDS}
    out["pooled"] = entry(rows, name)
    return out


def section_2j(cells, old, chk):
    res = {}
    table = old["held_out_categories_by_correct_label"]
    seen = set()
    for cell, rows in sorted(cells.items()):
        if cell[0] != "held_out_categories":
            continue
        short = f"S{cell[2]}|T{cell[3]}"
        rows = list(rows.values())
        key = "{}|{}|S{}|T{}".format(*cell)
        res[key] = {}
        for source in (short, "controls"):
            for name, published in table[source].items():
                seen.add((source, name))
                e = res[key][name] = by_seed(rows, name)
                chk.equal("seeds", (key, name), sorted(published),
                          [str(s) for s in SEEDS])
                for s, v in published.items():
                    where = ("2j", key, name, s)
                    chk.equal("not_A_correct", where, v["notA"][0],
                              e[s]["not_A_correct"])
                    chk.equal("not_A_rows", where, v["notA"][1],
                              e[s]["not_A_rows"])
        for s, v in old["intact_A_share"][short].items():
            x = res[key]["intact"][s]
            where = ("2j", key, "intact", s)
            chk.equal("predicted_A", where, v["predicted_A"],
                      [x["predicted_all_rows"][0], x["n"]])
            rate = (1 - x["predicted_all_rows"][0] / x["n"]) / 3
            chk.equal("published_floor", where,
                      v["not_A_rate_if_category_ignored"], round(rate, 4))
            chk.equal("balanced_B_C_D", where,
                      len(set(x["correct_labels"][1:])), 1)
            chk.equal("rate_2j_is_all_rows", where, rate,
                      x["rate_shares_all_rows"])
    chk.equal("cells", "2j", sorted(k for k in table),
              sorted({s for s, _ in seen}))
    return res


def section_2k(cells, old, chk):
    res = {}
    for cell, rows in sorted(cells.items()):
        if cell[0] == "seen_descriptions":
            continue
        key = "{}|{}|S{}|T{}".format(*cell)
        rows = list(rows.values())
        published = old["cells"][key]
        names = sorted(rows[0][3])
        res[key] = {name: by_seed(rows, name) for name in names}
        for s, v in published.items():
            if s == "pooled_by_type":
                continue
            where = ("2k", key, s)
            chk.equal("conditions", where, sorted(v["not_A_correct"]), names)
            for name in names:
                chk.equal("not_A_correct", where + (name,),
                          v["not_A_correct"].get(name, 0),
                          res[key][name][s]["not_A_correct"])
            intact = res[key]["intact"][s]
            chk.equal("not_A_rows", where, v["not_A_rows"],
                      intact["not_A_rows"])
            chk.equal("published_floor", where,
                      v["not_A_label_marginal_expected_correct"],
                      round(intact["floor_shares_all_rows"], 4))
    chk.equal("cells", "2k", sorted(old["cells"]), sorted(res))
    return res


def section_2l_2m(section, cells, tables, chk):
    """tables: {regime tag: {"S<block>/<target>": {"not_A_rows": ...}}}."""
    res = {}
    for tag, table in sorted(tables.items()):
        zero = tag.endswith("_zero_overlap")
        regime = tag[:-len("_zero_overlap")] if zero else tag
        found = []
        for cell, joined in sorted(cells.items()):
            if cell[0] != regime:
                continue
            ck = f"S{cell[2]}/{cell[3]}"
            found.append(ck)
            published = table[ck]["not_A_rows"]
            rows = [v for v in joined.values() if not zero or v[2] == 0]
            key = "{}|{}|S{}|T{}".format(tag, *cell[1:])
            res[key] = {}
            for name, v in published.items():
                if name == "n":
                    continue
                raw = (name if name in rows[0][3]
                       else f"{name}/{cell[3]}")
                e = res[key][name] = by_seed(rows, raw)
                x = e["pooled"]
                where = (section, key, name, "pooled")
                chk.equal("not_A_rows", where, published["n"],
                          x["not_A_rows"])
                chk.equal("not_A_correct", where, v["correct"],
                          x["not_A_correct"])
                chk.equal("published_floor", where,
                          v["label_marginal_expected_correct"],
                          x["floor_shares_not_A_rows"])
        chk.equal("cells", (section, tag), sorted(table), sorted(found))
    return res


def summarise(sections):
    """Ranges over cells as the note quotes them, rounded to 2 decimals."""
    def span(sec, regime, name, seeds, field):
        v = [c[name][s][field] for k, c in sections[sec].items()
             if k.split("|")[0] == regime for s in seeds]
        return [round(min(v), 2), round(max(v), 2), len(v)]

    def per_cell(sec, regime, name, field):
        return {k: round(c[name]["pooled"][field], 2)
                for k, c in sections[sec].items()
                if k.split("|")[0] == regime}

    out = {"2j": {}, "2k": {}, "2l": {}, "2m": {}}
    seeds = [str(s) for s in SEEDS]
    for field in ("not_A_correct", "rate_shares_all_rows",
                  "rate_shares_not_A_rows", "floor_shares_all_rows",
                  "floor_shares_not_A_rows"):
        out["2j"][field] = span("2j", "held_out_categories", "intact",
                                seeds, field)
    fields = ("not_A_correct", "floor_shares_all_rows",
              "floor_shares_not_A_rows")
    for field in fields:
        for regime in ("lexical_clean", "lexical_matched"):
            out["2k"].setdefault(regime, {})[field] = {
                "range": span("2k", regime, "intact", ["pooled"], field),
                "cells": per_cell("2k", regime, "intact", field)}
        for name in ("intact", "lexicon_bridge"):
            out["2l"].setdefault(name, {})[field] = span(
                "2l", "held_out_categories", name, ["pooled"], field)
        for regime, names in (
                ("lexical_clean", ("intact", "keyword_map/bag",
                                   "keyword_map", "keyword_map/target")),
                ("lexical_paraphrase", ("intact",))):
            for name in names:
                out["2m"].setdefault(regime, {}).setdefault(name, {})[
                    field] = per_cell("2m", regime, name, field)
    # how often intact exceeds each floor, entry by entry
    above = {}
    for sec, cells in sections.items():
        for key, c in cells.items():
            for name, entries in c.items():
                for s, e in entries.items():
                    a, b = (e["not_A_correct"] > e[f] for f in
                            ("floor_shares_all_rows",
                             "floor_shares_not_A_rows"))
                    if a != b:
                        above.setdefault(sec, []).append(
                            [key, name, s, e["not_A_correct"],
                             round(e["floor_shares_all_rows"], 2),
                             round(e["floor_shares_not_A_rows"], 2)])
    out["entries_above_one_floor_only"] = above
    return out


def dump(x, depth=0):
    """JSON with sorted keys, one condition entry per line."""
    if not isinstance(x, dict) or "not_A_rows" in x:
        return json.dumps(x, sort_keys=True)
    pad = " " * (depth + 1)
    body = ",\n".join(f"{pad}{json.dumps(k)}: {dump(x[k], depth + 1)}"
                      for k in sorted(x))
    return "{\n" + body + "\n" + " " * depth + "}"


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    return round(x, 4) if isinstance(x, float) else x


def derive(rows_dir, cells_dir, out_path):
    if os.path.exists(out_path):
        sys.exit("refusing to overwrite an existing output file: "
                 + os.path.basename(out_path))
    chk, sections, sources = Checks(), {}, {}
    for sec, (rows_name, cells_name) in INPUTS.items():
        rows_path = os.path.join(rows_dir, rows_name)
        cells_path = os.path.join(cells_dir, cells_name)
        with open(cells_path) as f:
            old = json.load(f)
        sources[sec] = {"rows_file": rows_name, "rows_sha256": sha(rows_path),
                        "cells_file": cells_name,
                        "cells_sha256": sha(cells_path)}
        chk.equal("rows_sha256", sec,
                  old.get("source", old.get("sources"))["rows_sha256"],
                  sources[sec]["rows_sha256"])
        cells = join_rows(rows_path, sec)
        if sec == "2j":
            sections[sec] = section_2j(cells, old, chk)
        elif sec == "2k":
            sections[sec] = section_2k(cells, old, chk)
        elif sec == "2l":
            sections[sec] = section_2l_2m(
                sec, cells,
                {"held_out_categories": old["held_out_categories_extra"]},
                chk)
        else:
            sections[sec] = section_2l_2m(sec, cells, old["extra"], chk)
    for m in chk.bad[:12]:
        print("MISMATCH", *m)
    total = sum(chk.done.values())
    print("comparisons", total, "mismatches", len(chk.bad))
    print("comparisons by kind", dict(sorted(chk.done.items())))
    if chk.bad or not total:
        print("mismatches by kind",
              dict(collections.Counter(m[0] for m in chk.bad)))
        sys.exit(1)
    summary = summarise(sections)
    out = {
        "definitions": {
            "floor_shares_all_rows":
                "sum over l in BCD of (p_l / N) * g_l; p_l predicted and "
                "g_l correct labels over all N rows of the entry",
            "floor_shares_not_A_rows":
                "sum over l in BCD of (q_l / M) * g_l; q_l predicted "
                "labels over the M rows whose correct label is not A",
            "rate": "floor / M",
            "label_count_lists": "ordered A, B, C, D"},
        "script_sha256": sha(os.path.abspath(__file__)),
        "sources": sources,
        "recount": {"comparisons": total, "mismatches": 0,
                    "by_kind": dict(chk.done)},
        "summary": summary,
        "cells": rounded(sections),
    }
    with open(out_path, "x") as f:
        f.write(dump(out) + "\n")
    for k, v in sorted(sources.items()):
        print(k, "rows", v["rows_sha256"], "cells", v["cells_sha256"])
    print("cells", {k: len(v) for k, v in sorted(sections.items())})
    print("summary", json.dumps(summary, sort_keys=True))


def edit_rows(path, pick, change):
    """Rewrite a gzip JSONL copy, altering the first row that pick accepts."""
    tmp, done = path + ".new", False
    with gzip.open(path, "rt") as f, gzip.open(tmp, "wt",
                                               compresslevel=1) as g:
        for line in f:
            if not done:
                r = json.loads(line)
                if "regime" in r and pick(r):
                    r = change(r)
                    line = "" if r is None else json.dumps(r) + "\n"
                    done = True
            g.write(line)
    if not done:
        sys.exit("self-test FAILED: no row to change")
    os.replace(tmp, path)


def intact(r, regime, correct):
    return (r["regime"] == regime and "site" in r
            and r["correct_label"] != "A"
            and r["scores"]["intact"]["correct"] == correct)


def fault_correct(rows_dir, cells_dir):
    def change(r):
        s = r["scores"]["intact"]
        s["predicted_label"], s["correct"] = "A", False
        return r
    edit_rows(os.path.join(rows_dir, INPUTS["2k"][0]),
              lambda r: intact(r, "lexical_clean", True), change)


def fault_label(rows_dir, cells_dir):
    # correctness unchanged, so only the floor can give it away
    def change(r):
        s = r["scores"]["intact"]
        s["predicted_label"] = ("A" if s["predicted_label"] != "A" else
                                next(x for x in "BCD"
                                     if x != r["correct_label"]))
        return r
    edit_rows(os.path.join(rows_dir, INPUTS["2l"][0]),
              lambda r: intact(r, "held_out_categories", False), change)


def fault_dropped(rows_dir, cells_dir):
    edit_rows(os.path.join(rows_dir, INPUTS["2j"][0]),
              lambda r: intact(r, "held_out_categories", False),
              lambda r: None)


def fault_published(rows_dir, cells_dir):
    path = os.path.join(cells_dir, INPUTS["2m"][1])
    with open(path) as f:
        d = json.load(f)
    cell = d["extra"]["lexical_clean"]["S21/0"]["not_A_rows"]["intact"]
    cell["label_marginal_expected_correct"] += 0.5
    with open(path, "w") as f:
        json.dump(d, f)


def fault_flag(rows_dir, cells_dir):
    # a predicted label changes, its correct flag does not; the recorded
    # sha256 is updated too, so that only the consistency check can see it
    def change(r):
        r["scores"]["shuffled_fit"]["predicted_label"] = r["correct_label"]
        return r
    rows_name, cells_name = INPUTS["2k"]
    rows_path = os.path.join(rows_dir, rows_name)
    edit_rows(rows_path,
              lambda r: (r["regime"] == "lexical_clean" and "site" in r
                         and not r["scores"]["shuffled_fit"]["correct"]),
              change)
    path = os.path.join(cells_dir, cells_name)
    with open(path) as f:
        d = json.load(f)
    d["source"]["rows_sha256"] = sha(rows_path)
    with open(path, "w") as f:
        json.dump(d, f)


def self_test(rows_dir, cells_dir):
    faults = [(None, None),
              (fault_correct, "MISMATCH not_A_correct "),
              (fault_label, "MISMATCH published_floor "),
              (fault_dropped, "MISMATCH not_A_rows "),
              (fault_published, "MISMATCH published_floor "),
              (fault_flag, "ValueError: inconsistent correct flag")]
    failed = 0
    for fault, expected in faults:
        with tempfile.TemporaryDirectory(dir=os.getcwd()) as tmp:
            r, c = os.path.join(tmp, "rows"), os.path.join(tmp, "cells")
            out = os.path.join(tmp, "out.json")
            os.mkdir(r)
            os.mkdir(c)
            for rows_name, cells_name in INPUTS.values():
                shutil.copyfile(os.path.join(rows_dir, rows_name),
                                os.path.join(r, rows_name))
                shutil.copyfile(os.path.join(cells_dir, cells_name),
                                os.path.join(c, cells_name))
            if fault:
                fault(r, c)
            p = subprocess.run(
                [sys.executable, "-I", os.path.abspath(__file__), r, c, out],
                capture_output=True, text=True)
            if fault:
                ok = (p.returncode == 1 and expected in p.stdout + p.stderr
                      and not os.path.exists(out))
            else:
                ok = p.returncode == 0 and os.path.exists(out)
            failed += not ok
            name = fault.__name__ if fault else "unchanged inputs"
            print("self-test", name, "passed" if ok else "FAILED",
                  "- exit code", p.returncode)
            for line in p.stdout.splitlines():
                if line.startswith(("MISMATCH", "comparisons ",
                                    "mismatches by")):
                    print("   ", line[:200])
            if p.stderr:
                print(p.stderr.strip().splitlines()[-1][:200])
    print("self-test", "FAILED" if failed else "passed",
          "-", len(faults) - 1, "injected faults")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: see the module docstring")
    if sys.argv[1] == "--self-test":
        self_test(sys.argv[2], sys.argv[3])
    derive(*sys.argv[1:4])
