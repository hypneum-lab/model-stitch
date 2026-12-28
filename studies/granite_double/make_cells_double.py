"""Recount the complete Granite D1 row archive into paired descriptive cells.

This module intentionally uses only the standard library.  It does not fit a
model, test a hypothesis, or assign a scientific verdict.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

COLORS = ("red", "blue", "green", "yellow", "black", "white")
PAIRS = tuple((i, (i + offset) % 6) for offset in range(1, 6) for i in range(6))
SOURCES = ("delimiter_token", "second_colour_token", "two_slot", "two_slot_positional")
CONDITIONS = ("intact", "swapped", "deranged")
DIRECT = (
    "full_text",
    "full_text_sender_order",
    "no_message",
    "native_R0",
    "text_first_only",
    "text_second_only",
)
STRATA = ("both_new", "noun_new", "template_new", "familiar")
LABELS = ("A", "B", "C", "D")
EXPECTED_ROWS = 111_360


def fail(message):
    raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def matching(fold):
    return [(5, fold)] + [((fold + j) % 5, (fold - j) % 5) for j in (1, 2)]


def factors(context):
    return context % 4, (context // 4 + context % 4) % 4


def stratum(context, n, t):
    noun, template = factors(context)
    if noun == n and template == t:
        return "both_new"
    if noun == n:
        return "noun_new"
    if template == t:
        return "template_new"
    return "familiar"


def expected_fit(fold, n, t):
    held = {PAIRS.index(edge) for edge in matching(fold)}
    held |= {PAIRS.index(edge[::-1]) for edge in matching(fold)}
    train_contexts, test_contexts = [], []
    for context in range(32):
        noun, template = factors(context)
        if noun != n and template != t:
            train_contexts.append(context)
        if (noun - n) % 4 < 2 and (template - t) % 4 < 2:
            test_contexts.append(context)
    return {
        "fold": fold,
        "n": n,
        "t": t,
        "test_pairs": sorted(held),
        "train_pairs": [i for i in range(30) if i not in held],
        "train_contexts": train_contexts,
        "test_contexts": test_contexts,
    }


def validate_design(design):
    if design.get("colors") != list(COLORS):
        fail("design: couleurs absentes, réordonnées ou inattendues")
    if design.get("seeds") != [28101, 28102] or design.get("alpha") != 0.001:
        fail("design: graines ou pénalité différentes du plan")
    fits = design.get("fits")
    if not isinstance(fits, list) or len(fits) != 80:
        fail("design: attendu exactement 80 ajustements")
    by_fit = {}
    for fit in fits:
        key = (fit.get("fold"), fit.get("n"), fit.get("t"))
        if key in by_fit or any(not isinstance(x, int) for x in key):
            fail("design: identifiant d'ajustement dupliqué ou invalide")
        fold, n, t = key
        if not (0 <= fold < 5 and 0 <= n < 4 and 0 <= t < 4):
            fail(f"design: facteur hors limites {key}")
        expected = expected_fit(fold, n, t)
        for field in ("train_pairs", "test_pairs", "train_contexts", "test_contexts"):
            if fit.get(field) != expected[field]:
                fail(f"design: {field} ne correspond pas au plan pour {key}")
        by_fit[key] = fit

    queries = design.get("queries")
    if not isinstance(queries, list) or len(queries) != 3840:
        fail("design: attendu 1 920 questions par graine")
    qmap = {}
    for q in queries:
        seed, pid, obj = q.get("seed"), q.get("profile_id"), q.get("object_index")
        if seed not in design["seeds"] or not isinstance(pid, int) or not 0 <= pid < 960:
            fail("design: graine ou profil de question invalide")
        if obj not in (0, 1) or (seed, pid, obj) in qmap:
            fail("design: question dupliquée ou objet invalide")
        if not isinstance(q.get("question_template"), int) or q["question_template"] not in (0, 1):
            fail("design: gabarit de question invalide")
        menu = q.get("candidates")
        if (
            not isinstance(menu, list)
            or len(menu) != 4
            or len(set(menu)) != 4
            or not set(menu) <= set(COLORS)
        ):
            fail("design: menu de réponses invalide")
        donor = q.get("deranged_id")
        if not isinstance(donor, int) or not 0 <= donor < 960 or donor % 32 != pid % 32:
            fail("design: donneur désapparié invalide")
        p, ctx = divmod(pid, 32)
        dp = donor // 32
        if dp == p or not set(PAIRS[p]).isdisjoint(PAIRS[dp]):
            fail("design: le donneur doit venir d'une autre arête disjointe")
        if set(menu) != {COLORS[k] for k in (*PAIRS[p], *PAIRS[dp])}:
            fail("design: le menu doit contenir exactement les deux paires candidates")
        fold = next(
            f
            for f in range(5)
            if set(PAIRS[p]) in [set(edge) for edge in matching(f)]
            or set(PAIRS[p]) in [set(edge[::-1]) for edge in matching(f)]
        )
        matching_edges = {frozenset(edge) for edge in matching(fold)}
        if frozenset(PAIRS[dp]) not in matching_edges or frozenset(PAIRS[dp]) == frozenset(
            PAIRS[p]
        ):
            fail("design: le donneur doit être une autre arête du même couplage")
        qmap[seed, pid, obj] = q
    if len(qmap) != 3840:
        fail("design: couverture de questions incomplète")

    for seed in design["seeds"]:
        for pair in range(30):
            for context in range(32):
                qs = [qmap[seed, pair * 32 + context, obj] for obj in (0, 1)]
                if qs[0]["candidates"] != qs[1]["candidates"]:
                    fail("design: les deux objets n'ont pas le même menu")
                if qs[0]["deranged_id"] != qs[1]["deranged_id"]:
                    fail("design: donneurs incohérents entre objets")
                reverse = PAIRS.index(PAIRS[pair][::-1])
                for twin in (
                    reverse * 32 + context,
                    pair * 32 + (context + 16 if context < 16 else context - 16),
                ):
                    for obj in (0, 1):
                        original = qmap[seed, pair * 32 + context, obj]
                        permuted = qmap[seed, twin, obj]
                        if original["candidates"] != permuted["candidates"]:
                            fail("design: menus de jumeaux permutés différents")
                        if original["question_template"] != permuted["question_template"]:
                            fail("design: questions de jumeaux permutés différentes")
    return by_fit, qmap


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                fail(f"ligne {line_no}: JSON invalide: {exc}")
            if not isinstance(row, dict):
                fail(f"ligne {line_no}: objet JSON attendu")
            yield row


def validate_answer(row, q, where):
    if row.get("object_index") != q["object_index"]:
        fail(f"{where}: objet divergent du plan")
    if row.get("candidates") != q["candidates"]:
        fail(f"{where}: menu divergent du plan")
    if row.get("question_template") != q["question_template"]:
        fail(f"{where}: gabarit divergent du plan")
    expected_color = COLORS[PAIRS[row["profile_id"] // 32][q["object_index"]]]
    expected_label = LABELS[q["candidates"].index(expected_color)]
    if row.get("correct_label") != expected_label:
        fail(f"{where}: étiquette correcte divergente du menu et du profil")
    logits = row.get("label_logits")
    if not isinstance(logits, dict) or set(logits) != set(LABELS):
        fail(f"{where}: quatre logits attendus")
    if any(not isinstance(logits[k], (int, float)) or not math.isfinite(logits[k]) for k in LABELS):
        fail(f"{where}: logit non fini")
    predicted = max(LABELS, key=lambda label: logits[label])
    if row.get("predicted_label") != predicted:
        fail(f"{where}: prédiction incohérente avec l'argmax des logits")
    if row.get("correct") is not (predicted == expected_label):
        fail(f"{where}: indicateur correct incohérent")


def recount(design, row_path):
    fits, qmap = validate_design(design)
    seed = None
    row_count = 0
    seen = Counter()
    experiment = {}
    direct = defaultdict(list)
    direct_coverage = defaultdict(set)
    self_control = defaultdict(list)
    self_coverage = defaultdict(set)
    fit_coverage = defaultdict(set)
    for i, row in enumerate(read_rows(row_path), 1):
        row_count = i
        where = f"ligne {i}"
        if seed is None:
            seed = row.get("seed")
            if seed not in design["seeds"]:
                fail("l'archive doit contenir une graine planifiée")
        elif row.get("seed") != seed:
            fail("l'archive doit contenir exactement une graine planifiée")
        pid, obj = row.get("profile_id"), row.get("object_index")
        if not isinstance(pid, int) or not 0 <= pid < 960 or obj not in (0, 1):
            fail(f"{where}: profil ou objet invalide")
        q = qmap.get((seed, pid, obj))
        if q is None:
            fail(f"{where}: question absente du plan")
        validate_answer(row, q, where)
        condition = row.get("condition")
        source = row.get("source")
        if source is None and condition in DIRECT:
            profile_template = row.get("template")
            if not isinstance(profile_template, int) or profile_template not in range(4):
                fail(f"{where}: gabarit de profil invalide")
            key = (condition, row.get("sender_order"), obj, profile_template)
            direct[key].append(row)
            coverage_key = condition
            if (pid, obj) in direct_coverage[coverage_key]:
                fail(f"{where}: question de contrôle direct dupliquée")
            direct_coverage[coverage_key].add((pid, obj))
            seen["direct", condition] += 1
            continue
        if source is None and condition == "receiver_to_receiver":
            fitkey = (row.get("fold"), row.get("omit_noun"), row.get("omit_template"))
            if fitkey not in fits:
                fail(f"{where}: contrôle ajusté sans ajustement planifié")
            self_control[fitkey, obj].append(row)
            if (pid, obj) in self_coverage[fitkey]:
                fail(f"{where}: question receiver_to_receiver dupliquée")
            self_coverage[fitkey].add((pid, obj))
            seen["self"] += 1
            continue
        if source not in SOURCES or condition not in CONDITIONS:
            fail(f"{where}: source ou condition non planifiée")
        fitkey = (row.get("fold"), row.get("omit_noun"), row.get("omit_template"))
        if fitkey not in fits or row.get("regime") != "crossed":
            fail(f"{where}: métadonnées d'ajustement invalides")
        if row.get("sender_block") != 11 or row.get("receiver_block") != 0:
            fail(f"{where}: blocs incompatibles avec D1")
        if row.get("context") != pid % 32:
            fail(f"{where}: contexte incohérent avec le profil")
        expected_order = "reversed" if pid % 32 >= 16 else "forward"
        if row.get("sender_order") != expected_order:
            fail(f"{where}: ordre d'émission incohérent")
        if row.get("ordered_pair") != [COLORS[k] for k in PAIRS[pid // 32]]:
            fail(f"{where}: paire ordonnée incohérente")
        expected_stratum = stratum(pid % 32, fitkey[1], fitkey[2])
        if (
            pid // 32 not in fits[fitkey]["test_pairs"]
            or pid % 32 not in fits[fitkey]["test_contexts"]
        ):
            fail(f"{where}: profil hors du lot de test de son ajustement")
        expected_donor = pid
        if condition == "swapped":
            expected_donor = PAIRS.index(PAIRS[pid // 32][::-1]) * 32 + pid % 32
        elif condition == "deranged":
            expected_donor = q["deranged_id"]
        if row.get("donor_profile_id") != expected_donor:
            fail(f"{where}: identité du donneur inattendue pour {condition}")
        d_pair = PAIRS[expected_donor // 32]
        donor_color = COLORS[d_pair[obj]]
        donor_label = LABELS[q["candidates"].index(donor_color)]
        entry = {
            "correct": bool(row["correct"]),
            "follows_donor": row["predicted_label"] == donor_label,
            "predicted_label": row["predicted_label"],
            "correct_label": row["correct_label"],
            "logp_correct": row.get("logp_correct"),
            "template": factors(pid % 32)[1],
            "pair": pid // 32,
            "context": pid % 32,
            "profile_id": pid,
            "object_index": obj,
            "question_template": q["question_template"],
            "stratum": expected_stratum,
            "fit": fitkey,
        }
        key = (fitkey, source, condition, pid, obj)
        if key in experiment:
            fail(f"{where}: choix expérimental dupliqué {key}")
        experiment[key] = entry
        seen["experiment", source, condition] += 1
        fit_coverage[fitkey, source, condition].add((pid, obj))

    if row_count != EXPECTED_ROWS:
        fail(f"archive incomplète: {row_count} lignes, attendu {EXPECTED_ROWS}")

    for name in DIRECT:
        if seen["direct", name] != 1920 or direct_coverage[name] != {
            (pid, obj) for pid in range(960) for obj in (0, 1)
        }:
            fail(f"contrôle direct incomplet: {name}")
    if seen["self"] != 7680:
        fail("contrôle receiver_to_receiver incomplet")
    for fitkey, fit in fits.items():
        expected_profiles = {
            p * 32 + ctx for p in fit["test_pairs"] for ctx in fit["test_contexts"]
        }
        expected_queries = {(pid, obj) for pid in expected_profiles for obj in (0, 1)}
        if self_coverage[fitkey] != expected_queries:
            fail(f"couverture receiver_to_receiver incomplète: {fitkey}")
    for source in SOURCES:
        for condition in CONDITIONS:
            if seen["experiment", source, condition] != 7680:
                fail(f"cellules expérimentales incomplètes: {source}/{condition}")
            for fitkey, fit in fits.items():
                expected_profiles = {
                    p * 32 + ctx for p in fit["test_pairs"] for ctx in fit["test_contexts"]
                }
                expected_queries = {(pid, obj) for pid in expected_profiles for obj in (0, 1)}
                if fit_coverage[fitkey, source, condition] != expected_queries:
                    fail(f"couverture incomplète ou dupliquée: {fitkey}/{source}/{condition}")
    if len(experiment) != 80 * 4 * 3 * 48 * 2:
        fail("nombre total de choix expérimentaux incohérent")

    direct_checks = {}
    for name in DIRECT:
        check = {"n": 1920, "by_profile_template": []}
        for order in ("forward", "reversed"):
            for obj in (0, 1):
                for template in range(4):
                    vals = direct[name, order, obj, template]
                    correct = sum(bool(x["correct"]) for x in vals)
                    check["by_profile_template"].append(
                        {
                            "order": order,
                            "object_index": obj,
                            "profile_template": template,
                            "n": len(vals),
                            "correct": correct,
                            "accuracy": correct / len(vals) if vals else None,
                        }
                    )
        rate = sum(x["correct"] for x in check["by_profile_template"]) / 1920
        by_order_object = []
        for order in ("forward", "reversed"):
            for obj in (0, 1):
                vals = [row for template in range(4) for row in direct[name, order, obj, template]]
                correct = sum(bool(x["correct"]) for x in vals)
                by_order_object.append(
                    {
                        "order": order,
                        "object_index": obj,
                        "n": len(vals),
                        "correct": correct,
                        "accuracy": correct / len(vals) if vals else None,
                    }
                )
        check["accuracy"] = rate
        check["by_order_object"] = by_order_object
        if name in ("full_text", "full_text_sender_order", "no_message", "native_R0"):
            check["threshold_applicable"] = True
            check["protocol_threshold_met"] = all(
                x["n"] == 480
                and (
                    (0.20 <= x["accuracy"] <= 0.30)
                    if name == "no_message"
                    else x["accuracy"] >= 0.95
                )
                for x in by_order_object
                if x["accuracy"] is not None
            ) and all(x["accuracy"] is not None for x in by_order_object)
        else:
            check["threshold_applicable"] = False
            check["protocol_threshold_met"] = None
        direct_checks[name] = check

    self_checks = []
    for obj in (0, 1):
        vals = [
            row
            for (fitkey, object_index), group in self_control.items()
            if object_index == obj
            for row in group
        ]
        correct = sum(bool(x["correct"]) for x in vals)
        self_checks.append(
            {
                "object_index": obj,
                "n": len(vals),
                "correct": correct,
                "accuracy": correct / len(vals) if vals else None,
                "protocol_threshold_met": len(vals) == 3840 and correct / len(vals) >= 0.95,
            }
        )

    cells_by_unit = {}
    for (fitkey, source, condition, pid, obj), entry in experiment.items():
        st = entry["stratum"]
        pair, context = divmod(pid, 32)
        reverse = PAIRS.index(PAIRS[pair][::-1])
        canon_pair = min(pair, reverse)
        base_context = context % 16
        ukey = (fitkey, source, st, canon_pair, base_context)
        unit = cells_by_unit.setdefault(ukey, {"profiles": {}})
        pentry = unit["profiles"].setdefault(pid, {})
        pentry.setdefault(condition, {})[obj] = entry

    details = []
    for ukey, unit in sorted(cells_by_unit.items()):
        fitkey, source, st, pair, base_ctx = ukey
        profile_ids = sorted(unit["profiles"])
        if len(profile_ids) != 4:
            fail(f"R16: attendu 4 profils jumeaux, trouvé {len(profile_ids)} pour {ukey}")
        intact_rows, swapped_rows, deranged_rows = [], [], []
        for profile in profile_ids:
            variants = unit["profiles"][profile]
            for cond, dest in (
                ("intact", intact_rows),
                ("swapped", swapped_rows),
                ("deranged", deranged_rows),
            ):
                if cond not in variants or set(variants[cond]) != {0, 1}:
                    fail(f"R16: lignes {cond} manquantes pour profil {profile}")
                dest.extend(variants[cond][obj] for obj in (0, 1))
        intact_ok = all(row["correct"] for row in intact_rows)
        swap_follow_ok = all(row["follows_donor"] for row in swapped_rows)
        deranged_follow = sum(row["follows_donor"] for row in deranged_rows)
        details.append(
            {
                "fold": fitkey[0],
                "omit_noun": fitkey[1],
                "omit_template": fitkey[2],
                "source": source,
                "stratum": st,
                "pair_index": pair,
                "pair_colors": [COLORS[k] for k in PAIRS[pair]],
                "base_context": base_ctx,
                "template": factors(base_ctx)[1],
                "profiles": profile_ids,
                "intact_correct_of_8": sum(r["correct"] for r in intact_rows),
                "swapped_follow_of_8": sum(r["follows_donor"] for r in swapped_rows),
                "deranged_follow_of_8": deranged_follow,
                "r16": bool(intact_ok and swap_follow_ok),
                "intact_ok": bool(intact_ok),
                "swapped_follow_ok": bool(swap_follow_ok),
            }
        )

    cell_summaries = []
    for source in SOURCES:
        for st in STRATA:
            group = [x for x in details if x["source"] == source and x["stratum"] == st]
            if len(group) != 240:
                fail(f"R16: {source}/{st}: n={len(group)}, attendu 240")
            r16 = sum(x["r16"] for x in group)
            intact = sum(x["intact_ok"] for x in group)
            swapped = sum(x["swapped_follow_ok"] for x in group)
            cell_summaries.append(
                {
                    "source": source,
                    "stratum": st,
                    "R16": r16,
                    "n": 240,
                    "intact_all8": intact,
                    "swapped_follow_all8": swapped,
                    "r16_rate": r16 / 240,
                    "by_matching_fold": [
                        {
                            "fold": fold,
                            "R16": sum(x["r16"] for x in group if x["fold"] == fold),
                            "n": 48,
                        }
                        for fold in range(5)
                    ],
                    "by_profile_template": [
                        {
                            "template": t,
                            "R16": sum(x["r16"] for x in group if x["template"] == t),
                            "n": sum(x["template"] == t for x in group),
                        }
                        for t in range(4)
                    ],
                }
            )

    paired = {}
    for st in STRATA:
        a = {
            (x["pair_index"], x["base_context"]): x
            for x in details
            if x["source"] == "second_colour_token" and x["stratum"] == st
        }
        b = {
            (x["pair_index"], x["base_context"]): x
            for x in details
            if x["source"] == "delimiter_token" and x["stratum"] == st
        }
        if set(a) != set(b) or len(a) != 240:
            fail(f"comparaison appariée incomplète: {st}")
        second_only, end_only, ties = [], [], []
        by_fold = Counter()
        by_template = Counter()
        for unitkey in sorted(a):
            av, bv = bool(a[unitkey]["r16"]), bool(b[unitkey]["r16"])
            fold, template = a[unitkey]["fold"], a[unitkey]["template"]
            if av and not bv:
                second_only.append(unitkey)
            elif bv and not av:
                end_only.append(unitkey)
            else:
                ties.append(unitkey)
            by_fold[fold, "second_only"] += int(av and not bv)
            by_fold[fold, "end_only"] += int(bv and not av)
            by_template[template, "second_only"] += int(av and not bv)
            by_template[template, "end_only"] += int(bv and not av)
        paired[st] = {
            "n": 240,
            "second_only": len(second_only),
            "end_only": len(end_only),
            "ties": len(ties),
            "net_second_minus_end": len(second_only) - len(end_only),
            "second_only_units": [list(x) for x in second_only],
            "end_only_units": [list(x) for x in end_only],
            "by_matching_fold": [
                {
                    "fold": f,
                    "second_only": by_fold[f, "second_only"],
                    "end_only": by_fold[f, "end_only"],
                    "n": 48,
                }
                for f in range(5)
            ],
            "by_profile_template": [
                {
                    "template": t,
                    "second_only": by_template[t, "second_only"],
                    "end_only": by_template[t, "end_only"],
                    "n": sum(x["template"] == t for x in a.values()),
                }
                for t in range(4)
            ],
        }

    answer_rates = []
    for source in SOURCES:
        for st in STRATA:
            for obj in (0, 1):
                selected = [
                    entry
                    for (fitkey, src, cond, pid, ob), entry in experiment.items()
                    if src == source and cond == "intact" and entry["stratum"] == st and ob == obj
                ]
                n = len(selected)
                correct = sum(x["correct"] for x in selected)
                answer_rates.append(
                    {
                        "source": source,
                        "stratum": st,
                        "object_index": obj,
                        "n": n,
                        "correct": correct,
                        "accuracy": correct / n if n else None,
                    }
                )

    two_slot_i8 = []
    for st in STRATA:
        group = [x for x in details if x["source"] == "two_slot" and x["stratum"] == st]
        count = sum(x["intact_ok"] for x in group)
        two_slot_i8.append(
            {
                "stratum": st,
                "I8": count,
                "n": 240,
                "rate": count / 240,
                "protocol_threshold_met": count / 240 >= 0.90,
            }
        )

    for st in STRATA:
        if sum(x["stratum"] == st and x["source"] == "two_slot" for x in details) != 240:
            fail(f"I8: strate incomplète {st}")
    return {
        "schema": "hypneum.granite_double.cells.v1",
        "seed": seed,
        "design_sha256": None,
        "rows": {"n": row_count, "expected": EXPECTED_ROWS},
        "estimand": {
            "unit": "paire non ordonnée × contexte de base;"
            " R16 demande 8/8 intact et 8/8 suivi donneur sous permutation",
            "strata": list(STRATA),
            "primary_stratum_for_synthesis": "template_new",
            "scientific_verdict": None,
        },
        "cells": cell_summaries,
        "paired_second_colour_vs_delimiter": paired,
        "two_slot_I8": two_slot_i8,
        "intact_accuracy_by_question": answer_rates,
        "controls": {"direct": direct_checks, "receiver_to_receiver": self_checks},
        "unit_details": details,
        "checks": {
            "complete_archive": True,
            "unique_choices": True,
            "design_coverage": True,
            "direct_thresholds_met": all(
                direct_checks[name]["protocol_threshold_met"]
                for name in ("full_text", "full_text_sender_order", "no_message", "native_R0")
            ),
            "receiver_to_receiver_thresholds_met": all(
                x["protocol_threshold_met"] for x in self_checks
            ),
            "two_slot_I8_thresholds_met": all(x["protocol_threshold_met"] for x in two_slot_i8),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", type=Path)
    parser.add_argument("rows", type=Path)
    parser.add_argument("cells", type=Path)
    args = parser.parse_args()
    design = json.loads(args.design.read_text(encoding="utf-8"))
    result = recount(design, args.rows)
    result["design_sha256"] = sha256(args.design)
    result["rows_sha256"] = sha256(args.rows)
    with args.cells.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        stream.write("\n")
    primary = next(
        x
        for x in result["cells"]
        if x["source"] == "second_colour_token" and x["stratum"] == "template_new"
    )
    print(
        f"seed={result['seed']} rows={result['rows']['n']} cells={len(result['cells'])} "
        f"template_new second_colour R16={primary['R16']}/{primary['n']} "
        f"scientific_verdict=not_assigned"
    )


if __name__ == "__main__":
    main()
