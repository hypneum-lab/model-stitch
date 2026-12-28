"""Cross-check four scorers and implement the D1 decision rule. No model imports."""

import gzip
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

SEEDS = (28101, 28102)
STRATA = ("familiar", "template_new", "noun_new", "both_new")
END, SECOND = "delimiter_token", "second_colour_token"
SOURCES = (END, SECOND, "two_slot", "two_slot_positional")
PRIMARY = "template_new"
BASE = "944c8d797620f75618141c9265a4f833d03dbede"
DESIGN = "1cf2ae32f5c0473a1ea76742f5dbf5a55b9cee1320eb34702b3063b038796a03"


def check(ok, label):
    if not ok:
        raise ValueError(label)


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def breakdown(path):
    """Report known roles separately from mention positions and wrong-color modes."""
    stats = defaultdict(Counter)
    maxima = Counter()
    with gzip.open(path, "rt") as rows:
        for line in rows:
            row = json.loads(line)
            logits = row["label_logits"]
            check(len(logits) == 4 and all(math.isfinite(x) for x in logits.values()), "logits")
            top = max(logits.values())
            maxima["ties"] += sum(x == top for x in logits.values()) > 1
            maxima["rows"] += 1
            if row["condition"] != "intact":
                continue
            ctx, t, obj = row["context"], row["template"], row["object_index"]
            pos = obj ^ (ctx // 16)
            st = STRATA[2 * (ctx % 4 == row["omit_noun"]) + (t == row["omit_template"])]
            winner = row["candidates"]["ABCD".index(max("ABCD", key=logits.get))]
            which = (
                "right"
                if winner == row["ordered_pair"][obj]
                else "reversed_role"
                if winner == row["ordered_pair"][1 - obj]
                else "outside_pair"
            )
            s = stats[row["source"], st]
            s[which] += 1
            s[f"correct_mention_{pos + 1}"] += which == "right"
            s[f"correct_order_{ctx // 16}"] += which == "right"
            s[f"n_mention_{pos + 1}"] += 1
            s[f"n_order_{ctx // 16}"] += 1
    check(maxima["rows"] == 111360 and len(stats) == 16, "row counts")
    for s in stats.values():
        check(
            all(s[k] == 960 for k in ("n_mention_1", "n_mention_2", "n_order_0", "n_order_1")),
            "positions",
        )
    return stats, dict(maxima)


def direction(end, second, wins, losses, templates, matchings):
    check(0 <= end <= 240 and 0 <= second <= 240 and wins - losses == second - end, "counts")
    check(
        len(templates) == 4
        and len(matchings) == 5
        and sum(templates) == sum(matchings) == second - end,
        "partition",
    )
    if min(end, second) >= 228 or max(end, second) <= 12 or wins + losses < 12:
        return "non_discriminating"
    for sign, verdict in ((1, "second"), (-1, "end")):
        if (
            (second - end) * sign >= 12
            and sum(x * sign > 0 for x in templates) >= 3
            and sum(x * sign > 0 for x in matchings) >= 4
        ):
            return verdict
    return "inconclusive"


def adjudicate(layouts, same_states, same_penalties):
    check([x["seed"] for x in layouts] == list(SEEDS), "layouts")
    outcomes = [x["primary"]["direction"] for x in layouts]
    if not (same_states and same_penalties and all(x["controls_ok"] for x in layouts)):
        return "suspended"
    if "non_discriminating" in outcomes:
        return "non_discriminating"
    return outcomes[0] if outcomes[0] == outcomes[1] else "inconclusive"


def reconcile(cells, other, twins, sanity, path, seed):
    sha = digest(path)
    check(all(d["seed"] == seed for d in (cells, other, twins, sanity)), "seed")
    check(
        other["input_sha256"]
        == twins["input_sha256"]
        == sanity["rows_sha256"]
        == cells["rows_sha256"]
        == sha,
        "raw digest",
    )
    check(cells["design_sha256"] == sanity["design_sha256"] == DESIGN, "plan digest")
    check(
        other["valid"]
        and twins["swapped_rows_checked"] == 30720
        and twins["max_abs_logit_delta"] <= 0.001
        and twins["same_label_donor_and_winner_count"] == 30720,
        "twin or third-party check",
    )
    check(len(cells["unit_details"]) == 3840, "group count")
    for name in ("complete_archive", "unique_choices", "design_coverage"):
        check(cells["checks"][name], name)
    check(sanity["audited_rows"] == 19200, "controls count")
    ok = sanity["validity"]["valid"] and all(cells["checks"].values())
    lookup = [{(a["source"], a["stratum"]): a for a in d["cells"]} for d in (cells, other, twins)]
    check(all(len(x) == 16 for x in lookup), "cell count")
    positions, maxima = breakdown(path)
    output = {}
    primary = None
    for st in STRATA:
        summary = {}
        for src in SOURCES:
            key = src, st
            a, b, c = [table[key] for table in lookup]
            units = [r for r in cells["unit_details"] if r["source"] == src and r["stratum"] == st]
            check(a["n"] == b["n"] == c["n_units"] == len(units) == 240, "N")
            check(
                a["intact_all8"]
                == a["R16"]
                == b["R16"]
                == c["R16"]
                == c["intact8_all_correct"]
                == sum(u["intact_ok"] for u in units),
                "discordant scores",
            )
            check(all(u["intact_ok"] == u["r16"] == u["swapped_follow_ok"] for u in units), "twins")
            follow = sum(u["deranged_follow_of_8"] for u in units)
            if src == "two_slot":
                ok = ok and a["intact_all8"] >= 216 and follow >= 1728
            check(
                positions[key]["right"] == sum(u["intact_correct_of_8"] for u in units), "positions"
            )
            summary[src] = dict(
                I8=a["intact_all8"],
                donor_answers=follow,
                correct_by_profile=b["intact_both"],
                **positions[key],
            )
        p = cells["paired_second_colour_vs_delimiter"][st]
        wins, losses = p["second_only"], p["end_only"]

        def differences(label, table=p):
            return [x["second_only"] - x["end_only"] for x in table[label]]

        templates = differences("by_profile_template")
        matchings = differences("by_matching_fold")
        end, second = summary[END]["I8"], summary[SECOND]["I8"]
        check(wins + losses + p["ties"] == 240 and second - wins == end - losses >= 0, "pairing")
        summary["paired"] = dict(
            only_second=wins,
            only_end=losses,
            both=second - wins,
            neither=240 - end - wins,
            net=second - end,
            template_differences=templates,
            matching_differences=matchings,
        )
        if st == PRIMARY:
            primary = dict(
                direction=direction(end, second, wins, losses, templates, matchings),
                end=end,
                second=second,
                **summary["paired"],
            )
        output[st] = summary
    return dict(
        seed=seed,
        rows_sha256=sha,
        controls_ok=bool(ok),
        maxima=maxima,
        twin_max_delta=twins["max_abs_logit_delta"],
        primary=primary,
        strata=output,
        end_drop=output["familiar"][END]["I8"] - output["both_new"][END]["I8"],
    )


def layout(seed):
    report = read(f"run-{seed}.json")
    plan = read("design.json")
    check(digest("design.json") == report["design_sha256"] == DESIGN, "plan")
    check(
        report["seed"] == seed and report["complete"] is True and report["base"] == BASE, "source"
    )
    cfg = report["config"]
    check(
        cfg["alpha"] == 0.001
        and cfg["sender_block"] == 11
        and cfg["receiver_block"] == 0
        and cfg["profiles_per_fit"] == 432
        and cfg["seeds"] == [seed]
        and cfg["batch_size"] == 96
        and cfg["sender_rev"] == "bd8a1497065c0d6ba1ef19af6b0d2b14bacf71c2"
        and cfg["receiver_rev"] == "6a7381ba1f54d684ff508d991aeb7dc580157103",
        "config",
    )
    check(
        report["software"]["precision"] == "torch.float32" and report["batched_forwards"] == 1170,
        "dtype or batch count",
    )
    for manifest in ("code18.sha256", "manifest.sha256"):
        for line in Path(manifest).read_text().splitlines():
            checksum, name = line.split()
            if name.endswith(".py") and name != "audit_design.py":
                check(report["code_sha256"][Path(name).name] == checksum, name)
    check(len(report["fits"]) == 80, "fits")
    pen = defaultdict(list)
    for fit, spec in zip(report["fits"], plan["fits"], strict=True):
        check(
            (fit["fold"], fit["omit_noun"], fit["omit_template"])
            == (spec["fold"], spec["n"], spec["t"]),
            "split",
        )
        check(set(fit["absolute_penalties"]) == set(SOURCES) | {"receiver"}, "source set")
        for src, vals in fit["absolute_penalties"].items():
            check(
                len(vals) == (1 if src in (END, SECOND) else 2)
                and all(math.isfinite(x) and x > 0 for x in vals),
                "penalty",
            )
            pen[src].extend(vals)
    result = reconcile(
        read(f"cells-{seed}.json"),
        read(f"recount-{seed}.json"),
        read(f"cells-twins-{seed}.json"),
        read(f"cells-sanity-{seed}.json"),
        f"rows-{seed}.jsonl.gz",
        seed,
    )
    check(report["rows_sha256"] == result["rows_sha256"], "raw data identity")
    result.update(
        seconds=report["elapsed_s"],
        penalty_range={s: [min(v), max(v)] for s, v in pen.items()},
        states=report["state_sha256"],
        software=report["software"],
    )
    return result, pen


def main():
    if len(sys.argv) == 2:
        seed = int(sys.argv[1])
        check(seed in SEEDS, "unplanned seed")
        result = layout(seed)[0]
    else:
        (a, pa), (b, pb) = map(layout, SEEDS)
        match = {k: a["states"][k] == b["states"][k] for k in ("x_end", "x_second", "x_first", "y")}
        decision = adjudicate([a, b], all(match.values()), pa == pb)
        result = dict(
            design_sha256=DESIGN,
            n_per_stratum=240,
            layouts=[a, b],
            common_states=match,
            common_absolute_penalties=pa == pb,
            decision=decision,
            end_drop_at_least_12_both=None
            if decision == "suspended"
            else min(a["end_drop"], b["end_drop"]) >= 12,
        )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
