"""Attach checked provenance and recheck all controls before describing D1."""

import gzip
import json
from pathlib import Path

from make_cells_result import DESIGN, SEEDS, STRATA, check, digest, layout, read

INPUTS = {
    "manifest.sha256": "71367a27dce77de4f4d98b4b0d5da938666b547597c79edc209ebabc8dcbcc3b",
    "code18.sha256": "48de75ee16d753926a7d633daf56e3f69e75f88e871d1e47cd780dfbb6d8a05c",
    "models-granite-pair.manifest": (
        "c1c1ed1d11bd05144b053cc85712ae55715a1176dba14e5291177c69f00f9dde"
    ),
    "scorers.sha256": "bf6c40cd7d5fd9cf2a25269e7555e478a2c907ccdb4b6114c84504bb8225eaa1",
    "design.json": DESIGN,
}
COMMIT = "74c86b362aa7d20306c163744dddba500c8856b0"


def verify_source(report):
    expected = {}
    for manifest, count in (("code18.sha256", 19), ("manifest.sha256", 3)):
        before = len(expected)
        for line in Path(manifest).read_text().splitlines():
            sha, name = line.split()
            if name.endswith(".py") and name != "audit_design.py":
                expected[Path(name).name] = sha
        check(len(expected) - before == count, "module count")
    check(expected == report["code_sha256"], "module set and hashes")
    check(report["software"]["precision"] == "torch.float32", "float32")
    check(report["software"]["tf32"] is False, "verify float32 matmul mode")


def verify_controls(sanity, cells):
    measured = {
        (x["stratum"], x["question"]): (x["total"], x["correct"])
        for x in sanity["receiver_to_receiver"]
    }
    check(len(measured) == len(sanity["receiver_to_receiver"]) == 8, "eight receiver controls")
    passed = True
    for st in STRATA:
        for q in (0, 1):
            n, k = measured[st, q]
            check(n == 960 and 0 <= k <= n, "receiver count")
            passed &= k >= 912
        control = cells["strata"][st]["two_slot"]
        passed &= control["I8"] >= 216 and control["donor_answers"] >= 1728
    for row in sanity["direct"]:
        check(row["total"] == 480, "direct count")
        mode, k = row["condition"], row["correct"]
        if mode in ("full_text", "full_text_sender_order", "native_R0"):
            passed &= k >= 456
        if mode == "no_message":
            passed &= 96 <= k <= 144
    passed &= sanity["validity"]["valid"]
    check(passed == cells["controls_ok"], "independent guard discrepancy")
    return passed


def metadata(path):
    counts = {}
    with gzip.open(path, "rt") as rows:
        for line in rows:
            r = json.loads(line)
            ctx = r["profile_id"] % 32
            template = (ctx // 4 + ctx % 4) % 4
            order = "reversed" if ctx >= 16 else "forward"
            check(
                (r["template"], r["sender_order"], r["context"]) == (template, order, ctx),
                "metadata mismatch",
            )
            values = list(r["label_logits"].values())
            if values.count(max(values)) != 1:
                key = r.get("source", "control") + "/" + r["condition"]
                counts[key] = counts.get(key, 0) + 1
    return counts


def main():
    for path, sha in INPUTS.items():
        check(digest(path) == sha, path)
    result = read("cells-result.json")
    check(result["design_sha256"] == DESIGN, "plan")
    ties = {}
    reports = []
    guards = []
    for seed, observed in zip(SEEDS, result["layouts"], strict=True):
        report = read(f"run-{seed}.json")
        verify_source(report)
        ties[seed] = metadata(f"rows-{seed}.jsonl.gz")
        repeated, _penalties = layout(seed)
        check(repeated == observed, "combined report and single-seed recount disagree")
        guards.append(verify_controls(read(f"cells-sanity-{seed}.json"), repeated))
        reports.append(report)
    check(reports[0]["code_sha256"] == reports[1]["code_sha256"], "same code")
    verdict = "inconclusive"
    if (
        not all(guards)
        or not all(result["common_states"].values())
        or not result["common_absolute_penalties"]
    ):
        verdict = "suspended"
    else:
        p = [x["primary"] for x in result["layouts"]]
        if any(
            min(r["end"], r["second"]) >= 228
            or max(r["end"], r["second"]) <= 12
            or r["only_second"] + r["only_end"] < 12
            for r in p
        ):
            verdict = "non_discriminating"
        else:
            for sign, winner in ((1, "second"), (-1, "end")):
                if all(
                    (r["second"] - r["end"]) * sign >= 12
                    and sum(x * sign > 0 for x in r["template_differences"]) >= 3
                    and sum(x * sign > 0 for x in r["matching_differences"]) >= 4
                    for r in p
                ):
                    verdict = winner
    check(verdict == result["decision"], "verdict disagreement")
    if any(ties.values()):
        result.update(decision="suspended", end_drop_at_least_12_both=None)
    result["ties_by_condition"] = ties
    for item in result["layouts"]:
        item["primary"].pop("direction")
    result.update(
        code_sha256=reports[0]["code_sha256"],
        provenance=INPUTS,
        code_revision=COMMIT,
        derived_from=digest("cells-result.json"),
        release_script_sha256=digest(__file__),
        guards=guards,
        report_sha256={s: digest(f"run-{s}.json") for s in SEEDS},
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, TypeError) as error:
        print(json.dumps({"decision": "suspended", "failure": str(error)}))
        raise SystemExit(1) from error
