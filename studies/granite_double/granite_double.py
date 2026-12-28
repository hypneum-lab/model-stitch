"""D1: separate module alongside the pinned, unmodified compose_bridge snapshot."""

import argparse
import gzip
import hashlib
import json
import platform
import time
from contextlib import ExitStack
from pathlib import Path

import torch
import transformers

from . import compose_bridge as cb
from . import design as schedule

SOURCES = (cb.END, cb.SECOND, "two_slot", "two_slot_positional")
CONDITIONS = ("intact", "swapped", "deranged")
BASE = "944c8d797620f75618141c9265a4f833d03dbede"
REVISIONS = ("bd8a1497065c0d6ba1ef19af6b0d2b14bacf71c2", "6a7381ba1f54d684ff508d991aeb7dc580157103")


def require(ok, text):
    if not ok:
        raise ValueError(text)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate(plan):
    require(tuple(cb.COLOURS) == schedule.COLORS and list(cb.PAIRS) == schedule.PAIRS, "alphabet")
    require(len(plan["fits"]) == 80, "fits")
    for x in plan["fits"]:
        n, t = x["n"], x["t"]
        seen = set(x["train_pairs"])
        require(len(seen) == 24 and not set(x["test_pairs"]) & seen, "held out edges")
        for p in x["test_pairs"]:
            require(cb.PAIRS.index(cb.PAIRS[p][::-1]) not in seen, "reverse leak")
        require(len(x["train_contexts"]) == 18 and len(x["test_contexts"]) == 8, "context count")
        for ctx in x["train_contexts"]:
            a, b = schedule.factors(ctx)
            require(n != a and t != b, "context leak")

    require(plan == schedule.design(), "schedule differs from design.py")


def rows_for(items, design, seed):
    require(
        len(items) == 960 and len(set(sum(cb.twoobj.OBJECT_PAIRS, ()))) == 8,
        "profile count and disjoint nouns",
    )
    for p, item in enumerate(items):
        pair, ctx = divmod(p, 32)
        a, b = schedule.factors(ctx)
        require(
            item.id == p
            and item.group == ctx
            and item.nouns == cb.twoobj.OBJECT_PAIRS[a]
            and item.template == b
            and item.colours == tuple(cb.COLOURS[k] for k in cb.PAIRS[pair]),
            "profile factors",
        )
    rows, deranged = [], {}
    for q in design["queries"]:
        if q["seed"] != seed:
            continue
        p = q["profile_id"]
        require((p, q["object_index"]) == divmod(len(rows), 2), "query order")
        rows.append(
            cb.twoobj.Query(
                items[p], q["object_index"], tuple(q["candidates"]), q["question_template"]
            )
        )
        require(deranged.setdefault(p, q["deranged_id"]) == q["deranged_id"], "inconsistent donor")
    require(len(rows) == 1920, "missing questions")
    swap = {}
    for i, item in enumerate(items):
        pair, ctx = divmod(i, 32)
        reverse = cb.PAIRS.index(cb.PAIRS[pair][::-1]) * 32 + ctx
        swap[i] = reverse
        require(set(item.colours).isdisjoint(items[deranged[i]].colours), "deranged colors")
        require(deranged[i] % 32 == ctx, "donor context")
        for obj in range(2):
            a = rows[2 * i + obj]
            for other in (reverse, i ^ 16):
                b = rows[2 * other + obj]
                require(
                    a.prompt((False, False)).content == b.prompt((False, False)).content,
                    "different carrier across interventions",
                )
    return rows, {"intact": range(960), "swapped": swap, "deranged": deranged}


def validate_control(stats):
    for name in ("full_text", "full_text_sender_order", "native_R0", "no_message"):
        for order in ("forward", "reversed"):
            by_order = stats[name]["by_sender_order"][order]["per_query"]
            require([r["object_index"] for r in by_order] == [0, 1], "two questions required")
            for row in by_order:
                n, k = row["total"], row["correct"]
                require(n == 480, "preflight sample count")
                good = 2 * n <= 10 * k <= 3 * n if name == "no_message" else 20 * k >= 19 * n
                require(good, f"preflight control {name} {order} {k} / {n}")


def evaluate_fit(config, receiver, bank, y, rows, maps, tokens, spec, seed, output):
    train = cb.ridge.pair_indices(spec["train_pairs"], spec["train_contexts"], 32, receiver.device)
    game = cb.game(config, receiver, rows, spec["test_pairs"], spec["test_contexts"], tokens)
    ids = game.ids.tolist()
    require(len(ids) == 48 and len(train) == 432 and len(game.carriers) == 1, "batch budget")
    require(
        [(r.profile.id, r.object_index) for r in game.rows]
        == [(p, q) for p in ids for q in range(2)],
        "game row alignment",
    )
    for mapping in maps.values():
        require({mapping[i] for i in ids} == set(ids), "donor outside test")
    meta = dict(
        seed=seed,
        fold=spec["fold"],
        omit_noun=spec["n"],
        omit_template=spec["t"],
        receiver_block=0,
        regime="crossed",
    )
    slots = y.chunk(2, dim=1)
    control, penalties = cb.fit_predict([(slot, slot) for slot in slots], train, schedule.ALPHA)
    self_logits = cb.score(receiver, game, 0, control[game.ids])
    require(bool(torch.isfinite(self_logits).all()), "nonfinite self logits")
    cb.write_rows(output, meta, "receiver_to_receiver", self_logits, game.rows, config=config)
    realized = {"receiver": penalties}
    for src in SOURCES:
        parts = cb.components(src, 11, bank, y, config)
        vectors, realized[src] = cb.fit_predict(parts, train, schedule.ALPHA)
        for condition in CONDITIONS:
            donors = [maps[condition][p] for p in ids]
            logits = cb.score(receiver, game, 0, vectors[donors])
            require(bool(torch.isfinite(logits).all()), "nonfinite logits")
            cb.write_rows(
                output,
                dict(meta, source=src, sender_block=11),
                condition,
                logits,
                game.rows,
                [p for p in donors for _ in range(2)],
                config=config,
                items=items_for(rows),
            )
    return dict(**meta, absolute_penalties=realized)


def items_for(rows):
    return [row.profile for row in rows[::2]]


@torch.no_grad()
def run(args):
    folder = args.design.parent.parent
    plan = json.loads(args.design.read_bytes())
    validate(plan)
    for module in (cb, cb.ridge, cb.twoobj, schedule):
        require(
            Path(module.__file__).resolve().parent == Path(__file__).resolve().parent, "module path"
        )
    require(args.device == "cuda" and torch.cuda.is_available(), "CUDA required")
    require((args.sender_rev, args.receiver_rev) == REVISIONS, "weights")
    require(not args.out.exists(), "existing summary")
    (seed,) = args.seeds
    require(seed in schedule.SEEDS, "unplanned seed")
    config = cb.Config(
        sender=args.sender,
        receiver=args.receiver,
        sender_rev=args.sender_rev,
        receiver_rev=args.receiver_rev,
        seeds=(seed,),
        sender_blocks=(11,),
        receiver_blocks=(0,),
        noun_orders="both",
        batch_size=96,
        smoke=False,
        out=str(args.out),
        rows_out=str(args.rows_out),
        device=args.device,
    )
    config.validate()
    receiver = cb.twoobj.TwoObjBackend(args.receiver, args.receiver_rev, args.device)
    sender = cb.twoobj.TwoObjBackend(args.sender, args.sender_rev, args.device)
    require(len(receiver.blocks) == 40 and len(sender.blocks) > 11, "block availability")
    items = cb.profiles(32, base_contexts=16)
    rows, maps = rows_for(items, plan, seed)
    tokens = cb.token_ids(sender), cb.token_ids(receiver)
    hits = 0

    def counted(*_args):
        nonlocal hits
        hits += 1

    report = dict(
        seed=seed,
        base=BASE,
        complete=False,
        design_sha256=digest(args.design),
        config=dict(
            seeds=[seed],
            sender_rev=args.sender_rev,
            receiver_rev=args.receiver_rev,
            sender_block=11,
            receiver_block=0,
            alpha=plan["alpha"],
            batch_size=96,
            noun_orders="both",
            smoke=False,
            profiles_per_fit=432,
        ),
        software=dict(
            torch=str(torch.__version__),
            transformers=transformers.__version__,
            python=platform.python_version(),
            gpu=torch.cuda.get_device_name(0),
            precision=str(next(receiver.model.parameters()).dtype),
            tf32=torch.backends.cuda.matmul.allow_tf32,
        ),
        code_sha256={p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        planned_forwards=1170,
        fits=[],
    )
    start = time.monotonic()
    with ExitStack() as stack:
        output = stack.enter_context(
            gzip.open(args.rows_out, "xt", compresslevel=3, encoding="utf-8")
        )
        for backend in (sender, receiver):
            stack.callback(backend.model.register_forward_pre_hook(counted).remove)
        bank, targets, _ = cb.preflight(config, receiver, sender, rows, tokens, output, report)
        require(hits == 130, f"preflight forwards {hits}")
        report["state_sha256"] = {
            key: hashlib.sha256(
                value.detach().cpu().contiguous().view(torch.uint8).numpy()
            ).hexdigest()
            for key, value in (
                ("y", targets[0]),
                ("x_end", bank["delimiter", 11]),
                ("x_second", bank["second", 11]),
                ("x_first", bank["first", 11]),
            )
        }
        require(
            report["state_sha256"]["x_end"] != report["state_sha256"]["x_second"],
            "identical states",
        )
        validate_control(report["controls"])
        print(f"seed={seed} preflight verified forwards={hits}/1170", flush=True)
        for i, spec in enumerate(plan["fits"], 1):
            require(not (folder / "STOP").exists(), "stop requested")
            rec = evaluate_fit(
                config, receiver, bank, targets[0], rows, maps, tokens[1], spec, seed, output
            )
            report["fits"].append(rec)
            if i == 1:
                require(hits == 143, "integration check on first fit")
            require(hits == 130 + i * 13, "forward budget")
            output.flush()
            print(
                f"seed={seed} fit={i}/80 forwards={hits}/1170 "
                f"elapsed={time.monotonic() - start:.1f}s",
                flush=True,
            )
    require(hits == report["planned_forwards"] and len(report["fits"]) == 80, "completion")
    report.update(
        complete=True,
        batched_forwards=hits,
        elapsed_s=time.monotonic() - start,
        rows_sha256=digest(args.rows_out),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
    )
    with args.out.open("x") as handle:
        json.dump(report, handle, allow_nan=False, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("receiver", "sender", "sender-rev", "receiver-rev", "device"):
        parser.add_argument("--" + flag, required=True)
    for flag in ("out", "rows-out", "design"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--seeds", nargs=1, type=int, required=True)
    run(parser.parse_args())
