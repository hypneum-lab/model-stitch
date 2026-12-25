"""Which pilot items do the tokenizers of a model pair admit? No model is loaded.

Every filtering rule is the pilot's own function. The receiver-and-sender
("both") counts are the intersection of the per-side results, re-submitted to
the pilot's function so that its minima give the verdict: the functions that
take two backends refuse differing vocabularies.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from contextlib import suppress
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch

from experiments.latent_bridge_zo import compose_bridge as compose
from experiments.latent_bridge_zo import concept_bridge as concept
from experiments.latent_bridge_zo import concept_data, dims, namepos, twoobj, twoobj_controls
from experiments.latent_bridge_zo import ridge_bridge as ridge
from experiments.latent_bridge_zo import vocab_bridge as vocab
from experiments.latent_bridge_zo.episodes import (
    LABELS,
    NAMES,
    TEMPLATES,
    Episode,
    ProbeExample,
)
from experiments.latent_bridge_zo.hf_backend import HFBackend

SIDES = ("sender", "receiver")
# Size of the published category run (cells-concept-category-lexicon.json); an option there.
LEXICON_SIZE = 2048
NOUNS = tuple(sum(twoobj.OBJECT_PAIRS, ()))
SEEDS = (0, 1, 2, 3, 4)


class _ModelLoadBlockedError(Exception):
    pass


def cite(obj: Callable, needle: str) -> str:
    """file:line of the first source line of obj that contains needle."""
    obj = inspect.unwrap(obj)
    lines, start = inspect.getsourcelines(obj)
    for offset, line in enumerate(lines):
        if needle in line:
            return f"{Path(inspect.getsourcefile(obj)).name}:{max(start, 1) + offset}"
    raise LookupError(f"{needle!r} not found in {obj!r}")


def load_backend(path: str, revision: str) -> tuple[HFBackend, str | None]:
    """Run HFBackend's own tokenizer validation and stop before the model load."""
    from transformers import AutoModelForCausalLM

    backend = namepos.NameposBackend.__new__(namepos.NameposBackend)
    error = None
    with patch.object(AutoModelForCausalLM, "from_pretrained", side_effect=_ModelLoadBlockedError):
        try:
            backend.__init__(path, revision, "cpu")
        except _ModelLoadBlockedError:
            pass
        except ValueError as exc:
            if not hasattr(backend, "tokenizer"):
                raise
            error = str(exc)
        else:
            raise RuntimeError("Model loading was not intercepted")
    # Set by __init__ after the model load; preparing a batch needs them.
    backend.device = torch.device("cpu")
    backend.last_logits_kwargs = {}
    return backend, error


def file_sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def split(tokenizer: Any, text: str) -> dict[str, Any]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    return {"ids": list(ids), "pieces": [tokenizer.decode([i]) for i in ids]}


def single_token(tokenizer: Any, word: str) -> bool:
    try:
        vocab.leading_space_token(tokenizer, word)
    except ValueError:
        return False
    return True


def passes(call: Callable[[], Any]) -> tuple[bool, str | None]:
    try:
        call()
    except (KeyError, RuntimeError, ValueError) as exc:
        return False, str(exc)
    return True, None


def fixed_list(
    backends: dict[str, HFBackend], words: Sequence[str], minimum: int, source: str, *, bare=False
) -> dict[str, Any]:
    """Words that must each be one token; bare words take no leading space."""
    result: dict[str, Any] = {"n_candidates": len(words), "minimum": minimum,
                              "minimum_source": source}
    admitted = {}
    for side, backend in backends.items():
        tok = backend.tokenizer
        text = {w: w if bare else " " + w for w in words}
        ok = [
            w for w in words
            if (len(tok.encode(w, add_special_tokens=False)) == 1 if bare else single_token(tok, w))
        ]
        admitted[side] = set(ok)
        distinct = len({tuple(split(tok, text[w])["ids"]) for w in ok}) == len(ok)
        result[side] = {
            "admissible": len(ok),
            "rejected": [{"item": w, **split(tok, text[w])} for w in words if w not in ok],
            "distinct_ids": distinct,
            "passes": len(ok) >= minimum and distinct,
        }
    both = [w for w in words if all(w in s for s in admitted.values())]
    result["both"] = {
        "admissible": len(both),
        "rejected": [w for w in words if w not in both],
        "passes": len(both) >= minimum and all(result[s]["distinct_ids"] for s in backends),
    }
    return result


def candidate_names(backends: dict[str, HFBackend]) -> dict[str, Any]:
    candidates = ridge.CANDIDATE_NAMES
    result: dict[str, Any] = {
        "n_candidates": len(candidates),
        "minimum": ridge.MIN_NAMES,
        "minimum_source": cite(ridge.filter_names, "if len(kept) < minimum")
        + " (MIN_NAMES, ridge_bridge.py)",
    }
    admitted = {}
    for side, backend in backends.items():
        tok = backend.tokenizer
        kept = ridge.filter_names(tok, candidates, 0)
        admitted[side] = list(kept)
        ok, error = passes(lambda tok=tok: ridge.filter_names(tok))
        result[side] = {
            "admissible": len(kept),
            "rejected": [
                {
                    "item": w,
                    "reason": "prefix, decode or id conflict"
                    if single_token(tok, w) else "several tokens",
                    **split(tok, " " + w),
                }
                for w in candidates if w not in kept
            ],
            "passes": ok,
            "error": error,
        }
    both = [w for w in admitted["sender"] if w in admitted["receiver"]]
    ok, error = passes(lambda: ridge.filter_names(backends["sender"].tokenizer, both))
    result["both"] = {"admissible": len(both), "names": both, "passes": ok, "error": error}
    return result


def slots_in_context(backends: dict[str, HFBackend], names: dict[str, Any]) -> dict[str, Any]:
    """ridge_bridge.locate on every admissible name, template and carrier."""
    result = {}
    for side, backend in backends.items():
        rejected = {r["item"] for r in names[side]["rejected"]}
        admitted = [n for n in ridge.CANDIDATE_NAMES if n not in rejected]
        checked, failures = 0, []
        for template in range(len(ridge.TEMPLATES)):
            for i, name in enumerate(admitted):
                others = [admitted[(i + j) % len(admitted)] for j in range(len(LABELS))]
                episode = ridge.Episode(name, tuple(others), template)
                for carrier in (False, True):
                    checked += 1
                    ok, error = passes(
                        lambda b=backend, e=episode, c=carrier: ridge.locate(b, e, carrier=c)
                    )
                    if not ok:
                        failures.append({"name": name, "template": template, "carrier": carrier,
                                         "error": error})
        result[side] = {"checked": checked, "failed": len(failures), "failures": failures[:20],
                        "passes": not failures and checked > 0}
    return result


def labels(backends: dict[str, HFBackend], errors: dict[str, str | None]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "n_candidates": len(LABELS),
        "minimum": len(LABELS),
        "minimum_source": f"{cite(HFBackend.__init__, 'Labels A-D must')}, "
        f"{cite(HFBackend.check_label_context, 'if continued_ids')}",
    }
    for side, backend in backends.items():
        tok = backend.tokenizer
        prompt = backend.render(Episode(NAMES[0], NAMES[:4], 0).question)
        prefix = tok.encode(prompt, add_special_tokens=False)
        items = {
            label: {
                "alone": split(tok, label),
                "appended_in_context": tok.encode(prompt + label, add_special_tokens=False)[
                    len(prefix):
                ],
            }
            for label in LABELS
        }
        result[side] = {"items": items, "passes": errors[side] is None, "error": errors[side]}
    result["both"] = {"passes": all(result[s]["passes"] for s in SIDES)}
    return result


def delimiter_tail(backend: HFBackend) -> list[dict[str, Any]]:
    """Tokens that follow the second colour up to End in the rendered twoobj prompt."""
    tok = backend.tokenizer
    end = tok.encode(twoobj.DELIMITER, add_special_tokens=False)
    colours = twoobj.COLOURS[:2]
    second = tok.encode(" " + colours[1], add_special_tokens=False)
    result = []
    for template in range(len(twoobj.TEMPLATES)):
        profile = twoobj.Profile(0, 0, twoobj.OBJECT_PAIRS[0], template, colours)
        content = twoobj.Query(profile, 0, twoobj.COLOURS, 0).prompt((True, True)).content
        rendered = backend.render(content)
        ids = tok.encode(rendered, add_special_tokens=False)
        row: dict[str, Any] = {"template": template, "found": False}
        if len(end) == 1 and len(second) == 1 and ids.count(end[0]) == 1:
            stop = ids.index(end[0])
            starts = [i for i in range(stop) if ids[i] == second[0]]
            if starts:
                tail = ids[starts[-1] + 1 : stop + 1]
                row.update(found=True, distance=len(tail), ids=tail,
                           pieces=[tok.decode([i]) for i in tail])
        result.append(row)
    return result


def concept_config(task: str, holdout: bool) -> concept.Config:
    return concept.Config(
        task=task, receiver="", sender="", receiver_rev="", sender_rev="", out="", rows_out="",
        category_holdout=holdout,
    )


def run_token_filter(c, ds, receiver, sender) -> tuple[dict, bool, str | None, Any]:
    audit: dict[str, Any] = {}
    kept: list = []
    ok, error = passes(
        lambda: kept.append(concept.token_filter(c, ds, receiver, sender, audit))
    )
    if "token_rejected" not in audit:
        raise RuntimeError(f"token_filter failed before its audit: {error}")
    return audit, ok, error, kept[0] if kept else None


def used_by_module(ds, audit) -> dict[str, Any] | None:
    """What token_filter hands to the module (before the receiver prescreen)."""
    if ds is None:
        return None
    by_kind: dict[str, list[str]] = {}
    for item in ds.items:
        by_kind.setdefault(item.kind, []).append(item.key)
    return {"before_screen": audit["before_screen"], "by_type": by_kind}


def concepts(
    backends: dict[str, HFBackend], task: str, holdout: bool, equal_vocab: bool,
    used: dict[str, Any],
) -> dict[str, Any]:
    c = concept_config(task, holdout)
    ds = concept.dataset(c)
    minimum_items, minimum_per_kind = concept.minima(c, ds)
    result: dict[str, Any] = {
        "n_candidates": len(ds.items),
        "minimum": (
            {"items": minimum_items, "per_type": minimum_per_kind}
            if ds.described
            else {"categories": minimum_items, "exemplars_per_category": minimum_per_kind}
        ),
        "minimum_source": "{}, {}".format(
            cite(concept.minima, "(32, 16)" if ds.described
                 else "(12, 4)" if holdout else "(4, 8)"),
            cite(concept.check_size, "if not enough"),
        ),
    }
    if ds.described:
        result["note"] = "Upper bound: the receiver prescreen needs the model and re-checks."
    if holdout:
        result["exact_categories_in_split"] = {
            "value": 12, "source": cite(concept.category_splits, "len(kinds) != 12")
        }

    def summary(audit, ok, error, rejected):
        by_type = audit["eligible_by_type"]
        out = {
            "admissible": sum(by_type.values()),
            "eligible_by_type": by_type,
            "rejected": rejected,
            "passes": ok,
            "error": error,
        }
        if not ds.described:
            out["categories_with_enough_exemplars"] = sum(
                n >= minimum_per_kind for n in by_type.values()
            )
        return out

    admitted = {}
    for side, backend in backends.items():
        tok = backend.tokenizer
        audit, ok, error, _ = run_token_filter(c, ds, backend, backend)
        rejected = set(audit["token_rejected"])
        admitted[side] = {i.key for i in ds.items} - rejected
        details = [
            {
                "item": i.key,
                "reason": "description leak" if ds.described
                and concept.description_leaks(tok, i)
                else "prefix, decode or id conflict"
                if single_token(tok, i.key) and single_token(tok, i.target)
                else "several tokens",
                "target": i.target,
                "item_split": split(tok, " " + i.key),
                "target_split": split(tok, " " + i.target),
            }
            for i in ds.items if i.key in rejected
        ]
        result[side] = summary(audit, ok, error, details)
    both = replace(
        ds, items=tuple(i for i in ds.items if all(i.key in s for s in admitted.values()))
    )
    audit, ok, error, selected = run_token_filter(
        c, both, backends["sender"], backends["sender"]
    )
    if audit["token_rejected"]:
        raise RuntimeError("Intersection is not stable under token_filter")
    if ds.described and ok:
        # token_filter takes the types from the items it receives: a type emptied by
        # the intersection would vanish, so check the full set of types.
        ok, error = passes(
            lambda: concept.check_size(c, both, dict.fromkeys(i.kind for i in ds.items))
        )
    kept = {i.key for i in both.items}
    result["both"] = summary(audit, ok, error, [i.key for i in ds.items if i.key not in kept])
    result["both"]["used_by_module"] = used_by_module(selected, audit)
    used["both"] = selected
    if equal_vocab:
        direct, direct_ok, _, _ = run_token_filter(
            c, ds, backends["receiver"], backends["sender"]
        )
        if (
            direct["eligible_by_type"] != audit["eligible_by_type"]
            or direct["token_rejected"] != result["both"]["rejected"]
            or direct_ok != ok
        ):
            raise RuntimeError("Two-backend token_filter disagrees with the intersection")
        result["both"]["matches_two_backend_token_filter"] = True
    return result


def lexicon(backends: dict[str, HFBackend], size: int) -> dict[str, Any]:
    ds = concept.dataset(concept_config("category", True))
    result: dict[str, Any] = {
        "minimum": size,
        "minimum_source": f"{cite(concept.select_lexicon, 'if len(eligible) < size')} "
        "(size is --lexicon-size, 2048 in the published run)",
    }
    words = {}
    for side, backend in backends.items():
        tok = backend.tokenizer
        count = concept.select_lexicon(tok, 0, ds)["eligible"]
        words[side] = {w for w, _ in concept.select_lexicon(tok, count, ds)["entries"]}
        result[side] = {"admissible": count, "passes": count >= size}
        if count >= size:
            result[side]["sample_sha256"] = concept.select_lexicon(tok, size, ds)["sha256"]
    both = words["sender"] & words["receiver"]
    result["both"] = {
        "admissible": len(both),
        "sender_only": len(words["sender"] - both),
        "receiver_only": len(words["receiver"] - both),
        "passes": len(both) >= size,
    }
    return result


def tally(calls: Iterable[tuple[dict[str, Any], Callable[[], Any]]]) -> dict[str, Any]:
    checked, failed, failures = 0, 0, []
    for context, call in calls:
        checked += 1
        ok, error = passes(call)
        if not ok:
            failed += 1
            if len(failures) < 20:
                failures.append({**context, "error": error})
    return {"checked": checked, "failed": failed, "failures": failures,
            "passes": not failed and checked > 0}


def not_built(reason: str) -> dict[str, Any]:
    return {"checked": 0, "failed": 0, "failures": [{"error": reason}], "passes": False}


def concept_slot_calls(ds, backend, side: str, inventory):
    """The prompts capture_states (and the prescreen) build, one per item and frame."""
    rows = concept.game_rows(
        ds, range(len(ds.items)), range(ds.width), np.random.default_rng(712)
    )
    for row in rows:
        item = ds.items[row.item]
        if side == "sender":
            source = ds.source(row.item, row.template)
            words = [(source, not ds.described)]
            if ds.described:
                words.append((concept.keyword_word("last", source, item, inventory), False))
            question = False
        else:
            words = [(row.target, True), (vocab.FILLER, True)]
            words.append(
                (ds.source(row.item, row.template), False) if ds.described else (item.key, True)
            )
            question = True
        for word, single in words:
            yield (
                {"item": item.key, "template": row.template, "word": word},
                lambda r=row, w=word, q=question, one=single: concept.prompt(
                    ds, backend, r, w, q, one
                ),
            )


def concept_slots(ds, backends: dict[str, HFBackend]) -> dict[str, Any]:
    if ds is None:
        return {s: not_built("token_filter did not return a dataset") for s in SIDES}
    inventory = concept.keyword_list(ds, backends["receiver"].tokenizer)
    result = {}
    for side, backend in backends.items():
        ok, error = passes(
            lambda s=side, b=backend: result.__setitem__(
                s, tally(concept_slot_calls(ds, b, s, inventory))
            )
        )
        if not ok:
            result[side] = not_built(error)
    return result


def lexicon_slot_calls(ds, backend, side: str, entries):
    rows = concept.game_rows(
        ds, range(len(ds.items)), range(ds.width), np.random.default_rng(6011)
    )
    for word, _ in entries:
        for template in range(ds.width):
            yield (
                {"word": word, "template": template},
                lambda r=rows[template], w=word: concept.prompt(
                    ds, backend, r, w, side == "receiver", True
                ),
            )


def lexicon_slots(ds, backends: dict[str, HFBackend], size: int) -> tuple[dict, dict]:
    """The sample the module draws (receiver tokenizer), then an intersection sample."""
    if ds is None:
        missing = {s: not_built("token_filter did not return a dataset") for s in SIDES}
        return missing, {}
    receiver = backends["receiver"].tokenizer
    ok, error = passes(lambda: concept.select_lexicon(receiver, size, ds))
    if not ok:
        return {s: not_built(error) for s in SIDES}, {}
    entries = concept.select_lexicon(receiver, size, ds)["entries"]
    module = {
        side: tally(lexicon_slot_calls(ds, backend, side, entries))
        for side, backend in backends.items()
    }
    sender = backends["sender"].tokenizer
    every = concept.select_lexicon(
        receiver, concept.select_lexicon(receiver, 0, ds)["eligible"], ds
    )["entries"]
    count = concept.select_lexicon(sender, 0, ds)["eligible"]
    admitted = {w for w, _ in concept.select_lexicon(sender, count, ds)["entries"]}
    shared = [e for e in every if e[0] in admitted][:size]
    if shared == list(entries):
        return module, {}
    return module, {
        side: tally(lexicon_slot_calls(ds, backend, side, shared))
        for side, backend in backends.items()
    }


def twoobj_slots(backend) -> dict[str, Any]:
    """twoobj.prepare_rows and verify_variant on every profile, variant and seed."""
    ok, error = passes(lambda: twoobj.verify_tokens(backend))
    if not ok:
        return not_built(error)
    tokens = twoobj.verify_tokens(backend)
    profiles = twoobj.generate_profiles(twoobj.MAX_PROFILES)

    def check(rows):
        source = twoobj.prepare_rows(backend, rows, (True, True), tokens)
        for visible in twoobj.TEXT_SLOTS[1:]:
            variant = twoobj.prepare_rows(backend, rows, visible, tokens)
            twoobj.verify_variant(source, variant, visible)
        twoobj.prepare_rows(backend, rows, None, tokens)

    return tally(
        ({"seed": seed, "object": obj, "batch": n}, lambda r=rows: check(r))
        for seed in SEEDS
        for obj, queries in enumerate(twoobj.seed_queries(profiles, seed))
        for n, rows in enumerate(compose.batches(queries, 64))
    )


def compose_slots(backend, side: str) -> dict[str, Any]:
    """compose_bridge.prepared as the preflight calls it, both noun orders."""
    ok, error = passes(lambda: compose.token_ids(backend))
    if not ok:
        return not_built(error)
    tokens = compose.token_ids(backend)
    config = compose.Config("", "", "", "", "", "", noun_orders="both")
    items = compose.profiles(config.contexts, base_contexts=config.base_contexts)

    def check(rows):
        views = [compose.sender_query(row, config) for row in rows]
        if side == "sender":
            compose.prepared(backend, views, (True, True), tokens, prefix=True)
            return
        source = compose.prepared(backend, rows, (True, True), tokens)
        compose.prepared(backend, views, (True, True), tokens)
        for visible in twoobj.TEXT_SLOTS[1:]:
            variant = compose.prepared(backend, rows, visible, tokens)
            twoobj.verify_variant(source, variant, visible)

    return tally(
        ({"seed": seed, "batch": n}, lambda r=rows: check(r))
        for seed in SEEDS
        for n, rows in enumerate(compose.batches(compose.queries(items, seed), 64))
    )


def before_end_tokens(backend) -> dict[str, Any]:
    """twoobj_controls.prepare_sites, and the token it reads at before_end."""
    ok, error = passes(lambda: twoobj.verify_tokens(backend))
    if not ok:
        return not_built(error)
    tokens = twoobj.verify_tokens(backend)
    profiles = twoobj.generate_profiles(twoobj.MAX_PROFILES)
    read: Counter = Counter()

    def check(rows):
        prepared = twoobj_controls.prepare_sites(backend, rows, tokens)
        for i, position in enumerate((prepared.sites["delimiter"] - 1).tolist()):
            token = int(prepared.batch.input_ids[i, position])
            read[backend.tokenizer.decode([token])] += 1

    result = tally(
        ({"seed": seed, "object": obj, "batch": n}, lambda r=rows: check(r))
        for seed in SEEDS
        for obj, queries in enumerate(twoobj.seed_queries(profiles, seed))
        for n, rows in enumerate(compose.batches(queries, 64))
    )
    result["before_end_tokens"] = dict(read)
    return result


def name_sites(backend) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """The positions namepos and dims read, and the base names they cut in pieces."""
    tok = backend.tokenizer
    read: dict[str, dict[str, set]] = {"namepos": {}, "dims": {}}

    def namepos_call(name, template):
        episode = Episode(name, (name, *[n for n in NAMES if n != name][:3]), template)
        batch = backend.prepare_positioned([namepos.named_prompt(episode, name)])
        token = int(batch.input_ids[0, int(batch.positions[0])])
        read["namepos"].setdefault(name, set()).add(tok.decode([token]))

    def dims_call(target, template):
        positions, ids = dims.name_positions(backend, [ProbeExample(target, template)])
        read["dims"].setdefault(NAMES[target], set()).add(tok.decode([int(ids[0, positions[0]])]))

    results = {
        "namepos": tally(
            ({"name": n, "template": t}, lambda n=n, t=t: namepos_call(n, t))
            for n in NAMES for t in range(len(TEMPLATES))
        ),
        "dims": tally(
            ({"name": name, "template": t}, lambda i=i, t=t: dims_call(i, t))
            for i, name in enumerate(NAMES) for t in range(len(TEMPLATES))
        ),
    }
    fragments = {
        module: {
            name: {"pieces": split(tok, " " + name)["pieces"], "read_at_site": sorted(tokens)}
            for name, tokens in by_name.items() if not single_token(tok, name)
        }
        for module, by_name in read.items()
    }
    return results["namepos"], results["dims"], fragments


def description_words(ds_used, backend: HFBackend) -> dict[str, Any]:
    """Is the last word of each description one token (site description_last_token)?"""
    ds = concept.dataset(concept_config("described", False))
    tok = backend.tokenizer
    used = set() if ds_used is None else {i.key for i in ds_used.items}
    total, exceptions, content_exceptions = 0, [], []
    for item in ds.items:
        for variant, source in enumerate(item.sources):
            total += 1
            last = re.findall(r"[A-Za-z]+", source)[-1]
            where = {"item": item.key, "variant": variant, "used_by_pair": item.key in used}
            if not single_token(tok, last):
                exceptions.append({**where, "word": last, **split(tok, " " + last)})
            eligible, content_last = concept.keywords(tok, source)
            if content_last not in eligible:
                content_exceptions.append({**where, "word": content_last})
    return {
        "descriptions": total,
        "last_word_one_token": total - len(exceptions),
        "exceptions": exceptions,
        "exceptions_among_items_used_by_pair": sum(e["used_by_pair"] for e in exceptions),
        "last_content_word_one_token": total - len(content_exceptions),
        "content_word_exceptions": content_exceptions,
    }


def against_reference(lists: dict, reference: dict) -> dict[str, Any]:
    """Items the holdout run would use, compared with a reference audit (the pilot pair)."""
    mine = lists["categories_holdout"]["both"]["used_by_module"]
    theirs = reference["lists"]["categories_holdout"]["both"]["used_by_module"]
    if mine is None:
        return {"error": "token_filter did not return a dataset"}
    a, b = ({w for words in d["by_type"].values() for w in words} for d in (mine, theirs))
    return {
        "reference_models": {
            s: {k: reference["models"][s][k] for k in ("model_id", "revision")} for s in SIDES
        },
        "categories": sorted(mine["by_type"]),
        "categories_only_here": sorted(set(mine["by_type"]) - set(theirs["by_type"])),
        "categories_only_in_reference": sorted(set(theirs["by_type"]) - set(mine["by_type"])),
        "exemplars": len(a),
        "common": len(a & b),
        "differences_by_type": {
            kind: {
                "only_here": [w for w in words if w not in theirs["by_type"].get(kind, [])],
                "only_in_reference": [
                    w for w in theirs["by_type"].get(kind, []) if w not in words
                ],
            }
            for kind, words in mine["by_type"].items()
            if words != theirs["by_type"].get(kind)
        },
    }


def verdict(
    checks: dict[str, Any],
    needs: Iterable[tuple[str, str]],
    in_context: Iterable[tuple[str, str]] = (),
    guards: dict[str, bool] | None = None,
    not_run: Sequence[str] = (),
) -> dict[str, Any]:
    def failures(wanted):
        return [f"{name}@{side}" for name, side in wanted if not checks[name][side]["passes"]]

    in_context = list(in_context)
    failed, failed_context = failures(needs), failures(in_context)
    blocked = [name for name, ok in (guards or {}).items() if not ok]
    return {
        "items_pass": not failed,
        "failed_lists": failed,
        "in_context_checks_run": [f"{name}@{side}" for name, side in in_context],
        "failed_in_context": failed_context,
        "identity_guards": list(guards or {}),
        "blocking_identity_guards": blocked,
        "executed_checks_pass": not failed and not failed_context and not blocked,
        "checks_not_run": list(not_run),
    }


def on(name: str, *sides: str) -> list[tuple[str, str]]:
    return [(name, side) for side in sides]


def module_verdicts(checks: dict, equal_vocab: bool, equal_files: bool, same_names: bool,
                    same_eligible: bool) -> dict:
    two_objects = [
        *on("colours_twoobj", "receiver"), *on("objects", "receiver"), *on("end", "receiver"),
        *on("unknown", "receiver"), *on("labels", "receiver"),
        *on("twoobj.verify_tokens", "receiver"),
    ]
    ridge_guards = {
        f"tokenizer.json sha256 equal ({cite(ridge.run_ridge_bridge, 'Tokenizer fingerprints')})":
            equal_files,
        f"vocabularies equal ({cite(ridge.run_ridge_bridge, 'Tokenizer vocabularies')})":
            equal_vocab,
        f"eligible name ids equal ({cite(ridge.run_ridge_bridge, 'Eligible name tokens')})":
            same_eligible,
    }
    concept_guards = {
        f"tokenizer.json sha256 equal ({cite(concept.run_concept_bridge, 'Tokenizer finger')})":
            equal_files,
        f"vocabularies equal ({cite(concept.token_filter, 'vocabularies differ')})": equal_vocab,
    }
    vocab_guards = {
        f"vocabularies equal ({cite(vocab.run_vocab_bridge, 'share the same')})": equal_vocab,
        f"16 name ids equal ({cite(vocab.run_vocab_bridge, 'name encodings differ')})":
            same_names,
    }
    concept_common = [*on("someone", "receiver"), *on("labels", "sender", "receiver")]
    end_to_end = "Question invariance and state capture need the model."
    described_not_run = [
        "Receiver prescreen (needs the model): item counts here are upper bounds.",
        "Lexical folds with at least 40 training items (depends on the prescreen).",
        "Keyword words other than the last content word.",
        end_to_end,
    ]
    rows = {
        "ridge_bridge": verdict(
            checks,
            [*on("candidate_names", "both"), *on("someone", "receiver"),
             *on("labels", "sender", "receiver")],
            on("name_slots_in_context", "sender", "receiver"),
            ridge_guards,
        ),
        "vocab_bridge": verdict(
            checks,
            [*on("names16", "both"), *on("vocab_bridge.name_tokens", "sender", "receiver"),
             *on("someone", "receiver"), *on("labels", "sender", "receiver")],
            guards=vocab_guards,
            not_run=[
                "Name and carrier slots in context.",
                "Guard: sender head rows equal receiver embedding rows "
                f"({cite(vocab.run_vocab_bridge, 'vocabulary sizes differ')}); "
                "a model property, not readable from a tokenizer.",
            ],
        ),
        "twoobj": verdict(
            checks, two_objects,
            [*on("twoobj_slots", "receiver"), *on("composition_tail", "receiver")],
        ),
        "twoobj_controls": verdict(
            checks, two_objects,
            [*on("twoobj_slots", "receiver"), *on("before_end", "receiver")],
            not_run=[
                "End probe reproduction against published accuracies (needs the model; "
                "--no-reference records it without blocking)."
            ],
        ),
        "compose_bridge": verdict(
            checks,
            [*on("colours_compose", "both"), *on("objects", "both"), *on("end", "both"),
             *on("unknown", "both"), *on("labels", "sender", "receiver"),
             *on("compose_bridge.token_ids", "sender", "receiver")],
            [*on("compose_slots", "sender", "receiver"),
             *on("composition_tail", "sender", "receiver")],
        ),
        "concept_bridge described": verdict(
            checks, [*on("concepts_described", "both"), *concept_common],
            on("described_slots", "sender", "receiver"), concept_guards, described_not_run,
        ),
        "concept_bridge category": verdict(
            checks, [*on("categories", "both"), *concept_common],
            on("category_slots", "sender", "receiver"), concept_guards, [end_to_end],
        ),
        "concept_bridge category holdout + lexicon": verdict(
            checks,
            [*on("categories_holdout", "both"), *on("lexicon", "both"), *concept_common],
            [*on("category_slots", "sender", "receiver"),
             *on("lexicon_slots", "sender", "receiver")],
            concept_guards, [end_to_end],
        ),
        "namepos": verdict(
            checks, on("labels", "receiver"), on("namepos_sites", "receiver"),
            not_run=["Matched source/carrier rows (position checks) and interventions."],
        ),
        "dims": verdict(
            checks, on("labels", "sender", "receiver"),
            on("dims_sites", "sender", "receiver"),
            not_run=["The 'someone' replacement prompts."],
        ),
        "stage0, posctl, anchors": verdict(
            checks, on("labels", "sender", "receiver"),
            not_run=["Their prompts in context."],
        ),
    }
    if any(f.startswith("names16@") for f in rows["vocab_bridge"]["failed_lists"]):
        rows["vocab_bridge"]["option_not_audited"] = (
            "This verdict is for the default 16 names. vocab_bridge --identities takes 16 "
            "other names (distinct strict-mask prefixes); see "
            "lists.names16.replacement_candidates_both."
        )
    return rows


def audit(paths: dict[str, str], ids: dict[str, str], revisions: dict[str, str],
          lexicon_size: int = LEXICON_SIZE,
          reference: dict[str, Any] | None = None) -> dict[str, Any]:
    backends, errors, models = {}, {}, {}
    for side in SIDES:
        backend, errors[side] = load_backend(paths[side], revisions[side])
        backends[side] = backend
        tok = backend.tokenizer
        models[side] = {
            "model_id": ids[side],
            "revision": revisions[side],
            "tokenizer_json_sha256": ridge.fingerprint(paths[side]),
            "tokenizer_config_sha256": file_sha256(Path(paths[side]) / "tokenizer_config.json"),
            "vocab_size": len(tok.get_vocab()),
            "pad_token": getattr(tok, "pad_token", None),
            "pad_token_id": tok.pad_token_id,
            "has_chat_template": bool(tok.chat_template),
        }
    equal_vocab = (
        backends["sender"].tokenizer.get_vocab() == backends["receiver"].tokenizer.get_vocab()
    )
    equal_files = (
        models["sender"]["tokenizer_json_sha256"] == models["receiver"]["tokenizer_json_sha256"]
    )
    same_names = all(
        split(backends["sender"].tokenizer, " " + n)["ids"]
        == split(backends["receiver"].tokenizer, " " + n)["ids"]
        for n in NAMES
    )

    eligible = [ridge.filter_names(backends[s].tokenizer, minimum=0) for s in SIDES]
    same_eligible = eligible[0] == eligible[1]

    name_source = cite(vocab.name_tokens, "leading_space_token(")
    two_source = cite(twoobj.verify_tokens, "if len(ids) != 1")
    compose_source = cite(compose.token_ids, "if len(encoded) != 1")
    names16 = fixed_list(backends, NAMES, len(NAMES), name_source)
    lists: dict[str, Any] = {
        "names16": names16,
        "candidate_names": candidate_names(backends),
        "colours_twoobj": fixed_list(backends, twoobj.COLOURS, len(twoobj.COLOURS), two_source),
        "colours_compose": fixed_list(
            backends, compose.COLOURS, len(compose.COLOURS), compose_source
        ),
        "objects": fixed_list(backends, NOUNS, len(NOUNS), two_source),
        "end": fixed_list(backends, (twoobj.DELIMITER,), 1, two_source, bare=True),
        "unknown": fixed_list(backends, (twoobj.FILLER,), 1, two_source),
        "someone": fixed_list(
            backends, (vocab.FILLER,), 1,
            cite(vocab.run_vocab_bridge, "filler_id = leading_space_token"),
        ),
        "labels": labels(backends, errors),
    }
    names16["replacement_candidates_both"] = [
        n for n in lists["candidate_names"]["both"]["names"] if n not in NAMES
    ]
    lists["name_slots_in_context"] = slots_in_context(backends, lists["candidate_names"])
    described, category, holdout = {}, {}, {}
    lists["concepts_described"] = concepts(backends, "described", False, equal_vocab, described)
    lists["categories"] = concepts(backends, "category", False, equal_vocab, category)
    lists["categories_holdout"] = concepts(backends, "category", True, equal_vocab, holdout)
    lists["lexicon"] = lexicon(backends, lexicon_size)

    module_calls: dict[str, dict] = {}
    for name, call in (
        ("twoobj.verify_tokens", twoobj.verify_tokens),
        ("compose_bridge.token_ids", compose.token_ids),
        ("vocab_bridge.name_tokens", lambda b: vocab.name_tokens(b.tokenizer)),
    ):
        module_calls[name] = {
            side: dict(zip(("passes", "error"), passes(lambda f=call, b=backend: f(b)),
                           strict=True))
            for side, backend in backends.items()
        }

    lexicon_module, lexicon_shared = lexicon_slots(holdout["both"], backends, lexicon_size)
    sites = {side: name_sites(backend) for side, backend in backends.items()}
    tails = {s: delimiter_tail(b) for s, b in backends.items()}
    context: dict[str, Any] = {
        "name_slots_in_context": lists.pop("name_slots_in_context"),
        "described_slots": concept_slots(described["both"], backends),
        "category_slots": concept_slots(holdout["both"], backends),
        "lexicon_slots": lexicon_module,
        "twoobj_slots": {"receiver": twoobj_slots(backends["receiver"])},
        "before_end": {s: before_end_tokens(b) for s, b in backends.items()},
        "compose_slots": {s: compose_slots(b, s) for s, b in backends.items()},
        "composition_tail": {
            s: {"checked": len(rows), "passes": all(r["found"] for r in rows)}
            for s, rows in tails.items()
        },
        "namepos_sites": {s: sites[s][0] for s in SIDES},
        "dims_sites": {s: sites[s][1] for s in SIDES},
    }
    rendered = {}
    for side, backend in backends.items():
        with suppress(ValueError):
            rendered[side] = backend.render("{content}")

    return {
        "tool": "experiments/pair_audit/tokenizer_audit.py",
        "tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "versions": {p: version(p) for p in ("transformers", "tokenizers")},
        "revision_source": "Declared by the caller (--sender-rev, --receiver-rev); "
        "not verified against the files. See the file sha256.",
        "reimplemented": [
            "Fixed word lists: the per-list counts and the one-token test of the bare End "
            "word restate the rule of twoobj.verify_tokens; module verdicts also require the "
            "pilot's own functions (module_function_calls)."
        ],
        "derived": "'both' counts intersect the per-side results of the pilot functions.",
        "models": models,
        "vocabularies_equal": equal_vocab,
        "tokenizer_json_equal": equal_files,
        "chat_template_rendering": rendered,
        "modules": module_verdicts(
            {**lists, **context, **module_calls}, equal_vocab, equal_files, same_names,
            same_eligible,
        ),
        "module_function_calls": module_calls,
        "types_in_concepts": dict(Counter(k for k, *_ in concept_data.CONCEPTS)),
        "composition_tail_to_end": tails,
        "base_names_read_as_fragments": {s: sites[s][2] for s in SIDES},
        "description_last_word": {
            s: description_words(described["both"], b) for s, b in backends.items()
        },
        "intersection_lexicon_slots": lexicon_shared,
        "holdout_against_reference": (
            None if reference is None else against_reference(lists, reference)
        ),
        "context_checks": context,
        "lists": lists,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for side in SIDES:
        parser.add_argument(f"--{side}", required=True, help="local tokenizer directory")
        parser.add_argument(f"--{side}-id", required=True)
        parser.add_argument(f"--{side}-rev", required=True, help="40-hex Hub commit")
    parser.add_argument("--lexicon-size", type=int, default=LEXICON_SIZE)
    parser.add_argument("--reference", help="audit JSON of the pilot pair, to compare items")
    parser.add_argument("--out", required=True)
    args = vars(parser.parse_args(argv))
    result = audit(
        {s: args[s] for s in SIDES},
        {s: args[f"{s}_id"] for s in SIDES},
        {s: args[f"{s}_rev"] for s in SIDES},
        args["lexicon_size"],
        json.loads(Path(args["reference"]).read_text()) if args["reference"] else None,
    )
    with Path(args["out"]).open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=1)
        out.write("\n")
    for name, row in result["modules"].items():
        print(f"{name}: items_pass={row['items_pass']} "
              f"executed_checks_pass={row['executed_checks_pass']} "
              f"failed={row['failed_lists'] + row['failed_in_context']} "
              f"guards={len(row['blocking_identity_guards'])}")


if __name__ == "__main__":
    main()
