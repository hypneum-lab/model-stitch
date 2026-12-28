"""Synthetic integration checks before acquiring any model data."""

import copy
import io
import json
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from . import granite_double as d

cb = d.cb


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = d.schedule.design()
        cls.items = cb.profiles(32, base_contexts=16)

    def test_schedule_and_exclusion(self):
        d.validate(self.plan)
        for key in ("train_pairs", "train_contexts"):
            broken = copy.deepcopy(self.plan)
            x = broken["fits"][0]
            x[key][0] = x["test" + key[5:]][0]
            with self.assertRaises(ValueError):
                d.validate(broken)

    def test_wrong_profile_mapping(self):
        items = list(self.items)
        items[0], items[1] = items[1], items[0]
        with self.assertRaisesRegex(ValueError, "profile factors"):
            d.rows_for(items, self.plan, d.schedule.SEEDS[0])

    def test_query_carriers(self):
        for seed in d.schedule.SEEDS:
            rows, maps = d.rows_for(self.items, self.plan, seed)
            for x in self.plan["fits"]:
                ids = {p * 32 + c for p in x["test_pairs"] for c in x["test_contexts"]}
                for mapping in maps.values():
                    self.assertEqual(ids, {mapping[i] for i in ids})
            self.assertEqual(len(rows), 1920)

    def test_fit_and_writer(self):
        seed = d.schedule.SEEDS[0]
        rows, maps = d.rows_for(self.items, self.plan, seed)
        receiver = SimpleNamespace(device=torch.device("cpu"))
        cfg = cb.Config(
            sender="s",
            sender_rev=d.REVISIONS[0],
            receiver="r",
            receiver_rev=d.REVISIONS[1],
            out="out",
            rows_out="rows",
            seeds=(seed,),
            sender_blocks=(11,),
            receiver_blocks=(0,),
            noun_orders="both",
            batch_size=96,
            smoke=False,
        )
        cfg.validate()
        torch.manual_seed(28100)
        bank = {(site, 11): torch.randn(960, 8) for site in ("first", "second", "delimiter")}
        out = io.StringIO()
        with (
            mock.patch.object(cb, "prepared", return_value=None),
            mock.patch.object(cb, "score", side_effect=lambda *a: torch.randn(96, 4)) as predict,
        ):
            d.evaluate_fit(
                cfg,
                receiver,
                bank,
                torch.randn(960, 16),
                rows,
                maps,
                None,
                self.plan["fits"][0],
                seed,
                out,
            )
            self.assertEqual(predict.call_count, 13)
        records = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(len(records), 1248)
        self.assertEqual(sum(r["condition"] == "swapped" for r in records), 384)
        self.assertEqual(sum(r["condition"] == "receiver_to_receiver" for r in records), 96)


if __name__ == "__main__":
    unittest.main()
