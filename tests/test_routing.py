from dataclasses import replace
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

from moe_routecheck.routing import Case, check, injected_bug, load_case, make_case, reference, shrink, write_repro


class RouteCheckTests(unittest.TestCase):
    def setUp(self):
        self.case = Case(4, 4, (12, 28), ((0, 1), (0, 2)))

    def test_accepts_different_order_within_expert(self):
        packed = reference(self.case)
        packed.rows[0], packed.rows[1] = packed.rows[1], packed.rows[0]
        packed.source_slots[0], packed.source_slots[1] = packed.source_slots[1], packed.source_slots[0]
        self.assertIsNone(check(self.case, packed))

    def test_rejects_slot_assigned_to_wrong_expert(self):
        packed = reference(self.case)
        packed.rows[0], packed.rows[2] = packed.rows[2], packed.rows[0]
        packed.source_slots[0], packed.source_slots[2] = packed.source_slots[2], packed.source_slots[0]
        self.assertEqual(check(self.case, packed).kind, "expert-group")

    def test_detects_bad_rows_and_counts(self):
        packed = reference(self.case)
        self.assertEqual(check(self.case, replace(packed, counts=[0] * 4)).kind, "expert-counts")
        packed.rows[0][0] = -1
        self.assertEqual(check(self.case, packed).kind, "row-content")

    def test_shrinks_and_replays_realized_case(self):
        case = make_case(random.Random(7), "hot", 64, 8, 2, 64)
        small = shrink(case, injected_bug, "source-map")
        self.assertEqual(len(small.token_ids), 2)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "case.json"
            write_repro(small, check(small, injected_bug(small)), path)
            self.assertEqual(load_case(path), small)
            self.assertEqual(check(small, injected_bug(small)).kind, "source-map")


if __name__ == "__main__":
    unittest.main()
