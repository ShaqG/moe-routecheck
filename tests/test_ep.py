import unittest

from moe_routecheck.ep import SCENARIOS, fixture, split_counts, wire_counts
from moe_routecheck.routing import reference


class ExpertParallelFixtureTests(unittest.TestCase):
    def test_intended_peer_splits(self):
        expected = {"balanced": [[3, 3], [3, 3]], "uneven": [[5, 1], [3, 1]],
                    "empty-receiver": [[4, 0], [2, 0]]}
        for name in SCENARIOS:
            sent = [split_counts(reference(fixture(name, rank)).counts) for rank in (0, 1)]
            self.assertEqual(sent, expected[name])

    def test_empty_peer_gets_one_wire_row(self):
        self.assertEqual(wire_counts([4, 0]), [4, 1])
        self.assertEqual(wire_counts([0, 0]), [1, 1])
