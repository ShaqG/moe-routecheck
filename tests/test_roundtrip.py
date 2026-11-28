import unittest

from moe_routecheck.roundtrip import cpu_combine, run_case
from moe_routecheck.routing import Case, generated_cases, reference


CASE = Case(4, 64, (1, 5, 9), ((0, 2), (0, 1), (2, 0)))


class RoundTripTests(unittest.TestCase):
    def test_all_generated_cases_match_independent_reference(self):
        for case in generated_cases():
            with self.subTest(tokens=len(case.token_ids), topk=case.topk):
                self.assertEqual(run_case(case, reference, cpu_combine).max_error(), 0)

    def test_swapping_weights_changes_only_the_selected_token(self):
        result = run_case(CASE, reference, cpu_combine, inject=True)
        self.assertEqual(result.max_error(), 8)
        self.assertNotEqual(result.expected[0], result.actual[0])
        self.assertEqual(result.expected[1:], result.actual[1:])

    def test_rejects_missing_output_columns(self):
        result = run_case(CASE, reference, cpu_combine)
        result.actual[0].pop()
        with self.assertRaisesRegex(ValueError, "output shape"):
            result.max_error()


if __name__ == "__main__":
    unittest.main()
