"""Verify and explain MoE dispatch and weighted combine."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path

from .routing import ascend_backend, check, generated_cases, reference, token_row


@dataclass
class RoundTrip:
    expected: list
    actual: list

    def max_error(self):
        if len(self.expected) != len(self.actual) or any(
            len(a) != len(b) for a, b in zip(self.expected, self.actual)
        ):
            raise ValueError("combine output shape differs from the CPU reference")
        return max(abs(a - b) if math.isfinite(b) else math.inf
                   for expected, actual in zip(self.expected, self.actual)
                   for a, b in zip(expected, actual))


def routing_weights(case):
    weights = [1.0]
    if case.topk > 1:
        weights = [0.75] + [0.25 / 2**i for i in range(1, case.topk - 1)]
        weights.append(1.0 - sum(weights))
    return [weights[i % case.topk:] + weights[:i % case.topk] for i in range(len(case.token_ids))]


def expert_forward(row, expert):
    # Distinguish experts and preserve exact FP16 values for the generated suite.
    return [value + 8 * (expert + 1) for value in row]


def cpu_expected(case, weights):
    result = []
    for token, routes, scales in zip(case.token_ids, case.routes, weights):
        row = token_row(token, case.width)
        branches = [expert_forward(row, expert) for expert in routes]
        result.append([sum(weight * value for weight, value in zip(scales, values))
                       for values in zip(*branches)])
    return result


def cpu_combine(rows, source_to_packed, weights):
    result = []
    topk = len(weights[0])
    for start, scales in enumerate(weights):
        packed = source_to_packed[start * topk:(start + 1) * topk]
        ordered_rows = [rows[i] for i in packed]
        result.append([sum(weight * value for weight, value in zip(scales, values))
                       for values in zip(*ordered_rows)])
    return result


def ascend_combine(device):
    import torch

    def combine(rows, source_to_packed, weights):
        expanded = torch.tensor(rows, dtype=torch.float16, device=device)
        mapping = torch.tensor(source_to_packed, dtype=torch.int32, device=device)
        scales = torch.tensor(weights, dtype=torch.float16, device=device)
        # Drop-pad mode 2 consumes the inverse permutation in token-major order.
        output = torch.ops.npu.npu_moe_finalize_routing(expanded, None, None, None, scales, mapping, None, 2)
        return output.cpu().tolist()

    return combine


def run_case(case, dispatch, combine, *, inject=False):
    packed = dispatch(case)
    mismatch = check(case, packed)
    if mismatch:
        raise ValueError(f"{mismatch.kind}: {mismatch.detail}")
    weights = routing_weights(case)
    expert_ids = [expert for experts in case.routes for expert in experts]
    inverse = [0] * len(expert_ids)
    expert_rows = []
    for packed_row, slot in enumerate(packed.source_slots):
        inverse[slot] = packed_row
        expert_rows.append(expert_forward(packed.rows[packed_row], expert_ids[slot]))
    applied_weights = weights
    if inject:
        applied_weights = [weights[0][::-1], *weights[1:]]
    return RoundTrip(cpu_expected(case, weights), combine(expert_rows, inverse, applied_weights))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("reference", "ascend"), default="reference")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--json", type=Path, help="write aggregate check results as JSON")
    args = parser.parse_args()
    try:
        dispatch, combine = reference, cpu_combine
        if args.backend == "ascend":
            dispatch, combine = ascend_backend(args.device), ascend_combine(args.device)
        count = 0
        for count, case in enumerate(generated_cases(), 1):
            error = run_case(case, dispatch, combine).max_error()
            if error:
                raise ValueError(f"case {count} ({len(case.token_ids)} tokens, top-{case.topk}): max absolute error {error:g}")
        summary = {"check": "roundtrip", "backend": args.backend, "cases": count, "max_abs_error": 0}
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary))
        return 0
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"Round trip check failed: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
