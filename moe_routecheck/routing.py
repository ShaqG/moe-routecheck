"""Check unquantized MoE routing against an independent reference."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import random


@dataclass(frozen=True)
class Case:
    expert_count: int
    width: int
    token_ids: tuple[int, ...]
    routes: tuple[tuple[int, ...], ...]

    def __post_init__(self):
        if type(self.expert_count) is not int or not 1 <= self.expert_count <= 1024:
            raise ValueError("expert_count must be an integer in [1, 1024]")
        if type(self.width) is not int or not 1 <= self.width <= 8192:
            raise ValueError("width must be an integer in [1, 8192]")
        if not self.routes or len(self.routes) != len(self.token_ids):
            raise ValueError("each token must have a route")
        if any(type(i) is not int or not 0 <= i < 1024 for i in self.token_ids):
            raise ValueError("token IDs must be integers in [0, 1024)")
        if len(set(self.token_ids)) != len(self.token_ids):
            raise ValueError("token IDs must be unique")
        for row in self.routes:
            if not row or len(row) != self.topk or len(set(row)) != len(row):
                raise ValueError("routes must have uniform top-k with distinct expert IDs")
            if any(type(i) is not int or not 0 <= i < self.expert_count for i in row):
                raise ValueError("expert ID outside the configured range")

    @property
    def topk(self):
        return len(self.routes[0])

    def select(self, indexes):
        return replace(self, token_ids=tuple(self.token_ids[i] for i in indexes),
                       routes=tuple(self.routes[i] for i in indexes))


@dataclass(frozen=True)
class Dispatch:
    rows: list[list[float]]
    source_slots: list[int]
    counts: list[int]


@dataclass(frozen=True)
class Mismatch:
    kind: str
    detail: str


def token_row(token_id, width):
    # The first lane identifies the row. Every value is exact in float16.
    return [token_id] + [(token_id * 17 + i * 13) % 127 - 63 for i in range(1, width)]


def reference(case):
    buckets = [[] for _ in range(case.expert_count)]
    for token, experts in enumerate(case.routes):
        for rank, expert in enumerate(experts):
            buckets[expert].append(token * case.topk + rank)
    slots = [slot for bucket in buckets for slot in bucket]
    return Dispatch(
        [token_row(case.token_ids[slot // case.topk], case.width) for slot in slots],
        slots,
        [len(bucket) for bucket in buckets],
    )


def check(case, observed):
    expected_experts = [expert for experts in case.routes for expert in experts]
    histogram = Counter(expected_experts)
    expected_counts = [histogram[i] for i in range(case.expert_count)]
    if observed.counts != expected_counts:
        return Mismatch("expert-counts", f"expected {expected_counts}, got {observed.counts}")
    n = len(expected_experts)
    if len(observed.rows) != n or len(observed.source_slots) != n:
        return Mismatch("dispatch-size", f"expected {n} routes, got {len(observed.rows)} rows and {len(observed.source_slots)} slots")
    seen = set()
    packed = 0
    for expert, count in enumerate(expected_counts):
        for _ in range(count):
            slot = observed.source_slots[packed]
            if type(slot) is not int or not 0 <= slot < n or slot in seen:
                return Mismatch("source-map", f"packed row {packed} has an invalid or repeated source slot {slot}")
            if expected_experts[slot] != expert:
                return Mismatch("expert-group", f"source slot {slot} belongs to expert {expected_experts[slot]}, got {expert}")
            token = case.token_ids[slot // case.topk]
            if observed.rows[packed] != token_row(token, case.width):
                return Mismatch("row-content", f"packed row {packed} for expert {expert} differs from token {token}")
            seen.add(slot)
            packed += 1
    return None


def shrink(case, backend, mismatch_kind):
    """Remove token groups while keeping the same failure class and tensor width."""
    granularity = 2
    while len(case.token_ids) > 1:
        size = len(case.token_ids)
        span = (size + granularity - 1) // granularity
        for start in range(0, size, span):
            kept = tuple(range(start)) + tuple(range(min(size, start + span), size))
            if not kept:
                continue
            candidate = case.select(kept)
            try:
                mismatch = check(candidate, backend(candidate))
            except RuntimeError:
                # A backend may reject a shape after tokens have been removed.
                continue
            if mismatch and mismatch.kind == mismatch_kind:
                case = candidate
                granularity = max(2, granularity - 1)
                break
        else:
            if granularity >= size:
                break
            granularity = min(size, granularity * 2)
    return case


def make_case(rng, pattern, tokens, experts, topk, width):
    if pattern == "balanced":
        routes = [tuple((token * topk + k) % experts for k in range(topk)) for token in range(tokens)]
    elif pattern == "hot":
        routes = [(0, *rng.sample(range(1, experts), topk - 1)) for _ in range(tokens)]
    else:
        routes = [tuple(rng.sample(range(max(topk, experts // 2)), topk)) for _ in range(tokens)]
    return Case(experts, width, tuple(range(tokens)), tuple(routes))


def generated_cases(seed=7):
    rng = random.Random(seed)
    for pattern in ("balanced", "hot", "sparse"):
        for tokens in (1, 3, 17, 33, 64):
            for topk in (1, 2, 4):
                yield make_case(rng, pattern, tokens, 8, topk, 64)


def injected_bug(case):
    routed = reference(case)
    if case.expert_count >= 2 and routed.counts[0] >= 2:
        slots = routed.source_slots.copy()
        slots[1] = slots[0]
        return replace(routed, source_slots=slots)
    return routed


def ascend_backend(device):
    import torch
    import torch_npu  # noqa: F401 - registers torch.ops.npu

    def dispatch(case):
        x = torch.tensor([token_row(i, case.width) for i in case.token_ids], dtype=torch.float16).to(device)
        experts = torch.tensor(case.routes, dtype=torch.int32).to(device)
        n = len(case.token_ids) * case.topk
        expanded, scatter, counts, _ = torch.ops.npu.npu_moe_init_routing_v2(
            x, experts, active_num=n, expert_num=case.expert_count, drop_pad_mode=0,
            expert_tokens_num_type=1, expert_tokens_num_flag=True,
            active_expert_range=[0, case.expert_count], quant_mode=-1, row_idx_type=1,
        )
        return Dispatch(expanded.cpu().tolist(), scatter.cpu().reshape(-1).tolist(), counts.cpu().reshape(-1).tolist())

    return dispatch


def write_repro(case, mismatch, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"case": asdict(case), "mismatch": asdict(mismatch)}, indent=2) + "\n", encoding="utf-8")
    print(f"{mismatch.kind}: {mismatch.detail}\nReproducer: {out.resolve()}")


def load_case(path):
    saved = json.loads(path.read_text(encoding="utf-8"))["case"]
    return Case(saved["expert_count"], saved["width"], tuple(saved["token_ids"]),
                tuple(tuple(row) for row in saved["routes"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("reference", "ascend", "injected-bug"), default="reference")
    parser.add_argument("--device", default="npu:0", help="torch device for the Ascend backend")
    commands = parser.add_subparsers(dest="command", required=True)
    probe = commands.add_parser("probe", help="check generated routing cases")
    probe.add_argument("--seed", type=int, default=7)
    probe.add_argument("--out", type=Path, default=Path("runs/repro.json"))
    replay = commands.add_parser("replay", help="check a saved reproducer")
    replay.add_argument("path", type=Path)
    demo = commands.add_parser("demo", help="shrink an intentionally broken backend on CPU")
    demo.add_argument("--out", type=Path, default=Path("runs/demo.json"))
    args = parser.parse_args()

    if args.command == "demo":
        original = make_case(random.Random(7), "hot", 64, 8, 2, 64)
        failure = check(original, injected_bug(original))
        minimal = shrink(original, injected_bug, failure.kind)
        print(f"Injected duplicate-route bug: {len(original.token_ids)} to {len(minimal.token_ids)} tokens")
        write_repro(minimal, check(minimal, injected_bug(minimal)), args.out)
        return 0

    try:
        if args.backend == "ascend":
            backend = ascend_backend(args.device)
        else:
            backend = reference if args.backend == "reference" else injected_bug
        if args.command == "replay":
            case = load_case(args.path)
            mismatch = check(case, backend(case))
            if mismatch:
                print(f"{mismatch.kind}: {mismatch.detail}")
                return 1
            print("Reproducer passed")
            return 0

        count = 0
        for case in generated_cases(args.seed):
            mismatch = check(case, backend(case))
            if mismatch:
                minimal = shrink(case, backend, mismatch.kind)
                confirmed = check(minimal, backend(minimal))
                if confirmed and confirmed.kind == mismatch.kind:
                    write_repro(minimal, confirmed, args.out)
                else:
                    print("The reduced case was unstable. Saving the original failing input.")
                    write_repro(case, mismatch, args.out)
                return 1
            count += 1
        print(f"Checked {count} generated cases on {args.backend}")
        return 0
    except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError) as error:
        print(f"Could not run the check: {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
