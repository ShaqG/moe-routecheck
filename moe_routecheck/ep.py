"""Two-rank differential check for expert-parallel MoE dispatch and combine."""

import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path

from .roundtrip import RoundTrip, ascend_combine, cpu_combine, cpu_expected, routing_weights
from .routing import Case, ascend_backend, check, reference


EXPERTS_PER_RANK = 4
WIDTH = 64
SCENARIOS = {
    "balanced": (((0, 4), (1, 5), (6, 2)), ((4, 0), (5, 2), (7, 3))),
    "uneven": (((0, 1), (0, 2), (0, 4)), ((0, 1), (0, 5))),
    "empty-receiver": (((0, 1), (0, 2)), ((2, 3),)),
}


def fixture(name, rank):
    routes = SCENARIOS[name][rank]
    tokens = tuple(10 * rank + i for i in range(len(routes)))
    return Case(2 * EXPERTS_PER_RANK, WIDTH, tokens, routes)


def split_counts(expert_counts):
    return [sum(expert_counts[start:start + EXPERTS_PER_RANK])
            for start in range(0, len(expert_counts), EXPERTS_PER_RANK)]


def wire_counts(counts):
    # Empty peer splits still participate in the collective with one dummy row.
    return [max(1, count) for count in counts]


def exchange(torch, dist, tensor, send, receive):
    """Exchange rank-ordered slices with an explicit wire rule for empty splits."""
    wire_send, wire_receive = wire_counts(send), wire_counts(receive)
    if wire_send != send:
        padded, offset = [], 0
        for count in send:
            padded.append(tensor[offset:offset + count] if count else tensor.new_zeros((1, *tensor.shape[1:])))
            offset += count
        tensor = torch.cat(padded, dim=0)
    output = tensor.new_empty((sum(wire_receive), *tensor.shape[1:]))
    dist.all_to_all_single(output, tensor.contiguous(), wire_receive, wire_send)
    if wire_receive == receive:
        return output
    slices = [part[:count] for part, count in zip(torch.split(output, wire_receive), receive) if count]
    return torch.cat(slices, dim=0) if slices else output[:0]


def run_scenario(torch, dist, name, rank, device, dispatch, combine):
    case = fixture(name, rank)
    packed = dispatch(case)
    mismatch = check(case, packed)
    if mismatch:
        raise ValueError(f"{name} rank {rank}: {mismatch.kind}: {mismatch.detail}")

    send = split_counts(packed.counts)
    send_counts = torch.tensor(send, dtype=torch.int32, device=device)
    recv_counts = torch.empty_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts)
    receive = recv_counts.cpu().tolist()

    flat_experts = [expert for row in case.routes for expert in row]
    packed_experts = [flat_experts[slot] for slot in packed.source_slots]
    rows = torch.tensor(packed.rows, dtype=torch.float16, device=device)
    expert_ids = torch.tensor(packed_experts, dtype=torch.int32, device=device)
    incoming = exchange(torch, dist, rows, send, receive)
    incoming_ids = exchange(torch, dist, expert_ids, send, receive)
    owners = incoming_ids.cpu().tolist()
    belongs_here = all(expert // EXPERTS_PER_RANK == rank for expert in owners)

    # Distinct expert offsets make row swaps and lost scales observable.
    if owners:
        offsets = (incoming_ids.to(torch.float16) + 1) * 8
        incoming = incoming + offsets.unsqueeze(1)
    returned = exchange(torch, dist, incoming, receive, send)
    inverse = [0] * len(flat_experts)
    for position, source_slot in enumerate(packed.source_slots):
        inverse[source_slot] = position
    weights = routing_weights(case)
    actual = combine(returned.cpu().tolist(), inverse, weights)
    error = RoundTrip(cpu_expected(case, weights), actual).max_error()

    local = torch.tensor([*send, *receive, float(belongs_here), error], dtype=torch.float32, device=device)
    stats = [torch.empty_like(local) for _ in range(2)]
    dist.all_gather(stats, local)
    rows = [item.cpu().tolist() for item in stats]
    summary = []
    for i, row in enumerate(rows):
        summary.append({"rank": i, "send": list(map(int, row[:2])), "recv": list(map(int, row[2:4])),
                        "owners_ok": bool(row[4]), "max_abs_error": row[5] if math.isfinite(row[5]) else None})
    return {"scenario": name, "ranks": summary,
            "ok": all(item["owners_ok"] and item["max_abs_error"] == 0 for item in summary)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("gloo", "hccl"), default="gloo")
    parser.add_argument("--json", type=Path, help="write the rank-0 result")
    args = parser.parse_args()

    import torch
    import torch.distributed as dist

    if os.environ.get("WORLD_SIZE") != "2":
        parser.error("launch with torchrun --nproc-per-node=2 (see README)")
    rank = int(os.environ["RANK"])
    device = "cpu"
    dispatch, combine = reference, cpu_combine
    if args.backend == "hccl":
        import torch_npu  # noqa: F401 - registers HCCL and Ascend operators

        device = f"npu:{int(os.environ['LOCAL_RANK'])}"
        torch.npu.set_device(device)
        dispatch, combine = ascend_backend(device), ascend_combine(device)

    timeout = timedelta(seconds=120 if args.backend == "hccl" else 45)
    dist.init_process_group(args.backend, timeout=timeout)
    try:
        trials = [run_scenario(torch, dist, name, rank, device, dispatch, combine) for name in SCENARIOS]
        ok = all(item["ok"] for item in trials)
        if rank == 0:
            summary = {"check": "expert_parallel", "backend": args.backend, "ok": ok, "scenarios": trials}
            if args.json:
                args.json.parent.mkdir(parents=True, exist_ok=True)
                args.json.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print(json.dumps(summary, allow_nan=False), flush=True)
        return 0 if ok else 1
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
