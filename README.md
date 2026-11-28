# MoE RouteCheck

English · [简体中文](README.zh-CN.md)

A command-line correctness checker for MoE routing. Synthetic inputs exercise token re-ordering, expert assignment, the cross-rank round trip, and weighted combine, and every result is compared against an independent CPU reference. The two-rank check sends token rows over a real collective, applies an expert-specific transform, and verifies the returned output for each original token. All checks run as command-line tasks and need no model weights.

## Run from a clone

Python 3.10+ is sufficient for the CPU reference checks and unit tests.

```sh
git clone https://github.com/ShaqG/moe-routecheck.git
cd moe-routecheck
python -m moe_routecheck.routing probe
python -m moe_routecheck.roundtrip
python -m unittest discover -s tests -v
```

The first command validates 45 generated dispatch cases. The second checks the full FP16-representable arithmetic against a CPU oracle and prints one JSON summary. Use `--json runs/roundtrip.json` to save it. An optional `python -m pip install -e .` installs the `moe-routecheck` and `moe-roundtrip` commands.

## Single-device NPU checks

Use a Linux environment with matching PyTorch, torch_npu, and CANN. Source the CANN environment and select a device allocated to you.

```sh
python -m moe_routecheck.routing --backend ascend --device npu:0 probe
python -m moe_routecheck.roundtrip --backend ascend --device npu:0
```

The verifier exercises `npu_moe_init_routing_v2` and `npu_moe_finalize_routing` without quantization or dropping tokens. It accepts any ordering of rows within an expert. An expert-specific offset exposes row swaps and weight mistakes, while keeping output values exactly representable for the test inputs. [Dispatch operator](https://www.hiascend.com/document/detail/en/Pytorch/2610/apiref/customapi/docs/en/custom_APIs/torch_npu/torch_npu-npu_moe_init_routing_v2.md) · [Combine operator](https://www.hiascend.com/document/detail/en/Pytorch/2610/apiref/customapi/docs/en/custom_APIs/torch_npu/torch_npu-npu_moe_finalize_routing.md)

## Two-rank expert parallel check

Run on one Linux host with two visible Ascend devices for HCCL, or use PyTorch with Gloo on CPU. Each rank owns four experts and packs its local token routes by destination. The first all-to-all sends packed token rows and expert IDs. The second returns transformed rows in source order. Weighted combine uses the inverse row map to restore each token and is checked against the reference.

```sh
torchrun --nnodes=1 --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29557 \
  --module moe_routecheck.ep --backend gloo
torchrun --nnodes=1 --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29557 \
  --module moe_routecheck.ep --backend hccl --json runs/ep-hccl.json
```

Each run covers balanced traffic, uneven traffic, and a rank that receives zero expert work. A logical zero-sized peer segment has one dummy row on the wire. The receiver removes it before expert work, and the return path uses the same rule. Rank 0 emits per-rank logical send and receive counts, ownership checks, and maximum absolute error. A failed check exits nonzero. [PyTorch collective API](https://docs.pytorch.org/docs/stable/distributed.html#torch.distributed.all_to_all_single)

All three scenarios passed on CPU Gloo and on a two-device Ascend A5 run with HCCL. Both ranks matched the CPU reference exactly in each scenario.

## Reproduce a mismatch

Dispatch mismatches are saved as standalone JSON. The reducer removes token groups while preserving hidden width, top-k, expert count, and the failure class. Replay the saved input with the same backend:

```sh
python -m moe_routecheck.routing --backend ascend replay runs/repro.json
```

To try the reducer on CPU, generate and replay a deliberately injected duplicate route:

```sh
python -m moe_routecheck.routing demo
python -m moe_routecheck.routing --backend injected-bug replay runs/demo.json
```

The second command exits with status 1 because it reproduces the injected error.
