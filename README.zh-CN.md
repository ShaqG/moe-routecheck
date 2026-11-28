# MoE RouteCheck

[English](README.md) · 简体中文

MoE 路由算子校验工具。用合成输入检查 token 重排、专家归属、跨卡往返和加权回收，所有结果都与独立的 CPU 参考实现对比。两 rank 检查把 token 行通过真实的集合通信发出，经过一个按专家区分的变换后收回，并逐条验证每个原始 token 的输出。所有检查都能作为命令行任务运行，不需要模型权重。

## 从克隆运行

单卡参考检查和单元测试只需要 Python 3.10+。

```sh
git clone https://github.com/ShaqG/moe-routecheck.git
cd moe-routecheck
python -m moe_routecheck.routing probe
python -m moe_routecheck.roundtrip
python -m unittest discover -s tests -v
```

第一条命令校验 45 个生成的分发用例。第二条把全部可被 FP16 精确表示的算术对照 CPU 参考实现检查一遍，并打印一份 JSON 汇总；要保存就用 `--json runs/roundtrip.json`。可选执行 `python -m pip install -e .`，会安装 `moe-routecheck` 和 `moe-roundtrip` 两个命令。

## 单卡 NPU 检查

使用 PyTorch、torch_npu 和 CANN 版本匹配的 Linux 环境。先加载 CANN 环境变量，再选中分配给你的设备。

```sh
python -m moe_routecheck.routing --backend ascend --device npu:0 probe
python -m moe_routecheck.roundtrip --backend ascend --device npu:0
```

校验器检查 `npu_moe_init_routing_v2` 和 `npu_moe_finalize_routing`，不带量化，也不丢 token。专家内部的行序允许任意排列。按专家区分的偏移量能暴露行交换和权重错误，同时让这些测试输入的输出值可以精确表示。[Dispatch 算子](https://www.hiascend.com/document/detail/en/Pytorch/2610/apiref/customapi/docs/en/custom_APIs/torch_npu/torch_npu-npu_moe_init_routing_v2.md) · [Combine 算子](https://www.hiascend.com/document/detail/en/Pytorch/2610/apiref/customapi/docs/en/custom_APIs/torch_npu/torch_npu-npu_moe_finalize_routing.md)

## 两 rank 专家并行检查

在一台 Linux 主机上运行；走 HCCL 需要两块可见的昇腾设备，也可以用 PyTorch 的 Gloo 后端在 CPU 上运行。每个 rank 拥有四个专家，并按目的地打包本 rank 的 token 路由。第一个 all-to-all 发出打包好的 token 行和专家 ID；第二个把变换后的行按源顺序送回。加权合并按反向行映射恢复每个 token，并与参考实现对比。

```sh
torchrun --nnodes=1 --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29557 \
  --module moe_routecheck.ep --backend gloo
torchrun --nnodes=1 --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29557 \
  --module moe_routecheck.ep --backend hccl --json runs/ep-hccl.json
```

每次运行覆盖三种场景：流量均衡、流量不均，以及一个分不到任何专家负载的 rank。逻辑上大小为零的对端分段，在链路上仍占一个占位行；接收端在专家计算之前把它去掉，回程沿用同样的规则。Rank 0 输出每个 rank 的逻辑发送与接收计数、归属检查和最大绝对误差。任一检查失败都以非零状态退出。[PyTorch 集合通信 API](https://docs.pytorch.org/docs/stable/distributed.html#torch.distributed.all_to_all_single)

三种场景都已在 CPU Gloo 和双设备昇腾 A5（HCCL）上通过；每种场景下两个 rank 都与 CPU 参考实现完全一致。

## 复现失败用例

分发类失败会保存成独立的 JSON 文件。缩减器会在保持隐藏宽度、top-k、专家数和失败类型不变的前提下去掉 token 组。用同一个后端回放保存下来的输入：

```sh
python -m moe_routecheck.routing --backend ascend replay runs/repro.json
```

想在 CPU 上试试缩减器，可以先生成再回放一个故意注入的重复路由：

```sh
python -m moe_routecheck.routing demo
python -m moe_routecheck.routing --backend injected-bug replay runs/demo.json
```

第二条命令会以状态码 1 退出，因为它复现了注入的错误。
