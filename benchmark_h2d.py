#!/usr/bin/env python3
"""Benchmark concurrent host-to-device bandwidth on one multi-NPU node."""

import argparse
import os
import time

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401


def parse_args():
    parser = argparse.ArgumentParser(description="8-NPU H2D bandwidth benchmark")
    parser.add_argument(
        "--size-mb",
        type=int,
        default=1024,
        help="Data copied to each NPU per iteration in MiB (default: 1024)",
    )
    parser.add_argument("--warmup", type=int, default=5, help="Warm-up iterations")
    parser.add_argument("--iters", type=int, default=20, help="Measured iterations")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.size_mb <= 0 or args.warmup < 0 or args.iters <= 0:
        raise ValueError("size-mb and iters must be positive; warmup cannot be negative")

    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    dist.init_process_group(backend="hccl")
    torch.npu.set_device(local_rank)
    device = torch.device(f"npu:{local_rank}")

    num_bytes = args.size_mb * 1024 * 1024
    host_tensor = torch.empty(
        num_bytes,
        dtype=torch.uint8,
        device="cpu",
        pin_memory=True,
    )
    host_tensor.random_(0, 256)
    device_tensor = torch.empty(num_bytes, dtype=torch.uint8, device=device)

    for _ in range(args.warmup):
        device_tensor.copy_(host_tensor, non_blocking=True)
    torch.npu.synchronize()

    dist.barrier()
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(args.iters):
        device_tensor.copy_(host_tensor, non_blocking=True)
    torch.npu.synchronize()
    elapsed = time.perf_counter() - start

    transferred_bytes = num_bytes * args.iters
    bandwidth_gbps = transferred_bytes / elapsed / 1e9
    bandwidth_gibps = transferred_bytes / elapsed / (1024**3)
    result = torch.tensor(
        [elapsed, bandwidth_gbps, bandwidth_gibps],
        dtype=torch.float64,
        device=device,
    )
    gathered = (
        [torch.zeros_like(result) for _ in range(world_size)]
        if local_rank == 0
        else None
    )
    dist.gather(result, gather_list=gathered, dst=0)

    if local_rank == 0:
        print(
            f"\nH2D benchmark: {world_size} NPUs, "
            f"{args.size_mb} MiB/copy, {args.iters} iterations"
        )
        print("-" * 68)
        bandwidths = []
        elapsed_times = []
        for rank, item in enumerate(gathered):
            rank_elapsed, gbps, gibps = item.cpu().tolist()
            elapsed_times.append(rank_elapsed)
            bandwidths.append(gbps)
            print(
                f"NPU {rank}: {gbps:8.2f} GB/s "
                f"({gibps:8.2f} GiB/s), elapsed {rank_elapsed:.4f} s"
            )

        aggregate_gbps = (
            transferred_bytes * world_size / max(elapsed_times) / 1e9
        )
        print("-" * 68)
        print(f"Per-NPU average: {sum(bandwidths) / world_size:.2f} GB/s")
        print(f"Aggregate H2D:   {aggregate_gbps:.2f} GB/s")

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
