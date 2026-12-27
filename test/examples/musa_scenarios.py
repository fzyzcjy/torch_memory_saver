"""MUSA-only lifecycle checks that CUDA/ROCm/XPU do not share.

1. resume() zeroes the remapped region.
2. disable() releases its MemPool and keeps empty_cache() safe (shimming it on
   torch_musa < 2.9.1 and using a plain MemPool on 2.9.1+).
"""

import torch

from torch_memory_saver import torch_memory_saver
from torch_memory_saver.testing_utils import get_device, get_device_module
from torch_memory_saver.musa_pool import musa_requires_mempool_workaround


def run_resume_zeroes_unbacked_region(hook_mode: str):
    torch_memory_saver.hook_mode = hook_mode
    device_module = get_device_module()
    device_module.set_device(0)
    device = get_device()

    with torch_memory_saver.region(tag="scratch", enable_cpu_backup=False):
        tensor = torch.full((1024 * 1024,), 7.0, dtype=torch.float32, device=device)
    device_module.synchronize()
    assert tensor.cpu().numpy().any(), "fresh region should keep the written pattern"

    torch_memory_saver.pause("scratch")
    device_module.synchronize()
    torch_memory_saver.resume("scratch")
    device_module.synchronize()

    assert not tensor.cpu().numpy().any(), "MUSA resume must zero a region without CPU backup"
    print("resume zeroed the unbacked region")


def run_disable_releases_device_pool(hook_mode: str):
    torch_memory_saver.hook_mode = hook_mode
    device_module = get_device_module()
    device_module.set_device(0)
    device = get_device()

    with torch_memory_saver.region(tag="kv_cache", enable_cpu_backup=True):
        resident = torch.full((1024 * 1024,), 3.0, dtype=torch.float32, device=device)
    device_module.synchronize()
    torch_memory_saver.pause("kv_cache")

    empty_cache = device_module.empty_cache
    legacy_mempool = musa_requires_mempool_workaround()
    free_before = device_module.mem_get_info()[0]
    for _ in range(2):
        with torch_memory_saver.disable():
            if legacy_mempool:
                assert device_module.empty_cache is not empty_cache, (
                    "disable() must neutralize empty_cache while the pool is active"
                )
            else:
                assert device_module.empty_cache is empty_cache, (
                    "disable() must not shim empty_cache on torch_musa 2.9.1+"
                )
            device_module.empty_cache()
            scratch = torch.full((64 * 1024 * 1024,), 1.0, dtype=torch.float32, device=device)
            del scratch
        assert device_module.empty_cache is empty_cache, "disable() must leave empty_cache restored"
        device_module.synchronize()
        free_after = device_module.mem_get_info()[0]
        assert free_after >= free_before - 8 * 1024 ** 2, (
            "disable() must release its MemPool", free_before, free_after
        )

    torch_memory_saver.resume("kv_cache")
    device_module.synchronize()

    assert resident.cpu().tolist() == [3.0] * 1024 * 1024
    print("disable() released its pool and kept the resident region intact")


if __name__ == "__main__":
    import sys

    globals()[sys.argv[1]](sys.argv[2])
