import os

import torch
from torch_memory_saver import torch_memory_saver
from torch_memory_saver.testing_utils import empty_cache


def _segment_for(tensor: torch.Tensor) -> dict:
    ptr = tensor.data_ptr()
    for seg in torch.cuda.memory._snapshot().get("segments", []):
        addr = seg["address"]
        if addr <= ptr < addr + seg["total_size"]:
            return seg
    raise AssertionError(f"No allocator segment found for ptr {hex(ptr)}")


def _assert_allocator_settings(*, expandable: bool):
    settings = torch.cuda.memory._snapshot()["allocator_settings"]
    assert bool(settings["expandable_segments"]) is expandable, settings
    assert settings["max_split_size"] == 64 * 1024 * 1024, settings
    assert settings["garbage_collection_threshold"] == 0.7, settings
    assert settings["roundup_power2_divisions"]["2"] == 4, settings
    assert settings["roundup_power2_divisions"]["4"] == 8, settings


def run(hook_mode: str):
    assert "expandable_segments:True" in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    _assert_allocator_settings(expandable=True)

    torch_memory_saver.hook_mode = hook_mode

    ext_before = torch.full((16 * 1024 * 1024,), 11.0, dtype=torch.float32, device="cuda")
    assert _segment_for(ext_before).get("is_expandable") is True

    with torch_memory_saver.region(tag="outer", enable_cpu_backup=True):
        _assert_allocator_settings(expandable=False)
        t_outer = torch.full((64 * 1024 * 1024,), 42.0, dtype=torch.float32, device="cuda")
        with torch_memory_saver.region(tag="inner", enable_cpu_backup=True):
            _assert_allocator_settings(expandable=False)
            t_inner = torch.full((16 * 1024 * 1024,), 7.0, dtype=torch.float32, device="cuda")
        _assert_allocator_settings(expandable=False)
    _assert_allocator_settings(expandable=True)

    ext_after = torch.full((32 * 1024 * 1024,), 99.0, dtype=torch.float32, device="cuda")
    assert _segment_for(ext_after).get("is_expandable") is True

    outer_ptr = t_outer.data_ptr()
    inner_ptr = t_inner.data_ptr()

    torch.cuda.synchronize()
    free_before = torch.cuda.mem_get_info()[0]
    torch_memory_saver.pause("outer")
    torch.cuda.synchronize()
    freed = torch.cuda.mem_get_info()[0] - free_before
    assert freed >= 0.9 * (256 * 1024 * 1024), f"expected >=230MiB freed, got {freed}"

    scratch = torch.full((32 * 1024 * 1024,), 5.0, dtype=torch.float32, device="cuda")
    assert _segment_for(scratch).get("is_expandable") is True
    del scratch
    empty_cache()

    torch_memory_saver.resume("outer")
    torch.cuda.synchronize()
    assert t_outer.data_ptr() == outer_ptr
    assert torch.all(t_outer == 42.0).item()
    assert torch.all(ext_before == 11.0).item()
    assert torch.all(ext_after == 99.0).item()

    torch_memory_saver.pause("inner")
    torch_memory_saver.resume("inner")
    assert t_inner.data_ptr() == inner_ptr
    assert torch.all(t_inner == 7.0).item()

    try:
        with torch_memory_saver.region(tag="err"):
            _assert_allocator_settings(expandable=False)
            raise RuntimeError("expected test error")
    except RuntimeError:
        pass
    _assert_allocator_settings(expandable=True)


def run_cuda_graph(hook_mode: str):
    assert hook_mode == "preload"
    assert "expandable_segments:True" in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    _assert_allocator_settings(expandable=True)

    torch_memory_saver.hook_mode = hook_mode

    static_x = torch.full((32 * 1024 * 1024,), 1.0, dtype=torch.float32, device="cuda")
    static_out = torch.empty((32 * 1024 * 1024,), dtype=torch.float32, device="cuda")

    def fn():
        buf = torch.ones_like(static_x)
        static_out.copy_(static_x * 2.0 + buf)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    del s
    empty_cache()

    g = torch.cuda.CUDAGraph()
    with torch_memory_saver.cuda_graph(g, tag="cg", enable_cpu_backup=True):
        _assert_allocator_settings(expandable=False)
        fn()
    _assert_allocator_settings(expandable=True)

    torch.cuda.synchronize()
    free_before = torch.cuda.mem_get_info()[0]
    torch_memory_saver.pause("cg")
    torch.cuda.synchronize()
    freed = torch.cuda.mem_get_info()[0] - free_before
    assert freed >= 100 * 1024 * 1024, f"expected >=100MiB freed, got {freed}"

    torch_memory_saver.resume("cg")
    torch.cuda.synchronize()
    static_x.fill_(5.0)
    g.replay()
    torch.cuda.synchronize()
    assert torch.all(static_out == 11.0).item()
    _assert_allocator_settings(expandable=True)
