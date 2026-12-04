import pytest
from contextlib import nullcontext

import multiprocessing
import os
import subprocess
import sys
import traceback
import torch
from torch.torch_version import TorchVersion
import torch_memory_saver
from torch_memory_saver.testing_utils import get_device_module, is_mlu, is_musa, is_xpu
from torch_memory_saver.utils import change_env

from examples import (
    simple,
    cuda_graph,
    cuda_vmm_granularity,
    rocm_vmm_adjacent_host_register,
    cpu_backup,
    disk_backup,
    expandable_segments,
    rl_example,
    multi_device,
    multi_device_torch_mode,
    training_engine,
    musa_scenarios,
    nested_region,
    pause_inflight,
    xpu_scenarios,
)

# XPU only supports hook_mode='torch'; MUSA supports both hook modes.
_IS_XPU = is_xpu()
_IS_MUSA = is_musa()
_IS_LUPINE = os.environ.get("TMS_TEST_LUPINE") == "1"
_HOOK_MODES = ["torch"] if _IS_XPU else ["preload", "torch"]

# Skip reason for tests that exercise CUDA/HIP-only paths on XPU or MUSA.
_skip_on_xpu = pytest.mark.skipif(_IS_XPU, reason="CUDA/HIP-only path, not supported on XPU")
_skip_on_musa = pytest.mark.skipif(_IS_MUSA, reason="CUDA/HIP-only path, not supported on MUSA")
_skip_on_lupine = pytest.mark.skipif(
    _IS_LUPINE,
    reason="Lupine GPU-over-IP does not preserve native pinned-host or process RSS semantics",
)
_xpu_only = pytest.mark.skipif(not _IS_XPU, reason="XPU-specific path")
_rocm_only = pytest.mark.skipif(torch.version.hip is None, reason="ROCm-specific path")
_linux_cuda_only = pytest.mark.skipif(
    sys.platform != "linux" or torch.version.hip is not None or _IS_XPU or _IS_MUSA or is_mlu(),
    reason="Linux CUDA-only path",
)
_device_module = get_device_module()
_multi_device_only = pytest.mark.skipif(
    _device_module.device_count() < 2,
    reason="Multi-device test requires at least two devices",
)


@pytest.mark.parametrize("hook_mode", _HOOK_MODES)
def test_simple(hook_mode):
    _test_core(simple.run, hook_mode=hook_mode)


@_skip_on_xpu
@pytest.mark.parametrize("hook_mode", _HOOK_MODES)
def test_cuda_graph(hook_mode):
    _test_core(cuda_graph.run, hook_mode=hook_mode)


@pytest.mark.parametrize("hook_mode", _HOOK_MODES)
def test_cpu_backup(hook_mode):
    _test_core(cpu_backup.run, hook_mode=hook_mode)


@_skip_on_xpu
@_multi_device_only
@pytest.mark.skipif(torch.version.hip is not None, reason="mmap CPU backup is not supported on ROCm")
@pytest.mark.parametrize("hook_mode", _HOOK_MODES)
def test_cpu_backup_multi_device_mmap_restore(hook_mode):
    """Restore mmap backups on each allocation's device."""
    _test_core(cpu_backup.run_multi_device_mmap_restore, hook_mode=hook_mode)


@_skip_on_xpu
@pytest.mark.skipif(
    not _device_module.is_available()
    or torch.version.hip is not None
    or sys.platform != "linux",
    reason="mmap RSS reclaim needs Linux /proc and a non-ROCm GPU",
)
def test_cpu_backup_rss():
    _test_core(cpu_backup.run_rss, hook_mode="torch")


@_skip_on_xpu
@pytest.mark.skipif(
    not _device_module.is_available() or torch.version.hip is not None,
    reason="TMS_INIT_CPU_BACKUP_BACKEND=mmap is not supported on ROCm",
)
@pytest.mark.parametrize("hook_mode", _HOOK_MODES)
def test_cpu_backup_backend_from_env(hook_mode):
    with change_env("TMS_INIT_CPU_BACKUP_BACKEND", "mmap"):
        _test_core(cpu_backup.run_backend_from_env, hook_mode=hook_mode)


@_skip_on_xpu
@_skip_on_lupine
@pytest.mark.skipif(
    not _device_module.is_available()
    or torch.version.hip is not None
    or sys.platform != "linux",
    reason="preload mmap env path needs Linux /proc and a non-ROCm GPU",
)
def test_cpu_backup_preload_backend_from_env():
    with (
        change_env("TMS_INIT_ENABLE", "1"),
        change_env("TMS_INIT_ENABLE_CPU_BACKUP", "1"),
        change_env("TMS_INIT_CPU_BACKUP_BACKEND", "mmap"),
    ):
        _test_core(cpu_backup.run_preload_backend_from_env, hook_mode="preload")


@_skip_on_xpu
@_skip_on_lupine
@pytest.mark.skipif(
    torch.version.hip is not None and int(torch.version.hip.split(".", 1)[0]) < 7,
    reason="Disk backup requires ROCm >= 7.0",
)
@pytest.mark.parametrize("hook_mode", _HOOK_MODES)
def test_disk_backup(hook_mode):
    _test_core(disk_backup.run, hook_mode=hook_mode)


@_linux_cuda_only
@_skip_on_lupine
@pytest.mark.parametrize("hook_mode", _HOOK_MODES)
def test_disk_backup_multi_instance_and_first_pause(hook_mode):
    _test_core(disk_backup.run_multi_instance_and_first_pause, hook_mode=hook_mode)


@_linux_cuda_only
@_skip_on_lupine
@pytest.mark.parametrize("hook_mode", _HOOK_MODES)
def test_disk_backup_env_and_set_dir_auto_configure(hook_mode):
    _test_core(disk_backup.run_env_and_set_dir_auto_configure, hook_mode=hook_mode)


@_skip_on_xpu
@_skip_on_musa
@pytest.mark.skipif(
    is_mlu() or (torch.version.hip is not None and int(torch.version.hip.split(".", 1)[0]) < 7),
    reason="backup_policy='first_pause' requires CUDA or ROCm >= 7.0",
)
@pytest.mark.parametrize("hook_mode", _HOOK_MODES)
def test_cpu_backup_first_pause(hook_mode):
    _test_core(cpu_backup.run_backup_policy_first_pause, hook_mode=hook_mode)


@_skip_on_xpu
@pytest.mark.parametrize("hook_mode", _HOOK_MODES)
def test_cpu_backup_retain_from_env(hook_mode):
    with change_env("TMS_RETAIN_CPU_BACKUP", "1"):
        _test_core(cpu_backup.run_retain_from_env, hook_mode=hook_mode)


@_skip_on_xpu
@_multi_device_only
@pytest.mark.parametrize("hook_mode", _HOOK_MODES)
def test_multi_device(hook_mode):
    _test_core(multi_device.run, hook_mode=hook_mode)


@_multi_device_only
def test_multi_device_torch_mode():
    _test_core(multi_device_torch_mode.run, hook_mode="torch")


@_xpu_only
def test_disable_unsupported_xpu():
    _test_core(xpu_scenarios.run_disable_unsupported, hook_mode="torch")


@_xpu_only
def test_resume_failure_injection_xpu():
    _test_core(xpu_scenarios.run_resume_failure, hook_mode="torch")


@_xpu_only
def test_cleanup_failure_injection_xpu():
    _test_core(xpu_scenarios.run_cleanup_failure, hook_mode="torch")


@_xpu_only
def test_free_failure_injection_xpu():
    _test_core(xpu_scenarios.run_free_failure, hook_mode="torch")


@_xpu_only
def test_multi_device_sync_xpu():
    _test_core(xpu_scenarios.run_multi_device_sync, hook_mode="torch")


@_xpu_only
def test_memory_margin_unsupported_xpu():
    _test_core(xpu_scenarios.run_memory_margin_unsupported, hook_mode="torch")


@_skip_on_xpu
@pytest.mark.parametrize("hook_mode", _HOOK_MODES)
def test_rl_example(hook_mode):
    _test_core(rl_example.run, hook_mode=hook_mode)


@_skip_on_xpu
def test_training_engine():
    with (
        change_env("TMS_INIT_ENABLE", "1"),
        change_env("TMS_INIT_ENABLE_CPU_BACKUP", "1")
    ):
        _test_core(training_engine.run, hook_mode="preload")


@pytest.mark.skipif(
    not _device_module.is_available(),
    reason="VMM free-while-paused / granularity test needs a GPU",
)
def test_cuda_vmm_granularity():
    with change_env("TMS_INIT_ENABLE", "1"):
        _test_core(cuda_vmm_granularity.run, hook_mode="preload")


@_rocm_only
def test_rocm_vmm_adjacent_host_register():
    with change_env("TMS_INIT_ENABLE", "1"):
        _test_core(rocm_vmm_adjacent_host_register.run, hook_mode="preload")


@pytest.mark.skipif(
    not _device_module.is_available(),
    reason="In-flight pause regression requires a GPU",
)
@pytest.mark.parametrize("hook_mode", _HOOK_MODES)
@pytest.mark.parametrize("backup", ["none", "cpu"])
def test_pause_inflight(hook_mode, backup):
    _test_pause_inflight(hook_mode, backup, device_count=1)


@_multi_device_only
@pytest.mark.skipif(
    not _device_module.is_available(),
    reason="In-flight pause regression requires a GPU",
)
@pytest.mark.parametrize("hook_mode", _HOOK_MODES)
def test_pause_inflight_multi_device(hook_mode):
    _test_pause_inflight(hook_mode, "none", device_count=2)


if _IS_MUSA:
    # Defined only on MUSA so other backends do not collect MUSA-only skips.

    @pytest.mark.parametrize("hook_mode", _HOOK_MODES)
    def test_musa_resume_zeroes_unbacked_region(hook_mode):
        _test_core(musa_scenarios.run_resume_zeroes_unbacked_region, hook_mode=hook_mode)

    @pytest.mark.parametrize("hook_mode", _HOOK_MODES)
    def test_musa_disable_releases_device_pool(hook_mode):
        with change_env("TMS_INIT_ENABLE", "1"):
            _test_core(musa_scenarios.run_disable_releases_device_pool, hook_mode=hook_mode)


def _test_pause_inflight(hook_mode, backup, device_count):
    ctx = torch_memory_saver.configure_subprocess() if hook_mode == "preload" else nullcontext()
    with ctx:
        # A device fault can terminate the child before the multiprocessing queue is written.
        subprocess.run(
            [sys.executable, pause_inflight.__file__, hook_mode, backup, str(device_count)],
            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
            check=True,
            timeout=120,
        )


@_skip_on_xpu
def test_nested_region():
    with (
        change_env("TMS_INIT_ENABLE", "1"),
        change_env("TMS_INIT_ENABLE_CPU_BACKUP", "1")
    ):
        _test_core(nested_region.run, hook_mode="preload")


_EXPANDABLE_ALLOC_CONF = "max_split_size_mb:64,garbage_collection_threshold:0.7,roundup_power2_divisions:[2:4,4:8],expandable_segments:True"


@_linux_cuda_only
@pytest.mark.parametrize("hook_mode", _HOOK_MODES)
def test_expandable_segments(hook_mode):
    with change_env("PYTORCH_CUDA_ALLOC_CONF", _EXPANDABLE_ALLOC_CONF):
        _test_core(expandable_segments.run, hook_mode=hook_mode)


@_linux_cuda_only
@pytest.mark.skipif(
    TorchVersion(str(torch.__version__)) < (2, 9, 0),
    reason="PYTORCH_ALLOC_CONF requires PyTorch >= 2.9",
)
def test_expandable_segments_pytorch_alloc_conf(monkeypatch):
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", _EXPANDABLE_ALLOC_CONF)
    _test_core(expandable_segments.run, hook_mode="torch")


@_linux_cuda_only
def test_expandable_segments_cuda_graph():
    with change_env("PYTORCH_CUDA_ALLOC_CONF", _EXPANDABLE_ALLOC_CONF):
        _test_core(expandable_segments.run_cuda_graph, hook_mode="preload")


def _test_core(fn, hook_mode):
    ctx = torch_memory_saver.configure_subprocess() if hook_mode == "preload" else nullcontext()
    with ctx:
        _run_in_subprocess(fn, fn_kwargs=dict(hook_mode=hook_mode))


def _run_in_subprocess(fn, fn_kwargs):
    ctx = multiprocessing.get_context('spawn')
    output_queue = ctx.Queue()
    proc = ctx.Process(target=_subprocess_fn_wrapper, args=(fn, fn_kwargs, output_queue))
    proc.start()
    proc.join()
    success = (
        (proc.exitcode == 0 and output_queue.get())
        if fn_kwargs.get("hook_mode", "torch") == "torch"
        else proc.exitcode == 0
    )
    assert success


def _subprocess_fn_wrapper(fn, fn_kwargs, output_queue):
    try:
        print(f"Subprocess execution start")
        fn(**fn_kwargs)
        print(f"Subprocess execution end (may see error messages when CUDA exit which is normal)", flush=True)
        output_queue.put(True)
    except Exception as e:
        print(f"Subprocess has error: {e}", flush=True)
        traceback.print_exc()
        output_queue.put(False)
        raise
