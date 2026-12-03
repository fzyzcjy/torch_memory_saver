import atexit
import ctypes

import numpy as np
import logging
import os
import re
import sys
import threading
from collections import defaultdict
from contextlib import contextmanager
from typing import Literal, Optional
import torch
from torch.torch_version import TorchVersion

from .binary_wrapper import BinaryWrapper
from .hooks.base import HookUtilBase, HookMode
from .utils import is_mlu, is_musa, is_xpu

logger = logging.getLogger(__name__)

_TAG_DEFAULT = "default"
CpuBackupBackend = Literal["mmap", "pinned"]
BackupPolicy = Literal["every_pause", "first_pause"]
_EXPANDABLE_SEGMENTS_LOCK = threading.Lock()
_expandable_guard_depth = 0
_expandable_restore_conf: Optional[str] = None


def _torch_supports_detached_mempool_free() -> bool:
    # PyTorch < 2.8.0 final selects a MemPool block's deleter via active MemPoolContext,
    # so retiring the pool before tensor free dispatches plain cudaFree (pytorch/pytorch#146431).
    try:
        return bool(TorchVersion(str(getattr(torch, "__version__", ""))) >= (2, 8, 0))
    except TypeError:
        return False


def _validate_region_args(
    enable_cpu_backup: bool,
    enable_disk_backup: bool,
    backup_policy: BackupPolicy,
) -> None:
    for flag_name, flag_val in (
        ("enable_cpu_backup", enable_cpu_backup),
        ("enable_disk_backup", enable_disk_backup),
    ):
        if not isinstance(flag_val, bool):
            raise ValueError(f"{flag_name} must be a bool, got {flag_val!r}")
    if enable_cpu_backup and enable_disk_backup:
        raise ValueError("enable_cpu_backup and enable_disk_backup are mutually exclusive")
    if backup_policy not in ("every_pause", "first_pause"):
        raise ValueError(
            f"backup_policy must be 'every_pause' or 'first_pause', got {backup_policy!r}"
        )
    if backup_policy == "first_pause" and not (enable_cpu_backup or enable_disk_backup):
        raise ValueError(
            "backup_policy='first_pause' requires enable_cpu_backup=True or enable_disk_backup=True"
        )


class TorchMemorySaver:
    def __init__(self):
        self._impl_ctor_kwargs = {}
        self._impl: Optional[_TorchMemorySaverImpl] = None

    @contextmanager
    def region(
        self,
        tag: str = _TAG_DEFAULT,
        enable_cpu_backup: bool = False,
        enable_disk_backup: bool = False,
        cpu_backup_backend: Optional[CpuBackupBackend] = None,
        backup_policy: BackupPolicy = "every_pause",
    ):
        """Context manager for memory saving with optional tag and backup policy.

        enable_disk_backup spills paused memory to files instead of a CPU
        buffer; mutually exclusive with enable_cpu_backup. On Linux CUDA this
        routes through O_DIRECT disk offload (configure a directory first via
        `set_disk_backup_dir()` or `TMS_DISK_BACKUP_DIR`; placement is
        process-global and must be a real disk mount). On ROCm 7.0+, MUSA, and
        MLU it uses buffered pread/pwrite with a pinned staging buffer and
        defaults to `/tmp`. Unsupported on XPU and legacy ROCm < 7.0.

        cpu_backup_backend selects the host shadow when enable_cpu_backup is True:
        "pinned" (default; cudaMallocHost/hipHostMalloc/musaMallocHost) or "mmap"
        (reclaimable RSS on CUDA/MUSA/MLU). ROCm is pinned-only. XPU uses pageable
        malloc and does not take cpu_backup_backend.

        backup_policy controls when backups are written: "every_pause" (default)
        writes on each pause, while "first_pause" keeps the first pause's CPU or
        disk backup across resumes and skips D2H/disk writes on later pauses
        (intended for frozen weights; with `hook_mode="torch"` this requires
        PyTorch >= 2.8.0 final, and is unsupported on XPU, MUSA, MLU, and legacy
        chunked ROCm < 7.0).
        """
        _validate_region_args(
            enable_cpu_backup=enable_cpu_backup,
            enable_disk_backup=enable_disk_backup,
            backup_policy=backup_policy,
        )
        first_pause_only = backup_policy == "first_pause"
        self._validate_cpu_backup_backend(enable_cpu_backup, cpu_backup_backend)
        self._ensure_initialized()
        with self._impl.region(
            tag=tag,
            enable_cpu_backup=enable_cpu_backup,
            enable_disk_backup=enable_disk_backup,
            cpu_backup_backend=cpu_backup_backend,
            first_pause_only=first_pause_only,
        ):
            yield

    @contextmanager
    def cuda_graph(
            self,
            cuda_graph, pool=None, stream=None, capture_error_mode='global',
            tag: str = _TAG_DEFAULT, enable_cpu_backup: bool = False,
            cpu_backup_backend: Optional[CpuBackupBackend] = None,
    ):
        """Similar to `torch.cuda.graph`, but ensures memory in it to be pauseable."""
        self._validate_cpu_backup_backend(enable_cpu_backup, cpu_backup_backend)
        self._ensure_initialized()
        with self._impl.cuda_graph(
                cuda_graph=cuda_graph,
                pool=pool, stream=stream, capture_error_mode=capture_error_mode,
                tag=tag, enable_cpu_backup=enable_cpu_backup,
                cpu_backup_backend=cpu_backup_backend,
        ):
            yield

    @contextmanager
    def disable(self):
        self._ensure_initialized()
        with self._impl.disable():
            yield

    def pause(self, tag: Optional[str] = None):
        """Pause memory for specific tag or all memory if tag is None"""
        self._ensure_initialized()
        self._impl.pause(tag=tag)

    def resume(self, tag: Optional[str] = None):
        """Resume memory for specific tag or all memory if tag is None"""
        self._ensure_initialized()
        self._impl.resume(tag=tag)

    # for compatibility
    @property
    def enabled(self):
        return True

    @property
    def hook_mode(self):
        raise AttributeError

    @hook_mode.setter
    def hook_mode(self, hook_mode: HookMode):
        if self._impl is not None:
            raise RuntimeError("Cannot change hook_mode after initialization")
        if hook_mode not in ("preload", "torch"):
            raise ValueError(f"hook_mode must be 'preload' or 'torch', got {hook_mode!r}")
        if is_xpu() and hook_mode != "torch":
            raise NotImplementedError(
                "XPU only supports hook_mode='torch' (in-process pluggable "
                "allocator); preload/LD_PRELOAD is CUDA-only."
            )
        prev = self._impl_ctor_kwargs.get("hook_mode")
        if prev is not None and prev != hook_mode:
            raise RuntimeError(
                f"hook_mode already set to {prev!r}; cannot change to {hook_mode!r}"
            )
        self._impl_ctor_kwargs["hook_mode"] = hook_mode

    @property
    def memory_margin_bytes(self):
        raise NotImplementedError("Only setter is supported")

    @memory_margin_bytes.setter
    def memory_margin_bytes(self, value: int):
        self._ensure_initialized()
        if self._impl._is_xpu:
            raise NotImplementedError(
                "TorchMemorySaver.memory_margin_bytes is not supported on Intel "
                "XPU: the OOM-margin guard needs a device-wide free-bytes "
                "reading, which the Intel GPU driver does not provide reliably "
                "(free-bytes telemetry is frozen). Manage device memory headroom "
                "outside torch_memory_saver instead."
            )
        self._impl._binary_wrapper.cdll.set_memory_margin_bytes(value)

    @property
    def retain_cpu_backup(self) -> bool:
        self._ensure_initialized()
        return self._impl._binary_wrapper.cdll.tms_get_retain_cpu_backup()

    @retain_cpu_backup.setter
    def retain_cpu_backup(self, value: bool):
        self._ensure_initialized()
        self._impl._binary_wrapper.cdll.tms_set_retain_cpu_backup(value)

    def get_cpu_backup(self, x: torch.Tensor, zero_copy: bool = False):
        self._ensure_initialized()
        return self._impl.get_cpu_backup(x, zero_copy=zero_copy)

    def set_disk_backup_dir(self, path: str) -> None:
        """Set the directory placement for disk backup."""
        if not isinstance(path, str) or not path or "\x00" in path:
            raise ValueError("path must be a nonempty string without NUL")
        probe = os.path.abspath(path)
        while not os.path.lexists(probe):
            parent = os.path.dirname(probe)
            if parent == probe:
                break
            probe = parent
        if not os.path.isdir(probe):
            raise RuntimeError("direct disk backup: disk backup directory must be a directory")
        self._ensure_initialized()
        error = self._impl._binary_wrapper.cdll.tms_set_disk_backup_dir_checked(
            path.encode("utf-8")
        )
        if error is not None:
            raise RuntimeError(error.decode("utf-8", errors="replace"))

    def _validate_cpu_backup_backend(
        self,
        enable_cpu_backup: bool,
        cpu_backup_backend: Optional[CpuBackupBackend],
    ) -> None:
        if cpu_backup_backend is None:
            return
        if not isinstance(cpu_backup_backend, str) or cpu_backup_backend not in ("pinned", "mmap"):
            raise ValueError(
                f"cpu_backup_backend must be 'pinned', 'mmap', or None, got {cpu_backup_backend!r}"
            )
        if not enable_cpu_backup:
            raise ValueError("cpu_backup_backend requires enable_cpu_backup=True")
        if is_xpu():
            raise ValueError(
                "cpu_backup_backend is not supported on XPU; host shadows use malloc"
            )
        if cpu_backup_backend == "mmap" and torch.version.hip:
            raise ValueError("cpu_backup_backend='mmap' is not supported on ROCm")

    def _ensure_initialized(self):
        if self._impl is not None:
            return
        self._impl = _TorchMemorySaverImpl(**self._impl_ctor_kwargs)
        del self._impl_ctor_kwargs


_THREAD_STATE = threading.local()


class _TorchMemorySaverImpl:
    def __init__(self, hook_mode: HookMode = "preload"):
        self._is_xpu = is_xpu()
        self._is_musa = is_musa()
        if self._is_xpu:
            assert hook_mode == "torch", (
                "XPU only supports hook_mode='torch' (in-process pluggable "
                "allocator); preload/LD_PRELOAD is CUDA-only."
            )
        self._hook_mode = hook_mode
        self._hook_util = HookUtilBase.create(hook_mode=hook_mode)
        self._binary_wrapper = BinaryWrapper(path_binary=self._hook_util.get_path_binary())

        self._device_module = torch.get_device_module()

        if self._is_xpu:
            # Prewarm per-device SYCL contexts before registering the allocator.
            if hasattr(self._binary_wrapper.cdll, "tms_xpu_prewarm_devices"):
                self._binary_wrapper.cdll.tms_xpu_prewarm_devices(
                    self._device_module.device_count()
                )

        self._mem_pools = defaultdict(
            lambda: self._device_module.MemPool(allocator=self._hook_util.get_allocator())
        )
        if self._is_musa:
            # MusaMemPool.use() temporarily replaces the process-global
            # empty_cache, so overlapping disable() scopes are unsupported.
            self._musa_disable_lock = threading.Lock()

        _sanity_checks()
        if torch.version.hip or self._is_xpu:
            # HIP/SYCL runtime static dtors may run before MemPool's at exit
            # (destruction-order fiasco); free pools via atexit while runtime alive.
            atexit.register(self._mem_pools.clear)

    def _check_disk_capabilities(self) -> None:
        if self._is_xpu:
            raise NotImplementedError("TorchMemorySaver disk backup is not supported on Intel XPU.")
        if torch.version.hip and TorchVersion(str(torch.version.hip)) < (7, 0):
            raise NotImplementedError("TorchMemorySaver disk backup is not supported on ROCm < 7.0.")

    def _check_first_pause_capabilities(self) -> None:
        if not self._binary_wrapper.cdll.tms_supports_first_pause_only():
            raise NotImplementedError(
                "TorchMemorySaver backup_policy='first_pause' is not supported on this backend."
            )
        if self._hook_mode == "torch" and not _torch_supports_detached_mempool_free():
            raise NotImplementedError(
                "TorchMemorySaver backup_policy='first_pause' with hook_mode='torch' requires "
                "PyTorch >= 2.8.0 final (excluding 2.8.0 prereleases)."
            )

    def _check_region_capabilities(self, enable_disk_backup: bool, first_pause_only: bool) -> None:
        if enable_disk_backup:
            self._check_disk_capabilities()
        if first_pause_only:
            self._check_first_pause_capabilities()

    @contextmanager
    def region(
        self,
        tag: str,
        enable_cpu_backup: bool,
        enable_disk_backup: bool,
        cpu_backup_backend: Optional[CpuBackupBackend],
        first_pause_only: bool = False,
    ):
        if is_mlu():
            _sanity_checks()
        self._check_region_capabilities(enable_disk_backup, first_pause_only)
        cdll = self._binary_wrapper.cdll
        if enable_disk_backup and not cdll.tms_is_disk_backup_configured():
            raise RuntimeError(
                "configure disk backup first: call set_disk_backup_dir(path) "
                "or set TMS_DISK_BACKUP_DIR"
            )

        # See https://github.com/fzyzcjy/torch_memory_saver/pull/20#issuecomment-3047099047
        # Key by device too: a MemPool is bound to its creation device, so a
        # multi-device process must not reuse one device's pool on another.
        device = self._current_device()
        resolved_cpu_backup_backend = ""
        if enable_cpu_backup:
            resolved_cpu_backup_backend = (
                cpu_backup_backend or cdll.tms_get_cpu_backup_backend().decode("utf-8")
            )
        key = (
            tag,
            enable_cpu_backup,
            enable_disk_backup,
            resolved_cpu_backup_backend,
            device,
        )
        with _suspend_cuda_expandable_segments():
            with self._use_thread_mem_pool(
                device,
                self._device_module.MemPool(allocator=self._hook_util.get_allocator())
                if first_pause_only
                else self._mem_pools[key],
            ):
                with self._with_region_config(
                    tag=tag,
                    enable_cpu_backup=enable_cpu_backup,
                    enable_disk_backup=enable_disk_backup,
                    cpu_backup_backend=cpu_backup_backend,
                    first_pause_only=first_pause_only,
                ):
                    yield

    @contextmanager
    def _use_thread_mem_pool(self, device: int, pool):
        # PyTorch routes allocations to the first matching captures_underway_ entry on the thread,
        # so suspend any outer TMS scope on this (thread, device) while keeping its MemPool alive.
        def _enter(p):
            dev_ctx = getattr(self._device_module, "device", None)
            if callable(dev_ctx) and self._current_device() != device:
                with dev_ctx(device):
                    ctx = self._device_module.use_mem_pool(p)
                    ctx.__enter__()
                    return ctx
            ctx = self._device_module.use_mem_pool(p)
            ctx.__enter__()
            return ctx

        stacks = _THREAD_STATE.__dict__.setdefault("active_pool_stacks", {})
        stack = stacks.setdefault(device, [])
        outer = stack[-1] if stack else None
        if outer is not None:
            outer[1].__exit__(None, None, None)
            outer[1] = None
        try:
            # Drop local refs before the outer finally re-enters `outer`: PyTorch's
            # MemPool::~MemPool() asserts captures_underway.empty().
            entry = [pool, _enter(pool), _enter]
            pool = None
            stack.append(entry)
            try:
                yield
            finally:
                popped = stack.pop()
                try:
                    popped[1].__exit__(*sys.exc_info())
                finally:
                    popped.clear()
        finally:
            if outer is not None:
                outer[1] = outer[2](outer[0])
            elif not stack:
                stacks.pop(device, None)

    def _current_device(self) -> int:
        return self._device_module.current_device()

    @contextmanager
    def cuda_graph(
        self,
        cuda_graph,
        pool,
        stream,
        capture_error_mode,
        tag: str,
        enable_cpu_backup: bool,
        cpu_backup_backend: Optional[CpuBackupBackend],
    ):
        assert self._hook_mode == "preload", "Only hook_mode=preload supports pauseable CUDA Graph currently"
        if is_mlu():
            _sanity_checks()
        self._current_device()
        with _suspend_cuda_expandable_segments():
            with self._device_module.graph(
                cuda_graph, pool=pool, stream=stream, capture_error_mode=capture_error_mode
            ):
                with self._with_region_config(
                    tag=tag,
                    enable_cpu_backup=enable_cpu_backup,
                    cpu_backup_backend=cpu_backup_backend,
                ):
                    yield

    @contextmanager
    def _with_region_config(
        self,
        tag: str,
        enable_cpu_backup: bool,
        cpu_backup_backend: Optional[CpuBackupBackend],
        enable_disk_backup: bool = False,
        first_pause_only: bool = False,
    ):
        cdll = self._binary_wrapper.cdll
        orig_tag = cdll.tms_get_current_tag().decode("utf-8")
        orig_interesting_region = cdll.tms_get_interesting_region()
        orig_enable_cpu_backup = cdll.tms_get_enable_cpu_backup()
        orig_cpu_backup_backend = cdll.tms_get_cpu_backup_backend().decode("utf-8")
        orig_enable_disk_backup = cdll.tms_get_enable_disk_backup()
        orig_first_pause_only = cdll.tms_get_first_pause_only()
        expected_cpu_backup_backend = cpu_backup_backend or orig_cpu_backup_backend

        self._binary_wrapper.set_config(
            tag=tag,
            interesting_region=True,
            enable_cpu_backup=enable_cpu_backup,
            cpu_backup_backend=cpu_backup_backend,
            enable_disk_backup=enable_disk_backup,
            first_pause_only=first_pause_only,
        )

        prev_depth = getattr(_THREAD_STATE, "active_region_depth", 0)
        prev_fp_depth = getattr(_THREAD_STATE, "active_first_pause_depth", 0)
        _THREAD_STATE.active_region_depth = prev_depth + 1
        if first_pause_only:
            _THREAD_STATE.active_first_pause_depth = prev_fp_depth + 1
        try:
            yield
        finally:
            _THREAD_STATE.active_region_depth = prev_depth
            _THREAD_STATE.active_first_pause_depth = prev_fp_depth
            assert cdll.tms_get_interesting_region()
            assert cdll.tms_get_enable_cpu_backup() == enable_cpu_backup
            assert (
                cdll.tms_get_cpu_backup_backend().decode("utf-8")
                == expected_cpu_backup_backend
            )
            assert cdll.tms_get_enable_disk_backup() == enable_disk_backup
            assert cdll.tms_get_first_pause_only() == first_pause_only
            assert cdll.tms_get_current_tag().decode("utf-8") == tag
            self._binary_wrapper.set_config(
                tag=orig_tag,
                interesting_region=orig_interesting_region,
                enable_cpu_backup=orig_enable_cpu_backup,
                cpu_backup_backend=orig_cpu_backup_backend,
                enable_disk_backup=orig_enable_disk_backup,
                first_pause_only=orig_first_pause_only,
            )

    @contextmanager
    def disable(self, dispose_mem_pool_after_use: bool = True):
        if self._is_xpu:
            raise NotImplementedError(
                "TorchMemorySaver.disable() is not supported on Intel XPU. "
                "Allocate outside a region() instead of using disable()."
            )
        if self._is_musa:
            with self._musa_disable(dispose_mem_pool_after_use):
                yield
            return

        assert dispose_mem_pool_after_use, "Only dispose_mem_pool_after_use=true is supported now"
        assert self._binary_wrapper.cdll.tms_get_interesting_region(), "disable() should be called only when tms is active"

        self._binary_wrapper.cdll.tms_set_interesting_region(False)
        try:
            # We can either reuse the pool or delete it immediately, and we implement the latter currently since Slime uses it.
            # About why we need a pool: https://github.com/fzyzcjy/torch_memory_saver/pull/20#issuecomment-3047099047
            with self._use_thread_mem_pool(
                self._current_device(),
                self._device_module.MemPool(),
            ):
                yield
        finally:
            self._binary_wrapper.cdll.tms_set_interesting_region(True)

    @contextmanager
    def _musa_disable(self, dispose_mem_pool_after_use: bool = True):
        """disable() on MUSA, where the pool needs an explicit release and
        MusaMemPool.use() temporarily replaces the process-global empty_cache."""
        from .musa_pool import MusaMemPool

        if getattr(_THREAD_STATE, "active_region_depth", 0) > 0:
            raise RuntimeError(
                "TorchMemorySaver.disable() cannot be used inside a region() on MUSA: "
                "the two MemPool scopes cannot be nested"
            )
        # The empty_cache shim is process-global, so overlapping scopes would
        # restore it in the wrong order.
        if not self._musa_disable_lock.acquire(blocking=False):
            raise RuntimeError(
                "TorchMemorySaver.disable() cannot be nested or called concurrently on MUSA"
            )
        try:
            assert dispose_mem_pool_after_use, "Only dispose_mem_pool_after_use=true is supported now"
            assert self._binary_wrapper.cdll.tms_get_interesting_region(), "disable() should be called only when tms is active"

            self._binary_wrapper.cdll.tms_set_interesting_region(False)
            try:
                musa_pool = MusaMemPool()
                try:
                    with musa_pool.use():
                        yield
                finally:
                    musa_pool.release()
            finally:
                self._binary_wrapper.cdll.tms_set_interesting_region(True)
        finally:
            self._musa_disable_lock.release()

    def pause(self, tag: Optional[str]):
        if getattr(_THREAD_STATE, "active_first_pause_depth", 0) > 0:
            raise RuntimeError(
                "Cannot call pause() while inside an active backup_policy='first_pause' region; "
                "exit the first_pause region first."
            )
        self._sync_affected_devices(tag)
        tag_bytes = tag.encode("utf-8") if tag else None
        ret = self._binary_wrapper.cdll.tms_pause(tag_bytes)
        if self._is_xpu and ret != 0:
            raise RuntimeError(
                f"torch_memory_saver.pause(tag={tag!r}) partially failed "
                f"(code {ret}); some allocations could not be released and are "
                "retained. Retry after resolving the failure."
            )

    def resume(self, tag: Optional[str]):
        tag_bytes = tag.encode("utf-8") if tag else None
        ret = self._binary_wrapper.cdll.tms_resume(tag_bytes)
        if self._is_xpu:
            if ret != 0:
                raise RuntimeError(
                    f"torch_memory_saver.resume(tag={tag!r}) partially failed "
                    f"(code {ret}); some allocations remain paused. Retry after "
                    "resolving the failure (e.g. free device memory)."
                )
            self._sync_affected_devices(tag)

    def _sync_affected_devices(self, tag: Optional[str]):
        for device in self._affected_devices(tag):
            self._device_module.synchronize(device)

    def _affected_devices(self, tag: Optional[str]) -> list[int]:
        """Read tag-filtered device ids from the backend's locked allocation map."""
        device_ids = (ctypes.c_int * 64)()
        count = self._binary_wrapper.cdll.tms_affected_devices(
            tag.encode("utf-8") if tag else None,
            device_ids,
            len(device_ids),
        )
        assert count <= len(device_ids), "Too many affected devices"
        return device_ids[:count]

    def get_cpu_backup(self, x: torch.Tensor, zero_copy: bool = False):
        assert x.is_cuda or x.is_xpu or (self._is_musa and x.device.type == "musa") or (is_mlu() and x.device.type == "mlu"), f"{x.device=}"
        assert x.is_contiguous(), f"{x.shape=} {x.stride()=} {x.dtype=}"

        nbytes = x.nbytes
        gpu_ptr = ctypes.cast(x.data_ptr(), ctypes.POINTER(ctypes.c_uint8))
        cpu_ptr = self._binary_wrapper.cdll.tms_get_cpu_backup_pointer(gpu_ptr, nbytes)
        if not cpu_ptr:
            return None

        np_untyped = np.ctypeslib.as_array(cpu_ptr, shape=(nbytes,))
        assert np_untyped.dtype == np.uint8, f"{np_untyped.dtype=} {np_untyped.shape=}"

        ans_untyped = torch.from_numpy(np_untyped)
        ans = ans_untyped.view(x.dtype).view(x.shape)

        # For simplicity and safety
        if not zero_copy:
            ans = ans.clone()

        assert ans.device == torch.device("cpu"), f"{ans.device=}"
        assert ans.dtype == x.dtype, f"{ans.dtype=} {x.dtype=}"
        assert ans.shape == x.shape, f"{ans.shape=} {x.shape=}"
        assert ans.stride() == x.stride(), f"{ans.stride()=} {x.stride()=}"
        return ans

def _get_cuda_expandable_setter():
    if is_mlu() or is_musa() or is_xpu() or getattr(getattr(torch, "version", None), "hip", None):
        return None
    cuda_mem = getattr(getattr(torch, "cuda", None), "memory", None)
    if not callable(getattr(cuda_mem, "_snapshot", None)):
        return None
    setter = getattr(getattr(torch, "_C", None), "_accelerator_setAllocatorSettings", None)
    if callable(setter):
        return setter
    setter = getattr(cuda_mem, "_set_allocator_settings", None)
    return setter if callable(setter) else None


def _disable_expandable_in_conf(conf: str) -> str:
    updated, count = re.subn(
        r"(?<![A-Za-z0-9_])expandable_segments\s*:\s*[^,\]]+",
        "expandable_segments:False",
        conf,
        flags=re.IGNORECASE,
    )
    if count:
        return updated
    return f"{conf},expandable_segments:False" if conf else "expandable_segments:False"


@contextmanager
def _suspend_cuda_expandable_segments():
    global _expandable_guard_depth, _expandable_restore_conf

    setter = _get_cuda_expandable_setter()
    if setter is None:
        yield
        return

    with _EXPANDABLE_SEGMENTS_LOCK:
        if _expandable_guard_depth == 0:
            settings = torch.cuda.memory._snapshot().get("allocator_settings", {})
            val = settings.get("expandable_segments")
            enabled = bool(val) if isinstance(val, bool) else None
            if enabled is None and any(
                "expandable_segments:True" in os.environ.get(k, "")
                for k in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
            ):
                raise RuntimeError(
                    "TorchMemorySaver is disabled for the current process because expandable_segments is not supported yet."
                )
            if enabled:
                raw_conf = settings.get("PYTORCH_CUDA_ALLOC_CONF")
                orig_conf = raw_conf.strip() if isinstance(raw_conf, str) else ""
                setter(_disable_expandable_in_conf(orig_conf))
                _expandable_restore_conf = orig_conf or "expandable_segments:True"
            else:
                _expandable_restore_conf = None
        _expandable_guard_depth += 1

    try:
        yield
    finally:
        with _EXPANDABLE_SEGMENTS_LOCK:
            _expandable_guard_depth -= 1
            if _expandable_guard_depth == 0 and _expandable_restore_conf is not None:
                restore_conf = _expandable_restore_conf
                _expandable_restore_conf = None
                setter(restore_conf)


def _sanity_checks():
    if is_mlu():
        expandable_segments = torch.mlu.memory._snapshot()["allocator_settings"]["expandable_segments"]
    elif _get_cuda_expandable_setter() is not None:
        return
    else:
        alloc_confs = ["PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"]
        if is_musa():
            alloc_confs.append("PYTORCH_MUSA_ALLOC_CONF")
        expandable_segments = any(
            "expandable_segments:True" in os.environ.get(name, "") for name in alloc_confs
        )
    if expandable_segments:
        raise RuntimeError(
            "TorchMemorySaver is disabled for the current process because expandable_segments is not supported yet."
        )
