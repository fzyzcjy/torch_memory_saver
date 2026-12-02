import ctypes
import gc
import logging
import os
import sys
from ctypes.util import find_library

import torch

from torch_memory_saver import torch_memory_saver
from torch_memory_saver.entrypoint import _torch_supports_detached_mempool_free
from torch_memory_saver.testing_utils import empty_cache, get_device, get_device_module, is_mlu


def run(hook_mode: str):
    torch_memory_saver.hook_mode = hook_mode
    logging.basicConfig(level=logging.DEBUG, stream=sys.stdout)
    assert torch_memory_saver.retain_cpu_backup is False
    device = get_device()
    mod = get_device_module()

    # Pause/resume keeps backup contents; without backup, contents are lost.
    # mmap is unavailable on ROCm; XPU does not take a backend.
    if device in ("cuda", "musa", "mlu") and not torch.version.hip:
        backends = ["mmap", "pinned"]
    else:
        backends = [None]
    for backend in backends:
        print(f"Allocate tensor_with_backup backend={backend or 'default'}")
        region_kwargs = dict(enable_cpu_backup=True)
        if backend is not None:
            region_kwargs["cpu_backup_backend"] = backend
        with torch_memory_saver.region(**region_kwargs):
            tensor_with_backup = torch.full((20_000_000,), 10, dtype=torch.uint8, device=device)
            typed_tensor_with_backup = torch.randn((10, 20, 30), dtype=torch.float32, device=device)
            typed_tensor_with_backup_cpu_expected = typed_tensor_with_backup.cpu()

        print("Allocate tensor_without_backup")
        with torch_memory_saver.region(enable_cpu_backup=False):
            tensor_without_backup = torch.full((20_000_000,), 20, dtype=torch.uint8, device=device)

        assert tensor_with_backup[:3].tolist() == [10, 10, 10]
        assert tensor_without_backup[:3].tolist() == [20, 20, 20]

        torch_memory_saver.pause()
        typed_actual = torch_memory_saver.get_cpu_backup(typed_tensor_with_backup)
        assert typed_actual is not None
        assert torch.all(typed_tensor_with_backup_cpu_expected == typed_actual)

        # occupy some space
        tensor_unrelated = torch.full((20_000_000,), 30, dtype=torch.uint8, device=device)
        torch_memory_saver.resume()

        assert tensor_with_backup[:3].tolist() == [10, 10, 10]
        if is_mlu():
            # CNDriver may reuse the same physical pages. Unbacked contents
            # are unspecified; verify the restored allocation is writable.
            tensor_without_backup.fill_(37)
            assert torch.all(tensor_without_backup == 37).item()
        else:
            assert tensor_without_backup[:3].tolist() != [20, 20, 20]
        # ROCm retains host backup across resume; CUDA, MUSA, MLU and XPU release it.
        if not torch.version.hip:
            assert torch_memory_saver.get_cpu_backup(typed_tensor_with_backup) is None

        del tensor_with_backup, typed_tensor_with_backup, tensor_without_backup, tensor_unrelated
        empty_cache()

    if device in ("cuda", "musa", "mlu") and not torch.version.hip:
        # Pageable H2D must finish before resume returns (non-default stream).
        n = 64 * 1024 * 1024
        with torch_memory_saver.region(enable_cpu_backup=True, cpu_backup_backend="mmap"):
            restored = torch.full((n,), 7, dtype=torch.uint8, device=device)
        torch_memory_saver.pause()
        torch_memory_saver.resume()
        stream = mod.Stream()
        with mod.stream(stream):
            out = restored.clone()
        stream.synchronize()
        assert int(out[0].item()) == 7
        assert torch.all(out == 7)
        del restored, out
        empty_cache()

    # Retained host backups are CUDA/MUSA-only (TMS rejects them elsewhere).
    if device in ("cuda", "musa") and not torch.version.hip:
        # mmap + retain: same host pointer across resume; released after non-retain resume.
        expected = torch.arange(4096, dtype=torch.int64).remainder(251).to(torch.uint8)
        with torch_memory_saver.region(enable_cpu_backup=True, cpu_backup_backend="mmap"):
            retained = expected.to(device)
        torch_memory_saver.pause()
        first = torch_memory_saver.get_cpu_backup(retained, zero_copy=True)
        first_ptr = first.data_ptr()
        assert torch.equal(first, expected)
        torch_memory_saver.retain_cpu_backup = True
        del first
        torch_memory_saver.resume()
        after = torch_memory_saver.get_cpu_backup(retained, zero_copy=True)
        assert after.data_ptr() == first_ptr
        assert torch.equal(after, expected)
        assert torch.equal(retained.cpu(), expected)
        del after
        torch_memory_saver.retain_cpu_backup = False
        torch_memory_saver.pause()
        torch_memory_saver.resume()
        assert torch_memory_saver.get_cpu_backup(retained) is None
        assert torch.equal(retained.cpu(), expected)
        del retained
        empty_cache()

    # Tags remain independent, and retained host storage is reused at the same
    # address while its bytes are refreshed. Exercise every visible device.
    if device in ("cuda", "mlu") and not torch.version.hip:
        for device_id in range(mod.device_count()):
            with mod.device(device_id):
                selected_expected = _make_pattern(size=1024, offset=40 + device_id)
                other_expected = _make_pattern(size=1024, offset=80 + device_id)

                with torch_memory_saver.region(tag=f"retained_{device_id}", enable_cpu_backup=True):
                    selected = selected_expected.to(device_id)
                with torch_memory_saver.region(tag=f"other_{device_id}", enable_cpu_backup=True):
                    other = other_expected.to(device_id)

                torch_memory_saver.pause(tag=f"retained_{device_id}")
                first_backup = torch_memory_saver.get_cpu_backup(selected, zero_copy=True)
                first_pointer = first_backup.data_ptr()
                assert torch.equal(first_backup, selected_expected)
                assert torch.equal(other.cpu(), other_expected)

                torch_memory_saver.retain_cpu_backup = True
                assert torch_memory_saver.retain_cpu_backup is True
                del first_backup
                torch_memory_saver.resume(tag=f"retained_{device_id}")
                retained_backup = torch_memory_saver.get_cpu_backup(selected, zero_copy=True)
                assert retained_backup.data_ptr() == first_pointer
                assert torch.equal(retained_backup, selected_expected)
                assert torch.equal(selected.cpu(), selected_expected)
                del retained_backup

                torch_memory_saver.retain_cpu_backup = False
                assert torch_memory_saver.retain_cpu_backup is False
                retained_backup = torch_memory_saver.get_cpu_backup(selected, zero_copy=True)
                assert retained_backup.data_ptr() == first_pointer
                assert torch.equal(retained_backup, selected_expected)
                del retained_backup

                selected_expected = _make_pattern(size=1024, offset=50 + device_id)
                selected.copy_(selected_expected)
                torch_memory_saver.pause(tag=f"retained_{device_id}")
                second_backup = torch_memory_saver.get_cpu_backup(selected, zero_copy=True)
                assert second_backup.data_ptr() == first_pointer
                assert torch.equal(second_backup, selected_expected)

                torch_memory_saver.retain_cpu_backup = True
                del second_backup
                torch_memory_saver.resume(tag=f"retained_{device_id}")
                retained_backup = torch_memory_saver.get_cpu_backup(selected, zero_copy=True)
                assert retained_backup.data_ptr() == first_pointer
                assert torch.equal(retained_backup, selected_expected)
                assert torch.equal(selected.cpu(), selected_expected)
                del retained_backup

                selected_expected = _make_pattern(size=1024, offset=60 + device_id)
                selected.copy_(selected_expected)
                torch_memory_saver.pause(tag=f"retained_{device_id}")
                third_backup = torch_memory_saver.get_cpu_backup(selected, zero_copy=True)
                assert third_backup.data_ptr() == first_pointer
                assert torch.equal(third_backup, selected_expected)

                torch_memory_saver.retain_cpu_backup = False
                del third_backup
                torch_memory_saver.resume(tag=f"retained_{device_id}")
                assert torch.equal(selected.cpu(), selected_expected)
                assert torch_memory_saver.get_cpu_backup(selected) is None

                _assert_cpu_backup_released_on_allocation_free(device=device_id, paused=False)
                _assert_cpu_backup_released_on_allocation_free(device=device_id, paused=True)


def run_backup_policy_first_pause(hook_mode: str):
    torch_memory_saver.hook_mode = hook_mode
    logging.basicConfig(level=logging.DEBUG, stream=sys.stdout)
    assert torch_memory_saver.retain_cpu_backup is False

    device = get_device()
    mod = get_device_module()
    if hook_mode == "torch" and not _torch_supports_detached_mempool_free():
        try:
            with torch_memory_saver.region(
                tag="ro_unsupported", enable_cpu_backup=True, backup_policy="first_pause"
            ):
                pass
        except NotImplementedError:
            return
        raise AssertionError("expected NotImplementedError for first_pause in torch mode < 2.8")

    tms2 = torch_memory_saver.__class__()
    tms2.hook_mode = hook_mode
    with torch_memory_saver.region(
        tag="ro_open", enable_cpu_backup=True, backup_policy="first_pause"
    ):
        _ = torch.empty((1024,), dtype=torch.float32, device=device)
        for bad_call in (
            lambda: torch_memory_saver.pause(),
            lambda: torch_memory_saver.pause("ro_open"),
            lambda: tms2.pause(),
        ):
            try:
                bad_call()
            except RuntimeError:
                pass
            else:
                raise AssertionError("pause() succeeded inside an open first_pause region")
        for bad_nested in (
            lambda: torch_memory_saver.region(tag="rw_nested", enable_cpu_backup=True),
            lambda: tms2.region(tag="rw_nested2", enable_cpu_backup=False),
            lambda: torch_memory_saver.disable(),
        ):
            try:
                with bad_nested():
                    pass
            except RuntimeError:
                pass
            else:
                raise AssertionError("nested scope succeeded inside an open first_pause region")
    empty_cache()

    backends = ["pinned"] if torch.version.hip else ["pinned", "mmap"]
    ro_oracles = {}
    ro_tensors = {}
    for idx, backend in enumerate(backends):
        oracle = _make_pattern(size=4096, offset=11 + idx * 26).to(torch.float32)
        with torch_memory_saver.region(
            tag=f"ro_{backend}",
            enable_cpu_backup=True,
            cpu_backup_backend=backend,
            backup_policy="first_pause",
        ):
            tensor = oracle.to(device)
        ro_oracles[backend] = oracle
        ro_tensors[backend] = tensor

    rw_initial = _make_pattern(size=4096, offset=71).to(torch.float32)
    rw_updated = _make_pattern(size=4096, offset=93).to(torch.float32)
    with torch_memory_saver.region(tag="rw", enable_cpu_backup=True):
        rw = rw_initial.to(device)

    torch_memory_saver.pause()
    ro_ptrs = {
        b: torch_memory_saver.get_cpu_backup(t, zero_copy=True).data_ptr()
        for b, t in ro_tensors.items()
    }

    torch_memory_saver.resume()
    for b, t in ro_tensors.items():
        assert torch.equal(t.cpu(), ro_oracles[b])
        # first_pause keeps CPU shadows across non-retaining resume.
        assert torch_memory_saver.get_cpu_backup(t, zero_copy=True).data_ptr() == ro_ptrs[b]
    assert torch.equal(rw.cpu(), rw_initial)
    assert torch_memory_saver.get_cpu_backup(rw) is None

    # Mutate all tensors on GPU: second pause skips D2H for first_pause slots.
    for t in ro_tensors.values():
        t.fill_(999.0)
    rw.copy_(rw_updated.to(device))

    torch_memory_saver.pause()
    torch_memory_saver.resume()

    for b, t in ro_tensors.items():
        assert torch.equal(t.cpu(), ro_oracles[b])
        assert torch.equal(torch_memory_saver.get_cpu_backup(t, zero_copy=True), ro_oracles[b])
        assert torch_memory_saver.get_cpu_backup(t, zero_copy=True).data_ptr() == ro_ptrs[b]
    assert torch.equal(rw.cpu(), rw_updated)

    # Cross-instance pause() retires pools cleanly so reuse allocates fresh backups and del reclaims host RAM.
    for cycle in range(2):
        oracle = _make_pattern(size=4096, offset=120 + cycle * 30).to(torch.float32)
        with tms2.region(tag="ro_reuse", enable_cpu_backup=True, backup_policy="first_pause"):
            reused = oracle.to(device)
        torch_memory_saver.pause(tag="ro_reuse")
        backup_ptr = tms2.get_cpu_backup(reused, zero_copy=True).data_ptr()
        assert _host_pointer_is_allocated(backup_ptr)
        torch_memory_saver.resume(tag="ro_reuse")
        assert torch.equal(reused.cpu(), oracle)
        del reused
        gc.collect()
        empty_cache()
        mod.synchronize()
        assert not _host_pointer_is_allocated(backup_ptr)

    ro_tensors.clear()
    del rw
    empty_cache()


def run_retain_from_env(hook_mode: str):
    torch_memory_saver.hook_mode = hook_mode
    assert torch_memory_saver.retain_cpu_backup is True


def run_multi_device_mmap_restore(hook_mode: str):
    torch_memory_saver.hook_mode = hook_mode
    tensor_size = 64 * 1024 * 1024
    tensors: list[torch.Tensor] = []

    mod = get_device_module()
    device = get_device()
    for device_id, value in enumerate((7, 13)):
        mod.set_device(device_id)
        with torch_memory_saver.region(
            tag=f"mmap_restore_{device_id}",
            enable_cpu_backup=True,
            cpu_backup_backend="mmap",
        ):
            tensors.append(
                torch.full(
                    (tensor_size,),
                    value,
                    dtype=torch.uint8,
                    device=f"{device}:{device_id}",
                )
            )

    for device_id in range(2):
        mod.set_device(device_id)
        torch_memory_saver.pause(tag=f"mmap_restore_{device_id}")

    mod.set_device(0)
    torch_memory_saver.resume()
    assert mod.current_device() == 0

    restored: list[torch.Tensor] = []
    for device_id, (tensor, value) in enumerate(zip(tensors, (7, 13), strict=True)):
        stream = mod.Stream(device=device_id)
        with mod.stream(stream):
            restored.append(tensor.clone())
        stream.synchronize()
        assert bool(torch.all(restored[-1] == value).item())

    del tensors, restored
    for device_id in range(2):
        with mod.device(device_id):
            mod.empty_cache()


def run_backend_from_env(hook_mode: str):
    # TMS_INIT_CPU_BACKUP_BACKEND is set by the test harness (not here).
    torch_memory_saver.hook_mode = hook_mode
    logging.basicConfig(level=logging.DEBUG, stream=sys.stdout)
    assert os.environ.get("TMS_INIT_CPU_BACKUP_BACKEND") == "mmap"
    device = get_device()
    torch_memory_saver._ensure_initialized()
    cdll = torch_memory_saver._impl._binary_wrapper.cdll
    assert cdll.tms_get_cpu_backup_backend() == b"mmap"

    with torch_memory_saver.region(enable_cpu_backup=True):
        tensor = torch.full((20_000_000,), 10, dtype=torch.uint8, device=device)
    assert cdll.tms_get_cpu_backup_backend() == b"mmap"

    torch_memory_saver.pause()
    assert torch_memory_saver.get_cpu_backup(tensor) is not None
    torch_memory_saver.resume()
    assert tensor[:3].tolist() == [10, 10, 10]
    assert torch_memory_saver.get_cpu_backup(tensor) is None

    del tensor
    empty_cache()


def run_preload_backend_from_env(hook_mode: str):
    # Env is set by the test harness. Allocate outside region() so C++ TLS
    # construction-time parse is what selects mmap.
    assert hook_mode == "preload"
    assert os.environ["TMS_INIT_ENABLE"] == "1"
    assert os.environ["TMS_INIT_ENABLE_CPU_BACKUP"] == "1"
    assert os.environ["TMS_INIT_CPU_BACKUP_BACKEND"] == "mmap"

    tensor_bytes = 64 * 1024 * 1024
    tolerance_bytes = int(0.25 * tensor_bytes)

    def rss_bytes() -> int:
        with open("/proc/self/status") as f:
            return next(int(line.split()[1]) * 1024 for line in f if line.startswith("VmRSS:"))

    torch_memory_saver.hook_mode = hook_mode
    logging.basicConfig(level=logging.DEBUG, stream=sys.stdout)
    torch_memory_saver._ensure_initialized()
    cdll = torch_memory_saver._impl._binary_wrapper.cdll
    assert cdll.tms_get_interesting_region()
    assert cdll.tms_get_enable_cpu_backup()
    assert cdll.tms_get_cpu_backup_backend() == b"mmap"

    sync_device = get_device_module().synchronize
    sync_device()
    tensor = torch.full((tensor_bytes,), 10, dtype=torch.uint8, device=get_device())
    sync_device()
    rss_after_alloc = rss_bytes()

    torch_memory_saver.pause()
    sync_device()
    rss_after_pause = rss_bytes()
    assert torch_memory_saver.get_cpu_backup(tensor) is not None

    torch_memory_saver.resume()
    sync_device()
    rss_after_resume = rss_bytes()
    assert tensor[:3].tolist() == [10, 10, 10]
    assert torch_memory_saver.get_cpu_backup(tensor) is None

    pause_delta = rss_after_pause - rss_after_alloc
    resume_delta = rss_after_resume - rss_after_pause
    assert pause_delta >= tensor_bytes - tolerance_bytes, pause_delta
    assert resume_delta <= -(tensor_bytes - tolerance_bytes), resume_delta

    del tensor
    empty_cache()


def run_rss(hook_mode: str):
    # mmap pause grows process RSS by ~tensor size; non-retaining resume reclaims it.
    tensor_bytes = 2 * 1024**3
    tolerance_bytes = int(0.25 * 1024**3)

    def rss_bytes() -> int:
        with open("/proc/self/status") as f:
            return next(int(line.split()[1]) * 1024 for line in f if line.startswith("VmRSS:"))

    torch_memory_saver.hook_mode = hook_mode
    logging.basicConfig(level=logging.DEBUG, stream=sys.stdout)

    sync_device = get_device_module().synchronize
    sync_device()
    with torch_memory_saver.region(enable_cpu_backup=True, cpu_backup_backend="mmap"):
        tensor = torch.full((tensor_bytes,), 7, dtype=torch.uint8, device=get_device())
    sync_device()
    rss_after_alloc = rss_bytes()

    torch_memory_saver.pause()
    sync_device()
    rss_after_pause = rss_bytes()

    torch_memory_saver.resume()
    sync_device()
    rss_after_resume = rss_bytes()

    assert int(tensor[0].item()) == 7
    pause_delta = rss_after_pause - rss_after_alloc
    resume_delta = rss_after_resume - rss_after_pause
    assert pause_delta >= tensor_bytes - tolerance_bytes, pause_delta
    assert resume_delta <= -(tensor_bytes - tolerance_bytes), resume_delta

    del tensor
    get_device_module().empty_cache()


def _assert_cpu_backup_released_on_allocation_free(device: int, paused: bool) -> None:
    state = "paused" if paused else "active"
    tag = f"retained_free_{state}_{device}"
    expected = _make_pattern(size=4096, offset=100 + device + int(paused))

    with torch_memory_saver.region(tag=tag, enable_cpu_backup=True):
        tensor = expected.to(device)

    torch_memory_saver.retain_cpu_backup = True
    torch_memory_saver.pause(tag=tag)
    backup = torch_memory_saver.get_cpu_backup(tensor, zero_copy=True)
    backup_pointer = backup.data_ptr()
    assert torch.equal(backup, expected)
    assert _host_pointer_is_allocated(backup_pointer)

    if not paused:
        del backup
        torch_memory_saver.resume(tag=tag)
        backup = torch_memory_saver.get_cpu_backup(tensor, zero_copy=True)
        assert backup.data_ptr() == backup_pointer
        assert torch.equal(backup, expected)
        assert torch.equal(tensor.cpu(), expected)

    # MemPool key includes resolved cpu_backup_backend (default pinned).
    pool_key = (tag, True, False, "pinned", device)
    pool = torch_memory_saver._impl._mem_pools.pop(pool_key)
    get_device_module().synchronize(device)
    del backup

    with torch_memory_saver._impl._with_region_config(
        tag=tag,
        enable_cpu_backup=True,
        cpu_backup_backend="pinned",
    ):
        del tensor
        del pool
        gc.collect()
        get_device_module().empty_cache()

    get_device_module().synchronize(device)
    assert not _host_pointer_is_allocated(backup_pointer)
    torch_memory_saver.retain_cpu_backup = False


def _host_pointer_is_allocated(pointer: int) -> bool:
    if is_mlu():
        return _mlu_host_pointer_is_allocated(pointer)
    musa = get_device() == "musa"
    prefix = "hip" if torch.version.hip else "musa" if musa else "cuda"
    # torch loads libmusart without global visibility, so bind it directly on MUSA.
    cdll = (
        ctypes.CDLL(find_library("musart") or "libmusart.so")
        if musa
        else torch_memory_saver._impl._binary_wrapper.cdll
    )
    host_get_flags = getattr(cdll, f"{prefix}HostGetFlags")
    host_get_flags.argtypes = [ctypes.POINTER(ctypes.c_uint), ctypes.c_void_p]
    host_get_flags.restype = ctypes.c_int
    get_last_error = getattr(cdll, f"{prefix}GetLastError")
    get_last_error.argtypes = []
    get_last_error.restype = ctypes.c_int

    flags = ctypes.c_uint()
    status = host_get_flags(ctypes.byref(flags), ctypes.c_void_p(pointer))
    if status != 0:
        get_last_error()
    return status == 0


def _mlu_host_pointer_is_allocated(pointer: int) -> bool:
    class PointerAttributes(ctypes.Structure):
        _fields_ = [
            ("type", ctypes.c_int),
            ("device", ctypes.c_int),
            ("size", ctypes.c_size_t),
            ("devicePointer", ctypes.c_void_p),
            ("hostPointer", ctypes.c_void_p),
            ("cacheMode", ctypes.c_int),
            ("deviceBasePointer", ctypes.c_void_p),
        ]

    get_attributes = torch_memory_saver._impl._binary_wrapper.cdll.cnrtPointerGetAttributes
    get_attributes.argtypes = [ctypes.POINTER(PointerAttributes), ctypes.c_void_p]
    get_attributes.restype = ctypes.c_int
    attributes = PointerAttributes()
    status = get_attributes(ctypes.byref(attributes), ctypes.c_void_p(pointer))
    assert status == 0, f"cnrtPointerGetAttributes failed: {status}"
    # cnrtMemTypeUnregistered = 0, cnrtMemTypeHost = 1.
    assert attributes.type in (0, 1), attributes.type
    return attributes.type == 1


def _make_pattern(size: int, offset: int) -> torch.Tensor:
    return torch.arange(size, dtype=torch.int64).add(offset).remainder(251).to(torch.uint8)


if __name__ == "__main__":
    run(hook_mode=sys.argv[1])
