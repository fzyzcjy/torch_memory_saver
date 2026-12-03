import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import pytest


def _run_cmd(cmd, *, env=None, cwd=None, check=True):
    return subprocess.run(
        cmd,
        env=env,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120.0,
        check=check,
    )


def test_native_direct_io(tmp_path):
    root = Path(__file__).resolve().parents[1]
    source = tmp_path / "direct.cpp"
    source.write_text(r'''
#include "csrc/disk_backend.cpp"
#include <cassert>

static int write_fault = 0, read_fault = 0;
static size_t short_alignment = 0;

struct TestFile {
    int fd;
    explicit TestFile(int value) : fd(value) {}
    ~TestFile() { if (fd >= 0) close(fd); }
    void finish() { int value = fd; fd = -1; system_check(close(value) == 0, "close"); }
};

extern "C" ssize_t __real_pwrite(int, const void*, size_t, off_t);
extern "C" ssize_t __real_pread(int, void*, size_t, off_t);
extern "C" ssize_t __wrap_pwrite(int fd, const void* p, size_t n, off_t o) {
    if (write_fault == 1) { write_fault = 2; errno = EINTR; return -1; }
    if (write_fault == 2) { write_fault = 0; n = short_alignment; }
    return __real_pwrite(fd, p, n, o);
}
extern "C" ssize_t __wrap_pread(int fd, void* p, size_t n, off_t o) {
    if (read_fault == 1) { read_fault = 2; errno = EINTR; return -1; }
    if (read_fault == 2) { read_fault = 0; n = short_alignment; }
    return __real_pread(fd, p, n, o);
}

int main(int, char** argv) {
    assert(compute_disk_backup_dir_from_env().empty());
    char name[4096];
    snprintf(name, sizeof(name), "%s/native_XXXXXX", argv[1]);
    TestFile file(mkostemp(name, O_DIRECT | O_CLOEXEC));
    system_check(file.fd >= 0, "create direct fixture");
    assert(unlink(name) == 0);
    assert(!std::filesystem::exists(name));
    uint32_t dio_mask = 0, mem_align = 0, offset_align = 0;
    system_check(query_fd_dioalign(file.fd, dio_mask, mem_align, offset_align), "statx");
    if (!(dio_mask & kTmsStatxDioAlign)) {
        // Test fixture fallback when local FS lacks STATX_DIOALIGN; configure() still requires it.
        mem_align = offset_align = 4096;
    }
    assert(fcntl(file.fd, F_GETFL) & O_DIRECT);
    assert(fcntl(file.fd, F_GETFD) & FD_CLOEXEC);
    size_t align = std::lcm(mem_align, offset_align);
    void* buffer = nullptr;
    assert(posix_memalign(&buffer, std::max(align, sizeof(void*)), 4 * align) == 0);
    for (size_t logical : {size_t(1), align - 1, align, align + 1, 3 * align - 1}) {
        size_t padded = round_up(logical, offset_align);
        for (int cycle = 0; cycle < 3; ++cycle) {
            memset(buffer, 0, padded);
            memset(buffer, cycle + 51, logical);
            assert(ftruncate(file.fd, padded) == 0);
            direct_io(file.fd, buffer, padded, 0, offset_align, mem_align, true);
            memset(buffer, 0xff, padded);
            direct_io(file.fd, buffer, padded, 0, offset_align, mem_align, false);
            for (size_t i = 0; i < padded; ++i)
                assert(static_cast<unsigned char*>(buffer)[i] == (i < logical ? cycle + 51 : 0));
        }
    }
    short_alignment = align;
    memset(buffer, 0x73, 4 * align);
    write_fault = 1;
    direct_io(file.fd, buffer, 4 * align, 0, offset_align, mem_align, true);
    memset(buffer, 0, 4 * align);
    read_fault = 1;
    direct_io(file.fd, buffer, 4 * align, 0, offset_align, mem_align, false);
    assert(write_fault == 0 && read_fault == 0);
    for (size_t i = 0; i < 4 * align; ++i) assert(static_cast<unsigned char*>(buffer)[i] == 0x73);

    bool failed = false;
    assert(ftruncate(file.fd, 0) == 0);
    try { direct_io(file.fd, buffer, align, 0, offset_align, mem_align, false); }
    catch (const std::runtime_error&) { failed = true; }
    assert(failed);

    failed = false;
    try { direct_io(file.fd, static_cast<char*>(buffer) + 1, align, 0, offset_align, mem_align, true); }
    catch (const std::runtime_error&) { failed = true; }
    assert(failed);

    assert(json_string("a\x01\"\\") == "\"a\\u0001\\\"\\\\\"");
    free(buffer);
    file.finish();
    return 0;
}
''', encoding="utf-8")
    binary = tmp_path / "direct"
    _run_cmd(
        ["g++", "-std=c++17", "-pthread", "-Wall", "-Wextra", "-Werror",
         "-DUSE_XPU", "-DTMS_TEST_DIRECT_IO_HELPERS",
         "-I", str(root), str(source), "-Wl,--wrap=pwrite", "-Wl,--wrap=pread", "-o", str(binary)]
    )
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMS_TEST_DISK_DIR")) as disk_dir:
        env = {k: v for k, v in os.environ.items() if k != "TMS_DISK_BACKUP_DIR"}
        _run_cmd([str(binary), disk_dir], env=env)


def test_native_buffered_disk_fallback(tmp_path):
    root = Path(__file__).resolve().parents[1]
    stub_inc = tmp_path / "stub_inc"
    stub_inc.mkdir()
    (stub_inc / "cn_api.h").write_text(r'''
#pragma once
#include <cstdint>
typedef int CNresult;
typedef uint64_t CNaddr;
typedef int CNdev;
typedef uint64_t CNmemGenericAllocationHandle;
#define CN_SUCCESS 0
#define CN_MEMORY_ERROR_OUT_OF_MEMORY 2
#define CN_MEM_ALLOCATION_TYPE_DEFAULT 0
#define CN_MEM_LOCATION_TYPE_DEVICE 0
#define CN_MEM_HANDLE_TYPE_NONE 0
#define CN_MEM_ALLOC_GRANULARITY_MINIMUM 0
#define CN_MEM_ACCESS_FLAGS_PROT_READWRITE 0
struct CNmemLocation { int type; int id; };
struct CNmemAllocationProp { int type; CNmemLocation location; int requestedHandleTypes; };
struct CNmemAccessDesc { CNmemLocation location; int accessFlags; };
inline CNresult cnGetErrorString(CNresult, const char** s) { *s = "ok"; return CN_SUCCESS; }
inline CNresult cnMemCreate(CNmemGenericAllocationHandle*, size_t, const CNmemAllocationProp*, unsigned int) { return CN_SUCCESS; }
inline CNresult cnMemGetAllocationGranularity(size_t* g, const CNmemAllocationProp*, int) { *g = 4096; return CN_SUCCESS; }
inline CNresult cnMemSetAccess(CNaddr, size_t, const CNmemAccessDesc*, size_t) { return CN_SUCCESS; }
inline CNresult cnCtxGetDevice(CNdev* d) { *d = 0; return CN_SUCCESS; }
inline CNresult cnDeviceGet(CNdev* d, int ord) { *d = ord; return CN_SUCCESS; }
inline CNresult cnMemAddressReserve(CNaddr*, size_t, size_t, CNaddr, unsigned long long) { return CN_SUCCESS; }
inline CNresult cnMemAddressFree(CNaddr, size_t) { return CN_SUCCESS; }
inline CNresult cnMemMap(CNaddr, size_t, size_t, CNmemGenericAllocationHandle, unsigned long long) { return CN_SUCCESS; }
inline CNresult cnMemUnmap(CNaddr, size_t) { return CN_SUCCESS; }
inline CNresult cnMemRelease(CNmemGenericAllocationHandle) { return CN_SUCCESS; }
''', encoding="utf-8")
    (stub_inc / "cnrt.h").write_text(r'''
#pragma once
#include <cstdlib>
#include <cstring>
typedef int cnrtRet_t;
typedef void* cnrtQueue_t;
typedef int cnrtMemTransDir_t;
#define cnrtSuccess 0
#define cnrtErrorNoMem 2
#define cnrtMemcpyDevToHost 0
#define cnrtMemcpyHostToDev 1
inline const char* cnrtGetErrorStr(cnrtRet_t) { return "stub"; }
inline cnrtRet_t cnrtMalloc(void**, size_t) { return cnrtSuccess; }
inline cnrtRet_t cnrtFree(void*) { return cnrtSuccess; }
inline cnrtRet_t cnrtHostMalloc(void** p, size_t sz) {
    *p = std::malloc(sz);
    return *p ? cnrtSuccess : cnrtErrorNoMem;
}
inline cnrtRet_t cnrtFreeHost(void* p) { std::free(p); return cnrtSuccess; }
inline cnrtRet_t cnrtMemGetInfo(size_t*, size_t*) { return cnrtSuccess; }
inline cnrtRet_t cnrtSyncDevice() { return cnrtSuccess; }
inline cnrtRet_t cnrtGetDevice(int* d) { *d = 0; return cnrtSuccess; }
inline cnrtRet_t cnrtSetDevice(int) { return cnrtSuccess; }
inline cnrtRet_t cnrtMemcpy(void* dst, void* src, size_t sz, cnrtMemTransDir_t) {
    if (sz > 0) std::memcpy(dst, src, sz);
    return cnrtSuccess;
}
''', encoding="utf-8")
    source = tmp_path / "buffered.cpp"
    source.write_text(r'''
#include "csrc/disk_backend.cpp"
#include <cassert>
#include <cstring>
#include <vector>

int main(int, char** argv) {
    std::string dir(argv[1]);
    DiskBackend backend(compute_disk_backup_dir_from_env(), 1024);

    std::string init_info = backend.info();
    assert(init_info.find("\"direct\":false") != std::string::npos);
    assert(init_info.find("\"directory\":\"/tmp\"") != std::string::npos);
    assert(init_info.find("\"alignment_source\":\"buffered\"") != std::string::npos);

    backend.set_dir(dir);
    backend.require_configured();
    assert(backend.info().find("\"directory\":" + json_string(dir)) != std::string::npos);
    assert(backend.info().find("\"requested_numa_node\"") == std::string::npos);
    assert(backend.info().find("\"observed_numa_nodes\"") == std::string::npos);

    const size_t total = 2500;  // spans 3 chunks (1024 + 1024 + 452 tail)
    std::vector<uint8_t> gpu_buf(total);
    for (size_t i = 0; i < total; ++i) gpu_buf[i] = static_cast<uint8_t>((i * 31 + 7) & 0xff);

    DiskBackupSlot slot;
    backend.offload(gpu_buf.data(), total, slot);
    assert(slot.populated && slot.fd >= 0 && slot.logical_bytes == total);
    assert(std::filesystem::is_empty(dir));
    assert(backend.info().find("\"active_slots\":1") != std::string::npos);
    assert(backend.info().find("\"process_directory\"") == std::string::npos);

    for (int cycle = 0; cycle < 2; ++cycle) {
        std::fill(gpu_buf.begin(), gpu_buf.end(), static_cast<uint8_t>(0xfe - cycle));
        backend.onload(gpu_buf.data(), total, slot);
        for (size_t i = 0; i < total; ++i) {
            assert(gpu_buf[i] == static_cast<uint8_t>((i * 31 + 7) & 0xff));
        }
    }

    int saved_fd = slot.fd;
    backend.release(slot);
    assert(!slot.populated && slot.fd == -1);
    errno = 0;
    assert(fcntl(saved_fd, F_GETFD) == -1 && errno == EBADF);
    assert(backend.info().find("\"active_slots\":0") != std::string::npos);
    assert(backend.info().find("\"active_padded_bytes\":0") != std::string::npos);
    return 0;
}
''', encoding="utf-8")
    binary = tmp_path / "buffered"
    _run_cmd(
        ["g++", "-std=c++17", "-pthread", "-Wall", "-Wextra", "-Werror", "-DUSE_MLU",
         "-I", str(stub_inc), "-I", str(root), str(source), "-o", str(binary)]
    )
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMS_TEST_DISK_DIR")) as disk_dir:
        env = {k: v for k, v in os.environ.items() if k != "TMS_DISK_BACKUP_DIR"}
        _run_cmd([str(binary), disk_dir], env=env)


def test_region_backup_validation_and_version_gate(tmp_path, monkeypatch):
    import torch
    from torch_memory_saver.binary_wrapper import _setup_function_signatures
    from torch_memory_saver.entrypoint import (
        TorchMemorySaver,
        _TorchMemorySaverImpl,
        _torch_supports_detached_mempool_free,
        _validate_region_args,
    )

    assert _validate_region_args(
        enable_cpu_backup=False, enable_disk_backup=False, backup_policy="every_pause"
    ) is None
    assert _validate_region_args(
        enable_cpu_backup=True, enable_disk_backup=False, backup_policy="first_pause"
    ) is None
    assert _validate_region_args(
        enable_cpu_backup=False, enable_disk_backup=True, backup_policy="first_pause"
    ) is None

    tms = TorchMemorySaver()
    for bad_kwarg in (
        dict(backup="cpu"),
        dict(write_once=True),
        dict(readonly_disk_backup=True),
    ):
        with pytest.raises(TypeError):
            with tms.region(**bad_kwarg):
                pass
    for bad_kwargs in (
        dict(enable_cpu_backup=True, enable_disk_backup=True),
        dict(enable_cpu_backup="true"),
        dict(enable_disk_backup=1),
        dict(backup_policy="invalid"),
        dict(backup_policy=True),
        dict(backup_policy="first_pause"),
        dict(enable_disk_backup=True, cpu_backup_backend="mmap"),
    ):
        with pytest.raises(ValueError):
            with tms.region(**bad_kwargs):
                pass

    with pytest.raises(ValueError, match="hook_mode"):
        tms.hook_mode = "invalid"
    tms.hook_mode = "torch"
    tms.hook_mode = "torch"
    with pytest.raises(RuntimeError, match="already set"):
        tms.hook_mode = "preload"

    assert not hasattr(tms, "clear_disk_backup_dir")
    assert not hasattr(tms, "configure_direct_disk_backup")
    assert not hasattr(tms, "get_disk_backup_info")
    assert callable(tms._get_disk_backup_info)

    dir_checks = tmp_path / "dir_checks"
    dir_checks.mkdir()
    keep_file = dir_checks / "keep.txt"
    keep_file.write_bytes(b"keep")

    tms_torch = TorchMemorySaver()
    tms_torch.hook_mode = "torch"
    with pytest.raises(ValueError, match="NUL"):
        tms_torch.set_disk_backup_dir("bad\x00path")
    tms_torch._ensure_initialized()
    with pytest.raises(RuntimeError, match="after initialization"):
        tms_torch.hook_mode = "preload"
    dangling = dir_checks / "dangling"
    dangling.symlink_to(dir_checks / "missing_target")
    loop_a = dir_checks / "loop_a"
    loop_b = dir_checks / "loop_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    for bad_dir in (keep_file, keep_file / "child", dangling, dangling / "child", loop_a, loop_a / "child"):
        with pytest.raises(RuntimeError, match="directory"):
            tms_torch.set_disk_backup_dir(str(bad_dir))
    lazy_missing = dir_checks / "lazy_missing" / "nested"
    tms_torch.set_disk_backup_dir(str(lazy_missing))
    assert not (dir_checks / "lazy_missing").exists()

    for ver in (
        "2.6.0+cu124", "2.7.1", "2.8.0a0+5228986c39", "2.8.0b1",
        "2.8.0rc1", "2.8.0-rc1", "2.8.0preview1", "2.8.0.dev20250201",
        "2.8.0+!", "2.8.0+cu128!", "2.8.0.post1garbage", "invalid-ver",
    ):
        monkeypatch.setattr(torch, "__version__", ver)
        assert not _torch_supports_detached_mempool_free(), ver
    for ver in (
        "2.8", "2.8.0", "2.8.0+cu128", "2.8.0.post1", "2.8.0post1",
        "2.8.0.post1+cu128", "2.8.1a0+git1234", "1!2.0.0",
    ):
        monkeypatch.setattr(torch, "__version__", ver)
        assert _torch_supports_detached_mempool_free(), ver

    req_symbols = (
        "tms_set_current_tag", "tms_get_current_tag",
        "tms_set_interesting_region", "tms_get_interesting_region",
        "tms_set_enable_cpu_backup", "tms_get_enable_cpu_backup",
        "tms_set_cpu_backup_backend", "tms_get_cpu_backup_backend",
        "tms_set_enable_disk_backup", "tms_get_enable_disk_backup",
        "tms_set_first_pause_only", "tms_get_first_pause_only", "tms_supports_first_pause_only",
        "tms_set_disk_backup_dir", "tms_set_disk_backup_dir_checked",
        "tms_get_disk_backup_info",
        "tms_pause", "tms_resume", "tms_affected_devices",
        "set_memory_margin_bytes", "tms_set_retain_cpu_backup",
        "tms_get_retain_cpu_backup", "tms_get_cpu_backup_pointer",
    )
    with pytest.raises(AttributeError):
        _setup_function_signatures(
            SimpleNamespace(**{name: SimpleNamespace() for name in req_symbols if name != "tms_set_first_pause_only"})
        )

    monkeypatch.setattr(torch.version, "hip", None)
    _TorchMemorySaverImpl._check_disk_capabilities(SimpleNamespace(_is_xpu=False))
    with pytest.raises(NotImplementedError, match="Intel XPU"):
        _TorchMemorySaverImpl._check_disk_capabilities(SimpleNamespace(_is_xpu=True))
    monkeypatch.setattr(torch.version, "hip", "6.4.0")
    with pytest.raises(NotImplementedError, match="ROCm < 7.0"):
        _TorchMemorySaverImpl._check_disk_capabilities(SimpleNamespace(_is_xpu=False))
    monkeypatch.setattr(torch.version, "hip", "7.0.0")
    _TorchMemorySaverImpl._check_disk_capabilities(SimpleNamespace(_is_xpu=False))
    monkeypatch.setattr(torch.version, "hip", None)
    _TorchMemorySaverImpl._check_disk_capabilities(SimpleNamespace(_is_xpu=False, _is_musa=True))
    _TorchMemorySaverImpl._check_disk_capabilities(SimpleNamespace(_is_xpu=False, _is_musa=False))


def test_extension_symbol_visibility():
    import torch_memory_saver

    nm_bin = shutil.which("nm")
    if nm_bin is None:
        pytest.skip("nm is not installed")
    root = Path(__file__).resolve().parents[1]
    pkg_dir = Path(torch_memory_saver.__file__).resolve().parent
    binaries = sorted(
        {p.resolve() for search in (root, pkg_dir, pkg_dir.parent) if search.is_dir()
         for p in search.glob("torch_memory_saver_hook_mode_*.so") if p.is_file()}
    )
    if not binaries:
        pytest.skip("no built torch_memory_saver_hook_mode_*.so binaries found")

    for binary in binaries:
        undef = _run_cmd([nm_bin, "-D", "-u", str(binary)]).stdout.splitlines()
        defined = _run_cmd([nm_bin, "-D", "--defined-only", str(binary)]).stdout.splitlines()
        assert not any("statx" in ln for ln in undef), binary.name
        assert not any("DiskBackend" in ln or "TorchMemorySaver" in ln for ln in defined), binary.name
