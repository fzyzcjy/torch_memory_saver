#include "disk_backend.h"
#include "macro.h"
#include "utils.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <fcntl.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/vfs.h>
#endif
#if TMS_DIRECT_DISK_IO
#include <sys/mman.h>
#endif

#ifndef TMPFS_MAGIC
#define TMPFS_MAGIC 0x01021994
#endif
#ifndef RAMFS_MAGIC
#define RAMFS_MAGIC 0x858458f6
#endif

namespace {

#if !TMS_DIRECT_DISK_IO  // Buffered I/O helpers (ROCm, MUSA, MLU)
void pwrite_all(int fd, const void* buf, size_t n, off_t offset) {
    size_t done = 0;
    while (done < n) {
        ssize_t w = pwrite(fd, (const uint8_t*) buf + done, n - done, offset + (off_t) done);
        if (w < 0) {
            if (errno == EINTR) continue;
            SIMPLE_CHECK(false, (std::string("pwrite to disk backup file failed: ") + strerror(errno)).c_str());
        }
        SIMPLE_CHECK(w > 0, "pwrite to disk backup file returned 0");
        done += (size_t) w;
    }
}

void pread_all(int fd, void* buf, size_t n, off_t offset) {
    size_t done = 0;
    while (done < n) {
        ssize_t r = pread(fd, (uint8_t*) buf + done, n - done, offset + (off_t) done);
        if (r < 0) {
            if (errno == EINTR) continue;
            SIMPLE_CHECK(false, (std::string("pread from disk backup file failed: ") + strerror(errno)).c_str());
        }
        SIMPLE_CHECK(r > 0, "pread from disk backup file returned 0 (unexpected EOF)");
        done += (size_t) r;
    }
}

void stream_chunked(int fd, void* gpu_ptr, size_t size, void* staging, size_t chunk, bool to_disk) {
    size_t offset = 0;
    while (offset < size) {
        size_t n = std::min(chunk, size - offset);
        if (to_disk) {
            CUDA_ERROR_CHECK(cudaMemcpy(staging, (uint8_t*) gpu_ptr + offset, n, cudaMemcpyDeviceToHost));
            pwrite_all(fd, staging, n, (off_t) offset);
        } else {
            pread_all(fd, staging, n, (off_t) offset);
            CUDA_ERROR_CHECK(cudaMemcpy((uint8_t*) gpu_ptr + offset, staging, n, cudaMemcpyHostToDevice));
        }
        offset += n;
    }
}

// Drop this file's pages from the page cache (no effect on tmpfs).
void drop_page_cache(int fd, size_t size) {
    fsync(fd);
#if defined(__linux__)
    posix_fadvise(fd, 0, (off_t) size, POSIX_FADV_DONTNEED);
#else
    (void)size;
#endif
}
#endif  // !TMS_DIRECT_DISK_IO

int create_unlinked_temp_file(const std::string& dir, const char* prefix, int open_flags,
                              const char* op_name) {
    std::string tmpl = dir + "/" + prefix + "XXXXXX";
    int fd = ::mkostemp(tmpl.data(), open_flags);
    SIMPLE_CHECK(fd >= 0,
                 (std::string("direct disk backup: ") + op_name + ": " + strerror(errno)).c_str());
    SIMPLE_CHECK(::unlink(tmpl.c_str()) == 0,
                 (std::string("direct disk backup: unlink anonymous disk backup file: ") +
                  strerror(errno)).c_str());
    return fd;
}

#if TMS_DIRECT_DISK_IO || defined(TMS_TEST_DIRECT_IO_HELPERS)  // O_DIRECT helpers
size_t round_up(size_t n, size_t a) {
    SIMPLE_CHECK(a && n <= std::numeric_limits<size_t>::max() - (a - 1),
                 "direct disk backup: size/alignment overflow");
    return (n + a - 1) / a * a;
}

void direct_io(int fd, void* buf, size_t n, size_t offset, size_t alignment, bool write) {
    SIMPLE_CHECK(alignment && n % alignment == 0 && offset % alignment == 0 &&
                 reinterpret_cast<uintptr_t>(buf) % alignment == 0,
                 "direct disk backup: unaligned direct I/O request; refusing buffered fallback");
    size_t done = 0;
    while (done < n) {
        ssize_t result = write
            ? pwrite(fd, static_cast<uint8_t*>(buf) + done, n - done, offset + done)
            : pread(fd, static_cast<uint8_t*>(buf) + done, n - done, offset + done);
        if (result < 0 && errno == EINTR) continue;
        SIMPLE_CHECK(result >= 0,
                     (std::string(write ? "direct disk backup: O_DIRECT pwrite: "
                                        : "direct disk backup: O_DIRECT pread: ") + strerror(errno)).c_str());
        SIMPLE_CHECK(result > 0,
                     (write ? "direct disk backup: zero-length write"
                            : "direct disk backup: unexpected EOF"));
        done += static_cast<size_t>(result);
        SIMPLE_CHECK(done == n || done % alignment == 0,
                     "direct disk backup: unaligned short direct I/O; refusing buffered fallback");
    }
}
#endif

}  // namespace

std::string compute_disk_backup_dir_from_env() {
    const char* dir = std::getenv("TMS_DISK_BACKUP_DIR");
    return (dir && dir[0] != '\0') ? std::string(dir) : std::string();
}

size_t compute_disk_chunk_bytes_from_env() {
    const char* chunk_mb = std::getenv("TMS_DISK_BACKUP_CHUNK_MB");
    size_t mb = (chunk_mb != nullptr) ? std::strtoull(chunk_mb, nullptr, 10) : 256;
    if (mb == 0) mb = 256;
    return mb * 1024ull * 1024ull;
}

DiskBackend::DiskBackend(std::string dir, size_t chunk_bytes)
    : dir_(std::move(dir)), chunk_bytes_(chunk_bytes) {}

DiskBackend::~DiskBackend() {
#if TMS_DIRECT_DISK_IO
    if (owns_process_resources_() && staging_buf_ != nullptr) {
        cudaHostUnregister(staging_buf_);
        munmap(staging_buf_, chunk_bytes_);
    }
    owner_pid_ = 0;
#endif
    staging_buf_ = nullptr;
}

void DiskBackend::set_dir(const std::string& dir) {
    if (dir.empty()) {
        throw std::runtime_error("direct disk backup: disk backup directory must be nonempty");
    }
#if TMS_DIRECT_DISK_IO
    if (configured_) {
        if (!matches_configured_dir_(dir)) {
            throw std::runtime_error("direct disk backup: placement is immutable after configuration");
        }
        return;
    }
#endif
    dir_ = dir;
#if !TMS_DIRECT_DISK_IO
    checked_fs_ = false;
#endif
}

#if !TMS_DIRECT_DISK_IO  // Buffered backend (ROCm, MUSA, MLU — upstream path)
bool DiskBackend::is_configured() const {
    return true;
}

void DiskBackend::require_configured() {}

std::string DiskBackend::effective_dir_() const {
    return dir_.empty() ? std::string("/tmp") : dir_;
}

void DiskBackend::ensure_staging_buf_() {
    if (chunk_bytes_ == 0) {
        chunk_bytes_ = compute_disk_chunk_bytes_from_env();
    }
    if (staging_buf_ == nullptr) {
        CUDA_ERROR_CHECK(cudaMallocHost(&staging_buf_, chunk_bytes_));
        SIMPLE_CHECK(staging_buf_ != nullptr, "failed to allocate pinned disk staging buffer");
    }
}

void DiskBackend::warn_once_if_not_real_disk_() {
    if (checked_fs_) return;
    checked_fs_ = true;
#if defined(__linux__)
    const std::string base = effective_dir_();
    struct statfs sfs{};
    if (statfs(base.c_str(), &sfs) == 0 &&
        (sfs.f_type == TMPFS_MAGIC || sfs.f_type == RAMFS_MAGIC)) {
        std::cerr << "[torch_memory_saver.cpp] WARNING: disk backup dir '" << base
                  << "' is tmpfs/ramfs; backups live in RAM and do not bound host memory. "
                  << "Point TMS_DISK_BACKUP_DIR at a real disk mount." << std::endl;
    }
#endif
}

int DiskBackend::create_slot_file_(size_t size) {
    const std::string base = effective_dir_();
    warn_once_if_not_real_disk_();
    std::error_code ec;
    std::filesystem::create_directories(base, ec);

    int fd = create_unlinked_temp_file(base, ".tms_slot_", O_CLOEXEC, "create buffered disk backup file");
    if (size > 0) {
#if defined(__linux__)
        int fret = posix_fallocate(fd, 0, (off_t) size);
        if (fret != 0) {
            if (fret == EOPNOTSUPP || fret == ENOTSUP || fret == EINVAL) {
                SIMPLE_CHECK(ftruncate(fd, (off_t) size) == 0,
                             (std::string("ftruncate fallback failed: ") + strerror(errno)).c_str());
            } else {
                SIMPLE_CHECK(false, (std::string("posix_fallocate failed: ") + strerror(fret)).c_str());
            }
        }
#else
        SIMPLE_CHECK(ftruncate(fd, (off_t) size) == 0,
                     (std::string("ftruncate failed: ") + strerror(errno)).c_str());
#endif
    }
    return fd;
}

void DiskBackend::offload(void* gpu_ptr, size_t size, DiskBackupSlot& slot) {
    ensure_staging_buf_();
    SIMPLE_CHECK(!slot.populated && slot.fd < 0, "disk backup slot already populated");
    SIMPLE_CHECK(size <= (size_t) std::numeric_limits<off_t>::max(), "file size overflow");
    int fd = create_slot_file_(size);
    stream_chunked(fd, gpu_ptr, size, staging_buf_, chunk_bytes_, /*to_disk=*/true);
    drop_page_cache(fd, size);
    slot.fd = fd;
    slot.logical_bytes = size;
    slot.padded_bytes = size;
    slot.populated = true;
}

void DiskBackend::onload(void* gpu_ptr, size_t size, DiskBackupSlot& slot) {
    ensure_staging_buf_();
    SIMPLE_CHECK(slot.populated && slot.fd >= 0 && slot.logical_bytes == size,
                 "missing/mismatched disk backup");
    stream_chunked(slot.fd, gpu_ptr, size, staging_buf_, chunk_bytes_, /*to_disk=*/false);
    drop_page_cache(slot.fd, size);
}
#else  // TMS_DIRECT_DISK_IO (Linux CUDA — strict O_DIRECT)
bool DiskBackend::owns_process_resources_() const noexcept {
    return owner_pid_ != 0 && ::getpid() == owner_pid_;
}

bool DiskBackend::matches_configured_dir_(const std::string& dir) const noexcept {
    std::error_code ec;
    std::filesystem::path normalized = std::filesystem::canonical(dir, ec);
    return !ec && normalized.string() == dir_;
}

bool DiskBackend::is_configured() const {
    return configured_ || !dir_.empty();
}

void DiskBackend::require_configured() {
    if (!configured_) {
        SIMPLE_CHECK(!dir_.empty(),
                     "configure disk backup first: call set_disk_backup_dir(path) or set TMS_DISK_BACKUP_DIR");
        configure_(dir_);
    }
}

void DiskBackend::ensure_staging_buf_() {
    SIMPLE_CHECK(owns_process_resources_(),
                 "direct disk backup: inherited pre-fork disk backend cannot allocate staging buffer in child");
    if (staging_buf_ != nullptr) return;
    long page = sysconf(_SC_PAGESIZE);
    SIMPLE_CHECK(page > 0, "direct disk backup: cannot query page size");
    const size_t page_bytes = static_cast<size_t>(page);
    const size_t alignment = std::max<size_t>(page_bytes, 4096);
    SIMPLE_CHECK(chunk_bytes_ > 0 && chunk_bytes_ % alignment == 0,
                 "direct disk backup: staging chunk must satisfy page and direct I/O alignments");
    io_alignment_ = alignment;
    void* buf = mmap(nullptr, chunk_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    SIMPLE_CHECK(buf != MAP_FAILED,
                 (std::string("direct disk backup: anonymous mmap staging: ") + strerror(errno)).c_str());
    SIMPLE_CHECK(reinterpret_cast<uintptr_t>(buf) % alignment == 0,
                 "direct disk backup: mmap staging buffer is not aligned");
    // Prevent concurrent fork() from marking O_DIRECT staging pages copy-on-write.
    SIMPLE_CHECK(madvise(buf, chunk_bytes_, MADV_DONTFORK) == 0,
                 (std::string("direct disk backup: madvise MADV_DONTFORK staging: ") + strerror(errno)).c_str());
#ifdef MADV_NOHUGEPAGE
    // Avoid THP collapse migration PTEs across the staging range on 64 KB-page systems.
    if (madvise(buf, chunk_bytes_, MADV_NOHUGEPAGE) != 0) {}
#endif
    memset(buf, 0, chunk_bytes_);
    CUDA_ERROR_CHECK(cudaHostRegister(buf, chunk_bytes_, cudaHostRegisterPortable));
    staging_buf_ = buf;
}

void DiskBackend::configure_(const std::string& dir) {
    const size_t resolved_chunk_bytes = chunk_bytes_ ? chunk_bytes_ : compute_disk_chunk_bytes_from_env();
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    SIMPLE_CHECK(!ec, (std::string("direct disk backup: create directory: ") + ec.message()).c_str());
    std::filesystem::path normalized_path = std::filesystem::canonical(dir, ec);
    SIMPLE_CHECK(!ec, (std::string("direct disk backup: canonicalize directory: ") + ec.message()).c_str());
    std::string normalized = normalized_path.string();
    struct statfs fs{};
    SIMPLE_CHECK(statfs(normalized.c_str(), &fs) == 0,
                 (std::string("direct disk backup: statfs: ") + strerror(errno)).c_str());
    SIMPLE_CHECK(fs.f_type != TMPFS_MAGIC && fs.f_type != RAMFS_MAGIC,
                 "direct disk backup: tmpfs/ramfs cannot back disk offload");

    dir_ = std::move(normalized);
    owner_pid_ = ::getpid();
    chunk_bytes_ = resolved_chunk_bytes;

    int probe_fd = create_unlinked_temp_file(dir_, ".tms_probe_", O_DIRECT | O_CLOEXEC, "open O_DIRECT probe");
    ensure_staging_buf_();

    // Probe both directions through the actual registered staging buffer.
    size_t n = io_alignment_;
    memset(staging_buf_, 0xa5, n);
    direct_io(probe_fd, staging_buf_, n, 0, io_alignment_, true);
    memset(staging_buf_, 0, n);
    direct_io(probe_fd, staging_buf_, n, 0, io_alignment_, false);
    for (size_t i = 0; i < n; ++i) {
        SIMPLE_CHECK(static_cast<uint8_t*>(staging_buf_)[i] == 0xa5,
                     "direct disk backup: direct probe data mismatch");
    }
    ::close(probe_fd);
    configured_ = true;
}

void DiskBackend::stream_(int fd, void* gpu_ptr, size_t size, bool to_disk) {
    for (size_t offset = 0; offset < size;) {
        size_t n = std::min(chunk_bytes_, size - offset);
        size_t padded = round_up(n, io_alignment_);
        if (to_disk) {
            CUDA_ERROR_CHECK(cudaMemcpy(staging_buf_, static_cast<uint8_t*>(gpu_ptr) + offset, n, cudaMemcpyDeviceToHost));
            memset(static_cast<uint8_t*>(staging_buf_) + n, 0, padded - n);
            direct_io(fd, staging_buf_, padded, offset, io_alignment_, true);
        } else {
            direct_io(fd, staging_buf_, padded, offset, io_alignment_, false);
            CUDA_ERROR_CHECK(cudaMemcpy(static_cast<uint8_t*>(gpu_ptr) + offset, staging_buf_, n, cudaMemcpyHostToDevice));
        }
        offset += n;
    }
}

void DiskBackend::offload(void* gpu_ptr, size_t size, DiskBackupSlot& slot) {
    SIMPLE_CHECK(configured_, "direct disk backend is not configured");
    SIMPLE_CHECK(owns_process_resources_(),
                 "direct disk backup: inherited pre-fork disk backend cannot be used in child process");
    SIMPLE_CHECK(!slot.populated && slot.fd < 0, "direct disk backup: disk backup slot already populated");
    size_t padded = round_up(size, io_alignment_);
    SIMPLE_CHECK(padded <= static_cast<size_t>(std::numeric_limits<off_t>::max()),
                 "direct disk backup: file size overflow");

    int fd = create_unlinked_temp_file(dir_, ".tms_slot_", O_DIRECT | O_CLOEXEC, "open O_DIRECT slot");
    SIMPLE_CHECK(::ftruncate(fd, static_cast<off_t>(padded)) == 0,
                 (std::string("direct disk backup: ftruncate padded file: ") + strerror(errno)).c_str());
    stream_(fd, gpu_ptr, size, true);

    slot.fd = fd;
    slot.logical_bytes = size;
    slot.padded_bytes = padded;
    slot.populated = true;
}

void DiskBackend::onload(void* gpu_ptr, size_t size, DiskBackupSlot& slot) {
    SIMPLE_CHECK(configured_ && owns_process_resources_() && slot.populated &&
                 slot.fd >= 0 && slot.logical_bytes == size,
                 "direct disk backup: missing/mismatched disk backup");
    stream_(slot.fd, gpu_ptr, size, false);
}
#endif  // TMS_DIRECT_DISK_IO

void DiskBackend::release(DiskBackupSlot& slot) {
    if (slot.fd >= 0) {
        (void)::close(slot.fd);
        slot.fd = -1;
    }
    slot.logical_bytes = 0;
    slot.padded_bytes = 0;
    slot.populated = false;
}
