#include "disk_backend.h"
#include "macro.h"
#include "utils.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#if defined(__linux__)
#include <sys/vfs.h>
#endif
#if defined(USE_CUDA) && defined(__linux__)
#include <sys/mman.h>
#endif

namespace {
#if defined(__linux__) && (defined(USE_CUDA) || defined(TMS_TEST_DIRECT_IO_HELPERS))
#ifndef AT_EMPTY_PATH
#define AT_EMPTY_PATH 0x1000
#endif
#ifndef SYS_statx
#if defined(__x86_64__)
#define SYS_statx 332
#elif defined(__aarch64__)
#define SYS_statx 291
#endif
#endif

constexpr uint32_t kTmsStatxDioAlign = 0x00002000U;

struct TmsStatxTimestamp {
    int64_t tv_sec;
    uint32_t tv_nsec;
    int32_t __reserved;
};

struct TmsStatx {
    uint32_t stx_mask;
    uint32_t stx_blksize;
    uint64_t stx_attributes;
    uint32_t stx_nlink;
    uint32_t stx_uid;
    uint32_t stx_gid;
    uint16_t stx_mode;
    uint16_t __spare0[1];
    uint64_t stx_ino;
    uint64_t stx_size;
    uint64_t stx_blocks;
    uint64_t stx_attributes_mask;
    TmsStatxTimestamp stx_atime;
    TmsStatxTimestamp stx_btime;
    TmsStatxTimestamp stx_ctime;
    TmsStatxTimestamp stx_mtime;
    uint32_t stx_rdev_major;
    uint32_t stx_rdev_minor;
    uint32_t stx_dev_major;
    uint32_t stx_dev_minor;
    uint64_t stx_mnt_id;
    uint32_t stx_dio_mem_align;
    uint32_t stx_dio_offset_align;
    uint64_t stx_subvol;
    uint32_t stx_atomic_write_unit_min;
    uint32_t stx_atomic_write_unit_max;
    uint32_t stx_atomic_write_segments_max;
    uint32_t __spare1[1];
    uint64_t __spare3[9];
};

static_assert(sizeof(TmsStatx) == 0x100, "TmsStatx size mismatch");
static_assert(offsetof(TmsStatx, stx_dio_mem_align) == 0x98, "stx_dio_mem_align offset mismatch");
static_assert(offsetof(TmsStatx, stx_dio_offset_align) == 0x9c, "stx_dio_offset_align offset mismatch");

bool query_fd_dioalign(int fd, uint32_t& out_mask, uint32_t& out_mem_align, uint32_t& out_offset_align) {
#if defined(SYS_statx)
    TmsStatx sx = {};
    if (syscall(SYS_statx, fd, "", AT_EMPTY_PATH, kTmsStatxDioAlign, &sx) != 0) {
        return false;
    }
    out_mask = sx.stx_mask;
    out_mem_align = sx.stx_dio_mem_align;
    out_offset_align = sx.stx_dio_offset_align;
    return true;
#else
    (void)fd;
    (void)out_mask;
    (void)out_mem_align;
    (void)out_offset_align;
    errno = ENOSYS;
    return false;
#endif
}
#endif

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error("direct disk backup: " + message);
}

void system_check(bool ok, const char* operation) {
    if (!ok) throw std::runtime_error(std::string("direct disk backup: ") + operation + ": " + strerror(errno));
}

int create_unlinked_temp_file(const std::string& dir, const char* prefix, int open_flags,
                              const char* op_name) {
    std::string tmpl = dir + "/" + prefix + "XXXXXX";
    int fd = ::mkostemp(tmpl.data(), open_flags);
    system_check(fd >= 0, op_name);
    if (::unlink(tmpl.c_str()) != 0) {
        int saved_errno = errno;
        (void)::close(fd);
        errno = saved_errno;
        system_check(false, "unlink anonymous disk backup file");
    }
    return fd;
}

#if (defined(USE_CUDA) && defined(__linux__)) || defined(TMS_TEST_DIRECT_IO_HELPERS)
size_t round_up(size_t n, size_t a) {
    require(a && n <= std::numeric_limits<size_t>::max() - (a - 1), "size/alignment overflow");
    return (n + a - 1) / a * a;
}

void direct_io(int fd, void* buf, size_t n, size_t offset, size_t alignment,
               size_t mem_alignment, bool write) {
    require(alignment && mem_alignment && n % alignment == 0 && offset % alignment == 0 &&
            reinterpret_cast<uintptr_t>(buf) % mem_alignment == 0,
            "unaligned direct I/O request; refusing buffered fallback");
    size_t done = 0;
    while (done < n) {
        ssize_t result = write
            ? pwrite(fd, static_cast<uint8_t*>(buf) + done, n - done, offset + done)
            : pread(fd, static_cast<uint8_t*>(buf) + done, n - done, offset + done);
        if (result < 0 && errno == EINTR) continue;
        system_check(result >= 0, write ? "O_DIRECT pwrite" : "O_DIRECT pread");
        require(result > 0, write ? "zero-length write" : "unexpected EOF");
        done += static_cast<size_t>(result);
        require(done == n || (done % alignment == 0 && done % mem_alignment == 0),
                "unaligned short direct I/O; refusing buffered fallback");
    }
}
#endif

#if !defined(USE_CUDA) || !defined(__linux__)
#ifndef TMPFS_MAGIC
#define TMPFS_MAGIC 0x01021994
#endif
#ifndef RAMFS_MAGIC
#define RAMFS_MAGIC 0x858458f6
#endif

void pwrite_all(int fd, const void* buf, size_t n, off_t offset) {
    size_t done = 0;
    while (done < n) {
        ssize_t w = pwrite(fd, static_cast<const uint8_t*>(buf) + done, n - done, offset + static_cast<off_t>(done));
        if (w < 0) {
            if (errno == EINTR) continue;
            system_check(false, "pwrite to disk backup file");
        }
        require(w > 0, "pwrite to disk backup file returned 0");
        done += static_cast<size_t>(w);
    }
}

void pread_all(int fd, void* buf, size_t n, off_t offset) {
    size_t done = 0;
    while (done < n) {
        ssize_t r = pread(fd, static_cast<uint8_t*>(buf) + done, n - done, offset + static_cast<off_t>(done));
        if (r < 0) {
            if (errno == EINTR) continue;
            system_check(false, "pread from disk backup file");
        }
        require(r > 0, "pread from disk backup file returned 0 (unexpected EOF)");
        done += static_cast<size_t>(r);
    }
}

void drop_page_cache(int fd, size_t size, bool sync) {
    if (sync) {
        (void)fsync(fd);
    }
#if defined(__linux__)
    (void)posix_fadvise(fd, 0, static_cast<off_t>(size), POSIX_FADV_DONTNEED);
#else
    (void)fd;
    (void)size;
#endif
}
#endif

std::string json_string(const std::string& value) {
    std::string out = "\"";
    static constexpr char kHex[] = "0123456789abcdef";
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += static_cast<char>(c);
        } else if (c < 0x20) {
            out += "\\u00";
            out += kHex[c >> 4];
            out += kHex[c & 15];
        } else {
            out += static_cast<char>(c);
        }
    }
    return out + '"';
}

#if defined(USE_CUDA) && defined(__linux__)
void reject_tmpfs_before_mkdir(const std::string& dir) {
    std::error_code ec;
    std::filesystem::path probe = std::filesystem::absolute(dir, ec);
    while (!ec && !probe.empty() && !std::filesystem::exists(probe, ec)) {
        std::filesystem::path parent = probe.parent_path();
        if (parent == probe) break;
        probe = std::move(parent);
    }
    if (!ec && std::filesystem::exists(probe, ec)) {
        struct statfs fs{};
        if (statfs(probe.c_str(), &fs) == 0) {
            require(fs.f_type != 0x01021994 && fs.f_type != 0x858458f6,
                    "tmpfs/ramfs cannot back disk offload");
        }
    }
}
#endif
}  // namespace

std::string compute_disk_backup_dir_from_env() {
    const char* dir = std::getenv("TMS_DISK_BACKUP_DIR");
    return (dir && dir[0] != '\0') ? std::string(dir) : std::string();
}

size_t compute_disk_chunk_bytes_from_env() {
    const char* value = std::getenv("TMS_DISK_BACKUP_CHUNK_MB");
    if (!value) return 256ull * 1024 * 1024;
    char* end = nullptr;
    errno = 0;
    unsigned long long mb = std::strtoull(value, &end, 10);
    require(errno == 0 && end != value && *end == '\0' && value[0] != '-' && mb > 0 &&
            mb <= std::numeric_limits<size_t>::max() / (1024 * 1024), "invalid TMS_DISK_BACKUP_CHUNK_MB");
    return mb * 1024 * 1024;
}

DiskBackend::DiskBackend(std::string dir, size_t chunk_bytes)
    : dir_(std::move(dir)), chunk_bytes_(chunk_bytes) {}

bool DiskBackend::owns_process_resources_() const noexcept {
    return owner_pid_ != 0 && ::getpid() == owner_pid_;
}

bool DiskBackend::matches_configured_dir_(const std::string& dir) const noexcept {
    std::error_code ec;
    std::filesystem::path normalized = std::filesystem::canonical(dir, ec);
    return !ec && normalized.string() == dir_;
}

DiskBackend::~DiskBackend() {
#if defined(USE_CUDA) && defined(__linux__)
    if (owns_process_resources_() && mapping_base_ != nullptr) {
        if (staging_buf_ != nullptr) cudaHostUnregister(staging_buf_);
        munmap(mapping_base_, mapping_bytes_);
    }
#endif
    owner_pid_ = 0;
    staging_buf_ = nullptr;
    mapping_base_ = nullptr;
    mapping_bytes_ = 0;
}

void DiskBackend::release(DiskBackupSlot& slot) {
    if (slot.fd >= 0) {
        (void)::close(slot.fd);
        slot.fd = -1;
    }
    if (slot.populated) {
        SIMPLE_CHECK(
            active_slots_ > 0 && active_padded_bytes_ >= slot.padded_bytes,
            "disk backup active counter underflow");
        active_padded_bytes_ -= slot.padded_bytes;
        --active_slots_;
    }
    slot.logical_bytes = 0;
    slot.padded_bytes = 0;
    slot.populated = false;
}

void DiskBackend::set_dir(const std::string& dir) {
    require(!dir.empty(), "disk backup directory must be nonempty");
    if (configured_) {
        require(matches_configured_dir_(dir), "placement is immutable after configuration");
        return;
    }
    std::error_code ec;
    std::filesystem::path probe = std::filesystem::absolute(dir, ec);
    require(!ec, "disk backup directory must be a valid path");
    std::filesystem::file_status st = std::filesystem::symlink_status(probe, ec);
    while (ec == std::errc::no_such_file_or_directory) {
        std::filesystem::path parent = probe.parent_path();
        if (parent.empty() || parent == probe) break;
        probe = std::move(parent);
        ec.clear();
        st = std::filesystem::symlink_status(probe, ec);
    }
    require(!ec && std::filesystem::exists(st) && std::filesystem::is_directory(probe, ec) && !ec,
            "disk backup directory must be a directory");
    dir_ = dir;
#if !defined(USE_CUDA) || !defined(__linux__)
    checked_fs_ = false;
#endif
}

#if defined(USE_CUDA) && defined(__linux__)
void DiskBackend::require_configured() {
    try {
        if (!configured_) {
            require(!dir_.empty(),
                    "configure disk backup first: call set_disk_backup_dir(path) or set TMS_DISK_BACKUP_DIR");
            configure_(dir_);
        }
    } catch (const std::exception& e) {
        SIMPLE_CHECK(false, e.what());
    }
}

void DiskBackend::check_fd_(int fd) {
    int flags = fcntl(fd, F_GETFL);
    int descriptor_flags = fcntl(fd, F_GETFD);
    system_check(flags >= 0 && descriptor_flags >= 0, "fcntl");
    require((flags & O_DIRECT) && (descriptor_flags & FD_CLOEXEC), "O_DIRECT/FD_CLOEXEC missing");
    uint32_t stx_mask = 0;
    uint32_t dio_mem_align = 0;
    uint32_t dio_offset_align = 0;
    // Call SYS_statx directly to avoid a GLIBC_2.28 statx symbol dependency in manylinux2014 wheels.
    system_check(query_fd_dioalign(fd, stx_mask, dio_mem_align, dio_offset_align),
                 "statx STATX_DIOALIGN (required)");
    require((stx_mask & kTmsStatxDioAlign) && dio_mem_align && dio_offset_align,
            "filesystem does not report supported STATX_DIOALIGN; no fallback configured");
    if (mem_alignment_) {
        require(mem_alignment_ == dio_mem_align && io_alignment_ == dio_offset_align,
                "direct alignment changed between files");
    } else {
        mem_alignment_ = dio_mem_align;
        io_alignment_ = dio_offset_align;
    }
    last_fd_flags_ = flags;
    last_fd_descriptor_flags_ = descriptor_flags;
}

void DiskBackend::ensure_staging_buf_() {
    require(owns_process_resources_(), "inherited pre-fork disk backend cannot allocate staging buffer in child");
    if (mapping_base_ != nullptr && staging_buf_ != nullptr) return;
    long page = sysconf(_SC_PAGESIZE);
    require(page > 0, "cannot query page size");
    page_bytes_ = static_cast<size_t>(page);
    size_t alignment = std::lcm(page_bytes_, mem_alignment_);
    require(chunk_bytes_ > 0 && chunk_bytes_ <= std::numeric_limits<size_t>::max() - alignment,
            "staging size overflow");
    require(chunk_bytes_ % page_bytes_ == 0 && chunk_bytes_ % io_alignment_ == 0 &&
            chunk_bytes_ % mem_alignment_ == 0, "staging chunk must satisfy page and direct I/O alignments");
    mapping_bytes_ = round_up(chunk_bytes_ + alignment, page_bytes_);
    mapping_base_ = mmap(nullptr, mapping_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mapping_base_ == MAP_FAILED) { mapping_base_ = nullptr; system_check(false, "anonymous mmap staging"); }
    void* aligned = reinterpret_cast<void*>(round_up(reinterpret_cast<uintptr_t>(mapping_base_), alignment));
    try {
        // Prevent concurrent fork() from marking O_DIRECT staging pages copy-on-write.
        system_check(madvise(mapping_base_, mapping_bytes_, MADV_DONTFORK) == 0,
                     "madvise MADV_DONTFORK staging");
#ifdef MADV_NOHUGEPAGE
        // Avoid THP collapse migration PTEs across the staging range on 64 KB-page systems.
        if (madvise(aligned, chunk_bytes_, MADV_NOHUGEPAGE) != 0) {}
#endif
        memset(aligned, 0, chunk_bytes_);
        if (mlock(aligned, chunk_bytes_) != 0) {}
        cudaError_t result = cudaHostRegister(aligned, chunk_bytes_, cudaHostRegisterPortable);
        require(result == cudaSuccess, std::string("cudaHostRegister: ") + cudaGetErrorString(result));
        staging_buf_ = aligned;
    } catch (...) {
        if (staging_buf_) cudaHostUnregister(staging_buf_);
        staging_buf_ = nullptr;
        munmap(mapping_base_, mapping_bytes_);
        mapping_base_ = nullptr;
        mapping_bytes_ = 0;
        throw;
    }
}

void DiskBackend::configure_(const std::string& dir) {
    require(!dir.empty(), "disk backup directory must be nonempty");
    if (configured_) {
        require(matches_configured_dir_(dir), "conflicting process-global placement");
        return;
    }
    const size_t prev_chunk_bytes = chunk_bytes_;
    const size_t resolved_chunk_bytes = chunk_bytes_ ? chunk_bytes_ : compute_disk_chunk_bytes_from_env();
    reject_tmpfs_before_mkdir(dir);
    std::filesystem::create_directories(dir);
    std::string normalized = std::filesystem::canonical(dir).string();
    struct stat path_st{};
    system_check(::lstat(normalized.c_str(), &path_st) == 0, "stat disk backup directory");
    require(S_ISDIR(path_st.st_mode), "disk backup directory must be a directory");
    struct statfs fs{};
    system_check(statfs(normalized.c_str(), &fs) == 0, "statfs");
    require(fs.f_type != 0x01021994 && fs.f_type != 0x858458f6, "tmpfs/ramfs cannot back disk offload");

    std::string prev_dir = dir_;
    const pid_t self_pid = ::getpid();
    int probe_fd = -1;
    try {
        dir_ = std::move(normalized);
        owner_pid_ = self_pid;
        chunk_bytes_ = resolved_chunk_bytes;

        probe_fd = create_unlinked_temp_file(dir_, ".tms_probe_", O_DIRECT | O_CLOEXEC, "open O_DIRECT probe");
        check_fd_(probe_fd);
        ensure_staging_buf_();

        // Probe both directions through the actual registered staging buffer.
        size_t n = std::lcm(mem_alignment_, io_alignment_);
        require(n <= chunk_bytes_, "alignment exceeds staging size");
        memset(staging_buf_, 0xa5, n);
        direct_io(probe_fd, staging_buf_, n, 0, io_alignment_, mem_alignment_, true);
        memset(staging_buf_, 0, n);
        direct_io(probe_fd, staging_buf_, n, 0, io_alignment_, mem_alignment_, false);
        for (size_t i = 0; i < n; ++i) {
            require(static_cast<uint8_t*>(staging_buf_)[i] == 0xa5, "direct probe data mismatch");
        }
        int close_rc = ::close(probe_fd);
        probe_fd = -1;
        system_check(close_rc == 0, "close direct probe");
        configured_ = true;
    } catch (...) {
        if (probe_fd >= 0) {
            (void)::close(probe_fd);
        }
        if (mapping_base_ != nullptr) {
            if (staging_buf_ != nullptr) cudaHostUnregister(staging_buf_);
            munmap(mapping_base_, mapping_bytes_);
        }
        staging_buf_ = mapping_base_ = nullptr;
        mapping_bytes_ = 0;
        page_bytes_ = 0;
        mem_alignment_ = io_alignment_ = 0;
        owner_pid_ = 0;
        dir_ = std::move(prev_dir);
        chunk_bytes_ = prev_chunk_bytes;
        throw;
    }
}

void DiskBackend::stream_(int fd, void* gpu_ptr, size_t size, bool to_disk) {
    for (size_t offset = 0; offset < size;) {
        size_t n = std::min(chunk_bytes_, size - offset);
        size_t padded = round_up(n, io_alignment_);
        if (to_disk) {
            CUDA_ERROR_CHECK(cudaMemcpy(staging_buf_, static_cast<uint8_t*>(gpu_ptr) + offset, n, cudaMemcpyDeviceToHost));
            memset(static_cast<uint8_t*>(staging_buf_) + n, 0, padded - n);
            direct_io(fd, staging_buf_, padded, offset, io_alignment_, mem_alignment_, true);
            logical_write_bytes_ += n; padded_write_bytes_ += padded;
        } else {
            direct_io(fd, staging_buf_, padded, offset, io_alignment_, mem_alignment_, false);
            CUDA_ERROR_CHECK(cudaMemcpy(static_cast<uint8_t*>(gpu_ptr) + offset, staging_buf_, n, cudaMemcpyHostToDevice));
            logical_read_bytes_ += n; padded_read_bytes_ += padded;
        }
        offset += n;
    }
}

void DiskBackend::offload(void* gpu_ptr, size_t size, DiskBackupSlot& slot) {
    try {
        require(configured_, "direct disk backend is not configured");
        require(owns_process_resources_(), "inherited pre-fork disk backend cannot be used in child process");
        require(!slot.populated && slot.fd < 0, "disk backup slot already populated");
        size_t padded = round_up(size, io_alignment_);
        require(padded <= static_cast<size_t>(std::numeric_limits<off_t>::max()), "file size overflow");

        int fd = create_unlinked_temp_file(dir_, ".tms_slot_", O_DIRECT | O_CLOEXEC, "open O_DIRECT slot");
        try {
            check_fd_(fd);
            system_check(::ftruncate(fd, static_cast<off_t>(padded)) == 0, "ftruncate padded file");
            stream_(fd, gpu_ptr, size, true);
        } catch (...) {
            (void)::close(fd);
            throw;
        }

        slot.fd = fd;
        ++active_slots_;
        active_padded_bytes_ += padded;
        slot.logical_bytes = size;
        slot.padded_bytes = padded;
        slot.populated = true;
    } catch (const std::exception& e) {
        SIMPLE_CHECK(false, e.what());
    }
}

void DiskBackend::onload(void* gpu_ptr, size_t size, DiskBackupSlot& slot) {
    try {
        require(configured_ && owns_process_resources_() && slot.populated &&
                    slot.fd >= 0 && slot.logical_bytes == size,
                "missing/mismatched disk backup");
        struct stat st{};
        system_check(::fstat(slot.fd, &st) == 0, "fstat backup");
        require(st.st_size >= 0 && static_cast<size_t>(st.st_size) == slot.padded_bytes,
                "backup padded length mismatch");
        stream_(slot.fd, gpu_ptr, size, false);
    } catch (const std::exception& e) {
        SIMPLE_CHECK(false, e.what());
    }
}

std::string DiskBackend::info() const {
    const bool has_staging = owns_process_resources_() && staging_buf_ != nullptr;
    std::ostringstream out;
    out << "{\"direct\":" << (configured_ ? "true" : "false")
        << ",\"directory\":" << json_string(dir_)
        << ",\"staging_address\":" << (has_staging ? reinterpret_cast<uintptr_t>(staging_buf_) : 0)
        << ",\"staging_bytes\":" << (has_staging ? chunk_bytes_ : 0)
        << ",\"page_bytes\":" << page_bytes_
        << ",\"memory_alignment\":" << mem_alignment_ << ",\"io_alignment\":" << io_alignment_
        << ",\"alignment_source\":\"STATX_DIOALIGN\""
        << ",\"fd_flags\":" << last_fd_flags_ << ",\"fd_descriptor_flags\":" << last_fd_descriptor_flags_
        << ",\"active_slots\":" << active_slots_ << ",\"active_padded_bytes\":" << active_padded_bytes_
        << ",\"logical_write_bytes\":" << logical_write_bytes_ << ",\"padded_write_bytes\":" << padded_write_bytes_
        << ",\"logical_read_bytes\":" << logical_read_bytes_ << ",\"padded_read_bytes\":" << padded_read_bytes_
        << ",\"readonly_skipped_write_bytes\":" << readonly_skipped_write_bytes_
        << ",\"readonly_skipped_pauses\":" << readonly_skipped_pauses_ << "}";
    return out.str();
}
#else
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
        require(staging_buf_ != nullptr, "failed to allocate pinned disk staging buffer");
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
    try {
        if (size > 0) {
#if defined(__linux__)
            int fret = ::posix_fallocate(fd, 0, static_cast<off_t>(size));
            if (fret != 0) {
                if (fret == EOPNOTSUPP || fret == ENOTSUP || fret == EINVAL) {
                    system_check(::ftruncate(fd, static_cast<off_t>(size)) == 0, "ftruncate buffered slot");
                } else {
                    errno = fret;
                    system_check(false, "posix_fallocate buffered slot");
                }
            }
#else
            system_check(::ftruncate(fd, static_cast<off_t>(size)) == 0, "ftruncate buffered slot");
#endif
        }
        return fd;
    } catch (...) {
        (void)::close(fd);
        throw;
    }
}

void DiskBackend::offload(void* gpu_ptr, size_t size, DiskBackupSlot& slot) {
    try {
        ensure_staging_buf_();
        require(!slot.populated && slot.fd < 0, "disk backup slot already populated");
        require(size <= static_cast<size_t>(std::numeric_limits<off_t>::max()), "file size overflow");
        int fd = create_slot_file_(size);
        try {
            for (size_t offset = 0; offset < size;) {
                size_t n = std::min(chunk_bytes_, size - offset);
                CUDA_ERROR_CHECK(cudaMemcpy(staging_buf_, static_cast<uint8_t*>(gpu_ptr) + offset, n, cudaMemcpyDeviceToHost));
                pwrite_all(fd, staging_buf_, n, static_cast<off_t>(offset));
                offset += n;
            }
            drop_page_cache(fd, size, /*sync=*/true);
        } catch (...) {
            (void)::close(fd);
            throw;
        }
        slot.fd = fd;
        ++active_slots_;
        active_padded_bytes_ += size;
        logical_write_bytes_ += size;
        padded_write_bytes_ += size;
        slot.logical_bytes = size;
        slot.padded_bytes = size;
        slot.populated = true;
    } catch (const std::exception& e) {
        SIMPLE_CHECK(false, e.what());
    }
}

void DiskBackend::onload(void* gpu_ptr, size_t size, DiskBackupSlot& slot) {
    try {
        ensure_staging_buf_();
        require(slot.populated && slot.fd >= 0 && slot.logical_bytes == size,
                "missing/mismatched disk backup");
        for (size_t offset = 0; offset < size;) {
            size_t n = std::min(chunk_bytes_, size - offset);
            pread_all(slot.fd, staging_buf_, n, static_cast<off_t>(offset));
            CUDA_ERROR_CHECK(cudaMemcpy(static_cast<uint8_t*>(gpu_ptr) + offset, staging_buf_, n, cudaMemcpyHostToDevice));
            offset += n;
        }
        drop_page_cache(slot.fd, size, /*sync=*/false);
        logical_read_bytes_ += size;
        padded_read_bytes_ += size;
    } catch (const std::exception& e) {
        SIMPLE_CHECK(false, e.what());
    }
}

std::string DiskBackend::info() const {
    const bool has_staging = staging_buf_ != nullptr;
    std::ostringstream out;
    out << "{\"direct\":false"
        << ",\"directory\":" << json_string(effective_dir_())
        << ",\"staging_address\":" << (has_staging ? reinterpret_cast<uintptr_t>(staging_buf_) : 0)
        << ",\"staging_bytes\":" << (has_staging ? chunk_bytes_ : 0)
        << ",\"page_bytes\":0"
        << ",\"memory_alignment\":0,\"io_alignment\":0"
        << ",\"alignment_source\":\"buffered\""
        << ",\"fd_flags\":0,\"fd_descriptor_flags\":0"
        << ",\"active_slots\":" << active_slots_ << ",\"active_padded_bytes\":" << active_padded_bytes_
        << ",\"logical_write_bytes\":" << logical_write_bytes_ << ",\"padded_write_bytes\":" << padded_write_bytes_
        << ",\"logical_read_bytes\":" << logical_read_bytes_ << ",\"padded_read_bytes\":" << padded_read_bytes_
        << ",\"readonly_skipped_write_bytes\":" << readonly_skipped_write_bytes_
        << ",\"readonly_skipped_pauses\":" << readonly_skipped_pauses_ << "}";
    return out.str();
}
#endif
