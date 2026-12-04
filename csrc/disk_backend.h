#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

// Linux CUDA uses strict O_DIRECT offload (zero page cache). Other platforms
// (ROCm, MUSA, MLU) keep buffered pread/pwrite where O_DIRECT + host-register is unvalidated.
#if defined(USE_CUDA) && defined(__linux__)
#define TMS_DIRECT_DISK_IO 1
#else
#define TMS_DIRECT_DISK_IO 0
#endif

#if TMS_DIRECT_DISK_IO
#include <sys/types.h>
#endif

#ifndef TMS_HIDDEN
#if defined(__GNUC__) || defined(__clang__)
#define TMS_HIDDEN __attribute__((visibility("hidden")))
#else
#define TMS_HIDDEN
#endif
#endif

struct DiskBackupSlot {
    int fd = -1;
    size_t logical_bytes = 0;
    size_t padded_bytes = 0;
    bool populated = false;
};

// Synchronous disk offload through one pinned staging buffer (O_DIRECT on Linux CUDA, buffered elsewhere).
// All methods are serialized by the allocator metadata mutex.
class TMS_HIDDEN DiskBackend {
public:
    DiskBackend(std::string dir, size_t chunk_bytes);
    ~DiskBackend();
    DiskBackend(const DiskBackend&) = delete;
    DiskBackend& operator=(const DiskBackend&) = delete;

    void set_dir(const std::string& dir);
    void require_configured();
    bool is_configured() const;
    void offload(void* gpu_ptr, size_t size, DiskBackupSlot& slot);
    void onload(void* gpu_ptr, size_t size, DiskBackupSlot& slot);
    void release(DiskBackupSlot& slot);

private:
#if TMS_DIRECT_DISK_IO
    bool matches_configured_dir_(const std::string& dir) const noexcept;
    bool owns_process_resources_() const noexcept;
    void ensure_staging_buf_();
    void configure_(const std::string& dir);
    void stream_(int fd, void* gpu_ptr, size_t size, bool to_disk);

    pid_t owner_pid_ = 0;
    size_t io_alignment_ = 0;
    bool configured_ = false;
#else  // !TMS_DIRECT_DISK_IO (buffered backend: ROCm, MUSA, MLU)
    void ensure_staging_buf_();
    std::string effective_dir_() const;
    void warn_once_if_not_real_disk_();
    int create_slot_file_(size_t size);
    bool checked_fs_ = false;
#endif  // TMS_DIRECT_DISK_IO

    std::string dir_;
    size_t chunk_bytes_;
    void* staging_buf_ = nullptr;
};

TMS_HIDDEN std::string compute_disk_backup_dir_from_env();
TMS_HIDDEN size_t compute_disk_chunk_bytes_from_env();
