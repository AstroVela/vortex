// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits.h>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>
#include <vector>

#include "inc/Helper/DiskIO.h"

namespace vortex_spfresh {

// One descriptor pins the posting file of the handle's immutable generation.
class PostingFileIO : public SPTAG::Helper::DiskIO {
public:
    PostingFileIO() = default;
    PostingFileIO(const PostingFileIO &) = delete;
    PostingFileIO &operator=(const PostingFileIO &) = delete;

    ~PostingFileIO() override {
        ShutDown();
    }

    bool Initialize(const char *path, int mode, uint64_t = 1 << 20, uint32_t = 2, uint32_t = 2, uint16_t = 4)
        override {
        ShutDown();
        if (mode != (std::ios::binary | std::ios::in)) {
            return false;
        }
        const int fd = ::open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW);
        if (fd < 0) {
            return false;
        }
        struct stat info {};
        if (::fstat(fd, &info) != 0 || !S_ISREG(info.st_mode) || info.st_size <= 0) {
            ::close(fd);
            return false;
        }
        fd_ = fd;
        size_ = static_cast<uint64_t>(info.st_size);
        return true;
    }

    uint64_t ReadBinary(uint64_t size, char *buffer, uint64_t offset = UINT64_MAX) final {
        check_range(offset, size, buffer);
        uint64_t done = 0;
        while (done < size) {
            // Stay below Linux's per-syscall byte limit even for an oversized single range.
            const size_t length = std::min<uint64_t>(size - done, 1ULL << 30);
            const iovec part{buffer + done, length};
            read_exact(offset + done, &part, 1, length);
            done += length;
        }
        return done;
    }

    bool BatchReadFile(SPTAG::Helper::AsyncReadRequest *requests, uint32_t count) override {
        struct stat info {};
        if (fd_ < 0 || ::fstat(fd_, &info) != 0 || info.st_size < 0 ||
            static_cast<uint64_t>(info.st_size) != size_) {
            throw std::runtime_error("Posting file size changed or reader is closed");
        }
        if (count && !requests) {
            throw std::runtime_error("Missing posting requests");
        }
        std::vector<const SPTAG::Helper::AsyncReadRequest *> ordered;
        ordered.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            const auto &r = requests[i];
            check_range(r.m_offset, r.m_readSize, r.m_buffer);
            if (r.m_readSize) {
                ordered.push_back(&r);
            }
        }
        std::sort(ordered.begin(), ordered.end(), [](auto a, auto b) { return a->m_offset < b->m_offset; });

        // Each byte of a merged range goes directly to one of its final destinations.
        // Only the already-read prefixes of overlapping requests need a copy.
        constexpr uint64_t max_merged_bytes = 1 << 20;
        std::vector<iovec> parts;
        for (size_t first = 0; first < ordered.size();) {
            const uint64_t start = ordered[first]->m_offset;
            uint64_t end = start;
            size_t next = first;
            bool overlaps = false;
            parts.clear();
            for (; next < ordered.size(); ++next) {
                const auto &r = *ordered[next];
                const uint64_t request_end = r.m_offset + r.m_readSize;
                if (r.m_offset > end || (next != first && std::max(end, request_end) - start > max_merged_bytes) ||
                    (request_end > end && parts.size() == IOV_MAX)) {
                    break;
                }
                overlaps |= r.m_offset < end;
                if (request_end > end) {
                    parts.push_back({r.m_buffer + (end - r.m_offset), static_cast<size_t>(request_end - end)});
                    end = request_end;
                }
            }
            if (parts.size() == 1) {
                ReadBinary(end - start, static_cast<char *>(parts.front().iov_base), start);
            } else {
                read_exact(start, parts.data(), static_cast<int>(parts.size()), end - start);
            }
            if (overlaps) {
                copy_overlaps(ordered.data() + first, next - first, parts, start);
            }
            first = next;
        }
        return true;
    }

    uint64_t WriteBinary(uint64_t, const char *, uint64_t = UINT64_MAX) override {
        throw std::runtime_error("Posting files are read-only");
    }

    uint64_t ReadString(uint64_t &, std::unique_ptr<char[]> &, char = '\n', uint64_t = UINT64_MAX) override {
        throw std::runtime_error("Posting files only support binary reads");
    }

    uint64_t WriteString(const char *, uint64_t = UINT64_MAX) override {
        throw std::runtime_error("Posting files are read-only");
    }

    uint64_t TellP() override {
        throw std::runtime_error("Posting reads require an explicit offset");
    }

    void ShutDown() override {
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
            size_ = 0;
        }
    }

protected:
    // The single physical I/O hook serves both positional and vectored reads.
    virtual uint64_t read_at(uint64_t offset, const iovec *parts, int count) {
        ssize_t n;
        do {
            n = ::preadv(fd_, parts, count, static_cast<off_t>(offset));
        } while (n < 0 && errno == EINTR);
        if (n < 0) {
            throw std::system_error(errno, std::generic_category(), "Cannot read posting range");
        }
        return static_cast<uint64_t>(n);
    }

private:
    void read_exact(uint64_t offset, const iovec *parts, int count, uint64_t bytes) {
        if (read_at(offset, parts, count) != bytes) {
            throw std::runtime_error("Short read of posting range");
        }
    }

    static void copy_overlaps(const SPTAG::Helper::AsyncReadRequest *const *requests, size_t count,
                              const std::vector<iovec> &parts, uint64_t part_start) {
        // Requests are sorted by file offset. The iovecs contain consecutive, disjoint file spans.
        size_t first_part = 0;
        for (size_t i = 0; i < count; ++i) {
            const auto &r = *requests[i];
            while (part_start + parts[first_part].iov_len <= r.m_offset) {
                part_start += parts[first_part++].iov_len;
            }
            uint64_t skip = r.m_offset - part_start;
            size_t copied = 0;
            for (size_t j = first_part; copied < r.m_readSize; ++j) {
                const auto &part = parts[j];
                const size_t length = std::min<uint64_t>(r.m_readSize - copied, part.iov_len - skip);
                const auto *source = static_cast<const char *>(part.iov_base) + skip;
                if (source != r.m_buffer + copied) {
                    std::memmove(r.m_buffer + copied, source, length);
                }
                copied += length;
                skip = 0;
            }
        }
    }

    void check_range(uint64_t offset, uint64_t size, const char *buffer) const {
        if (fd_ < 0 || offset > size_ || size > size_ - offset || (size && !buffer)) {
            throw std::runtime_error("Invalid posting read range");
        }
    }

    uint64_t size_ = 0;
    int fd_ = -1;
};
} // namespace vortex_spfresh
