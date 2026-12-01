// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors
#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <sys/stat.h>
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

    uint64_t ReadBinary(uint64_t size, char *buffer, uint64_t offset = UINT64_MAX) override {
        check_range(offset, size, buffer);
        uint64_t done = 0;
        while (done < size) {
            const size_t len = std::min<uint64_t>(size - done, std::numeric_limits<ssize_t>::max());
            const auto n = ::pread(fd_, buffer + done, len, static_cast<off_t>(offset + done));
            if (n < 0) {
                if (errno == EINTR) {
                    continue;
                }
                throw std::system_error(errno, std::generic_category(), "Cannot read posting range");
            }
            if (n == 0) {
                throw std::runtime_error("Short read of posting range");
            }
            done += static_cast<uint64_t>(n);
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

        // Sorting changes IO order only. Each request still names its own scoring buffer.
        constexpr uint64_t max_merged_bytes = 1 << 20;
        std::vector<char> scratch;
        for (size_t i = 0; i < ordered.size();) {
            const auto &first = *ordered[i];
            const uint64_t start = first.m_offset;
            uint64_t end = start + first.m_readSize;
            size_t next = i + 1;
            while (next < ordered.size() && ordered[next]->m_offset <= end) {
                const auto &r = *ordered[next];
                const uint64_t union_end = std::max(end, r.m_offset + r.m_readSize);
                if (union_end - start > max_merged_bytes) {
                    break;
                }
                end = union_end;
                ++next;
            }
            if (next == i + 1) {
                ReadBinary(first.m_readSize, first.m_buffer, start);
            } else {
                scratch.resize(static_cast<size_t>(end - start));
                ReadBinary(scratch.size(), scratch.data(), start);
                for (size_t j = i; j < next; ++j) {
                    const auto &r = *ordered[j];
                    std::memcpy(r.m_buffer, scratch.data() + (r.m_offset - start), r.m_readSize);
                }
            }
            i = next;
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

private:
    void check_range(uint64_t offset, uint64_t size, const char *buffer) const {
        if (fd_ < 0 || offset > size_ || size > size_ - offset || (size && !buffer)) {
            throw std::runtime_error("Invalid posting read range");
        }
    }

    uint64_t size_ = 0;
    int fd_ = -1;
};
} // namespace vortex_spfresh
