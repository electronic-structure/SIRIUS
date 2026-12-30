/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file memory.hpp
 *
 *  \brief Bookkeeping of a block of device memory. The memory itself is never touched.
 */

#ifndef __STACKED_GPU_MEMORY_HPP__
#define __STACKED_GPU_MEMORY_HPP__

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <set>
#include <utility>

namespace sirius::stacked::gpu {

constexpr size_t memory_alignment = 256;

inline size_t
aligned(size_t bytes__)
{
    return (bytes__ + memory_alignment - 1) / memory_alignment * memory_alignment;
}

/// Best-fit allocator which merges neighbouring free blocks.
class Arena
{
  private:
    char* base_{nullptr};
    size_t size_{0};
    size_t used_{0};
    /* offset -> size */
    std::map<size_t, size_t> free_;
    std::map<size_t, size_t> live_;
    /* (size, offset) of free blocks */
    std::set<std::pair<size_t, size_t>> by_size_;

    void
    insert_free(size_t offset__, size_t size__)
    {
        free_[offset__] = size__;
        by_size_.insert({size__, offset__});
    }

    void
    erase_free(std::map<size_t, size_t>::iterator it__)
    {
        by_size_.erase({it__->second, it__->first});
        free_.erase(it__);
    }

  public:
    Arena() = default;

    Arena(void* base__, size_t size__)
        : base_{static_cast<char*>(base__)}
        , size_{size__ / memory_alignment * memory_alignment}
    {
        if (size_) {
            insert_free(0, size_);
        }
    }

    /// Return nullptr if there is no free block of this size.
    void*
    allocate(size_t bytes__)
    {
        size_t const size = aligned(bytes__);
        auto it           = by_size_.lower_bound({size, 0});
        if (size == 0 || size < bytes__ || it == by_size_.end()) {
            return nullptr;
        }
        auto const [block, offset] = *it;
        erase_free(free_.find(offset));
        if (block > size) {
            insert_free(offset + size, block - size);
        }
        live_[offset] = size;
        used_ += size;
        return base_ + offset;
    }

    /// Return the size of the released block or 0 if the pointer is unknown.
    size_t
    deallocate(void const* ptr__)
    {
        auto it = live_.find(reinterpret_cast<uintptr_t>(ptr__) - reinterpret_cast<uintptr_t>(base_));
        if (it == live_.end()) {
            return 0;
        }
        size_t offset       = it->first;
        size_t size         = it->second;
        size_t const result = size;
        live_.erase(it);
        used_ -= size;
        auto next = free_.lower_bound(offset);
        if (next != free_.end() && next->first == offset + size) {
            size += next->second;
            auto tmp = next++;
            erase_free(tmp);
        }
        if (next != free_.begin()) {
            auto prev = std::prev(next);
            if (prev->first + prev->second == offset) {
                offset = prev->first;
                size += prev->second;
                erase_free(prev);
            }
        }
        insert_free(offset, size);
        return result;
    }

    /// True if the range is inside the block.
    bool
    contains(void const* ptr__, size_t bytes__) const
    {
        auto p = reinterpret_cast<uintptr_t>(ptr__);
        auto b = reinterpret_cast<uintptr_t>(base_);
        return p >= b && p <= b + size_ && bytes__ <= b + size_ - p;
    }

    /// True if the range is inside one live allocation.
    bool
    live(void const* ptr__, size_t bytes__) const
    {
        if (!this->contains(ptr__, bytes__)) {
            return false;
        }
        size_t const offset = static_cast<size_t>(static_cast<char const*>(ptr__) - base_);
        auto it             = live_.upper_bound(offset);
        if (it == live_.begin()) {
            return false;
        }
        --it;
        return offset + bytes__ <= it->first + it->second;
    }

    size_t
    used() const
    {
        return used_;
    }

    size_t
    available() const
    {
        return size_ - used_;
    }
};

} // namespace sirius::stacked::gpu

#endif
