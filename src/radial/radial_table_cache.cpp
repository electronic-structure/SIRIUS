/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file radial_table_cache.cpp
 *
 *  \brief Tables of radial integrals shared by all simulation contexts of a process.
 */

#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <unistd.h>
#include "radial_table_cache.hpp"

namespace sirius {

/// Values and spline coefficients of all functions of one table.
struct Radial_table_cache::Entry
{
    std::mutex mutex;
    std::vector<double> data;
};

namespace {

struct storage_t
{
    std::mutex mutex;
    std::atomic<bool> enabled{false};
    std::string directory;
    std::map<std::string, std::shared_ptr<Radial_table_cache::Entry>> entries;
    std::atomic<int> num_memory{0};
    std::atomic<int> num_disk{0};
    std::atomic<int> num_computed{0};
};

storage_t&
storage()
{
    static storage_t s;
    return s;
}

uint64_t
mix(uint64_t x__)
{
    x__ ^= x__ >> 30;
    x__ *= 0xbf58476d1ce4e5b9ULL;
    x__ ^= x__ >> 27;
    x__ *= 0x94d049bb133111ebULL;
    x__ ^= x__ >> 31;
    return x__;
}

/* file: magic word, number of doubles, data, sum of the data as a simple guard against damaged files */
uint64_t const magic{0x5349525249555331ULL};

uint64_t
guard(std::vector<double> const& data__)
{
    uint64_t h{magic};
    for (auto x : data__) {
        uint64_t w;
        std::memcpy(&w, &x, sizeof(w));
        h = mix(h ^ w);
    }
    return h;
}

bool
read_table(std::string const& fname__, size_t size__, std::vector<double>& data__)
{
    std::ifstream in(fname__, std::ios::binary);
    uint64_t head[2];
    if (!in || !in.read(reinterpret_cast<char*>(head), sizeof(head)) || head[0] != magic || head[1] != size__) {
        return false;
    }
    std::vector<double> data(size__);
    uint64_t h{0};
    if (!in.read(reinterpret_cast<char*>(data.data()), size__ * sizeof(double)) ||
        !in.read(reinterpret_cast<char*>(&h), sizeof(h)) || h != guard(data)) {
        return false;
    }
    data__ = std::move(data);
    return true;
}

void
write_table(std::string const& fname__, std::vector<double> const& data__)
{
    /* several processes can write the same table: write to a private file and rename */
    auto tmp = fname__ + "." + std::to_string(getpid());
    std::error_code ec;
    {
        std::ofstream out(tmp, std::ios::binary);
        uint64_t head[] = {magic, data__.size()};
        auto h          = guard(data__);
        out.write(reinterpret_cast<char const*>(head), sizeof(head));
        out.write(reinterpret_cast<char const*>(data__.data()), data__.size() * sizeof(double));
        out.write(reinterpret_cast<char const*>(&h), sizeof(h));
        out.close();
        if (!out) {
            /* no space left or no permission: go on without the file */
            std::filesystem::remove(tmp, ec);
            return;
        }
    }
    std::filesystem::rename(tmp, fname__, ec);
}

} // namespace

void
Radial_table_key::add_word(uint64_t w__)
{
    h_[0] = mix(h_[0] ^ w__) + 0x9e3779b97f4a7c15ULL;
    h_[1] = mix(h_[1] + w__ * 0xff51afd7ed558ccdULL) ^ (h_[1] << 7);
}

Radial_table_key::Radial_table_key(std::string name__)
    : name_(name__)
{
}

Radial_table_key&
Radial_table_key::add(double const* data__, int n__)
{
    add(n__);
    for (int i = 0; i < n__; i++) {
        uint64_t w;
        std::memcpy(&w, &data__[i], sizeof(w));
        add_word(w);
    }
    return *this;
}

Radial_table_key&
Radial_table_key::add(int i__)
{
    add_word(static_cast<uint64_t>(static_cast<int64_t>(i__)));
    return *this;
}

Radial_table_key&
Radial_table_key::add(Radial_grid<double> const& grid__)
{
    add(grid__.num_points());
    for (int i = 0; i < grid__.num_points(); i++) {
        add(grid__[i]);
    }
    return *this;
}

Radial_table_key&
Radial_table_key::add(Spline<double> const& f__)
{
    add(static_cast<Radial_grid<double> const&>(f__));
    for (int i = 0; i < f__.num_points(); i++) {
        add(f__(i));
    }
    return *this;
}

std::string
Radial_table_key::str() const
{
    char buf[40];
    std::snprintf(buf, sizeof(buf), "%016llx%016llx", static_cast<unsigned long long>(h_[0]),
                  static_cast<unsigned long long>(h_[1]));
    return name_ + "-" + buf;
}

void
Radial_table_cache::enable(std::string const& directory__)
{
    auto& s = storage();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (!directory__.empty()) {
        std::filesystem::create_directories(directory__);
    }
    s.directory = directory__;
    s.enabled   = true;
}

void
Radial_table_cache::disable()
{
    auto& s = storage();
    std::lock_guard<std::mutex> lock(s.mutex);
    s.enabled = false;
    s.entries.clear();
}

bool
Radial_table_cache::enabled()
{
    return storage().enabled;
}

std::array<int, 3>
Radial_table_cache::counters()
{
    auto& s = storage();
    return {s.num_memory, s.num_disk, s.num_computed};
}

Radial_table_access::Radial_table_access(mpi::Communicator const& comm__, Radial_table_key const& key__,
                                         std::vector<Spline<double>*> tables__)
    : tables_(tables__)
{
    auto& s = storage();
    if (!s.enabled || comm__.size() != 1 || tables_.empty()) {
        return;
    }
    key_ = key__.str();
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        auto& e = s.entries[key_];
        if (!e) {
            e = std::make_shared<Radial_table_cache::Entry>();
        }
        entry_ = e;
    }
    entry_->mutex.lock();
    locked_ = true;
}

Radial_table_access::~Radial_table_access()
{
    unlock();
}

void
Radial_table_access::unlock()
{
    if (locked_) {
        locked_ = false;
        entry_->mutex.unlock();
    }
}

bool
Radial_table_access::load()
{
    if (!entry_) {
        return false;
    }
    auto& s = storage();
    size_t size{0};
    for (auto t : tables_) {
        size += t->coeffs().size();
    }
    if (entry_->data.empty()) {
        std::string dir;
        {
            std::lock_guard<std::mutex> lock(s.mutex);
            dir = s.directory;
        }
        if (dir.empty() || !read_table(dir + "/" + key_ + ".bin", size, entry_->data)) {
            return false;
        }
        s.num_disk++;
    } else {
        s.num_memory++;
    }
    if (entry_->data.size() != size) {
        RTE_THROW("wrong size of the shared table " + key_);
    }
    /* the table never changes after it was stored */
    unlock();
    auto src = entry_->data.data();
    for (auto t : tables_) {
        auto n = t->coeffs().size();
        std::copy(src, src + n, const_cast<double*>(&t->coeffs()(0, 0)));
        src += n;
    }
    return true;
}

void
Radial_table_access::store()
{
    if (!entry_) {
        return;
    }
    auto& s = storage();
    std::vector<double> data;
    for (auto t : tables_) {
        auto p = &t->coeffs()(0, 0);
        data.insert(data.end(), p, p + t->coeffs().size());
    }
    entry_->data = std::move(data);
    unlock();
    s.num_computed++;
    std::string dir;
    {
        std::lock_guard<std::mutex> lock(s.mutex);
        dir = s.directory;
    }
    if (!dir.empty()) {
        write_table(dir + "/" + key_ + ".bin", entry_->data);
    }
}

} // namespace sirius
