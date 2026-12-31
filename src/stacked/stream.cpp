/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file stream.cpp
 *
 *  \brief Endless stream of crystals through one device and a few host threads.
 */

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
#include <list>
#include <map>
#include <mutex>
#include <optional>
#include <thread>
#include <tuple>
#include <fstream>
#include <set>
#include <malloc.h>
#include <sched.h>
#include <unistd.h>
#include <gsl/gsl_errno.h>
#include "core/omp.hpp"
#include "core/power.hpp"
#include "core/profiler.hpp"
#include "stacked/stream.hpp"

namespace sirius::stacked {

namespace {

thread_local char current_id[256] = "";

/// Remember the name of the crystal in the calling thread for a report after a crash.
class In_work
{
  public:
    explicit In_work(std::string const& id__)
    {
        std::strncpy(current_id, id__.c_str(), sizeof(current_id) - 1);
    }
    ~In_work()
    {
        current_id[0] = 0;
    }
};

/// GB of host memory from /proc/self/status, 0 if it is not known.
double
process_memory(std::string const& key__)
{
    std::ifstream in("/proc/self/status");
    std::string key;
    double value{0};
    while (in >> key) {
        if (key == key__ && in >> value) {
            /* the unit is kB */
            return value * 1024e-9;
        }
        in.ignore(4096, '\n');
    }
    return 0;
}

/// Memory of the NUMA nodes to which the cores of this process belong, or of the machine.
/** On a node with several modules each program gets the memory of its own module. The memory of the GPU can be a NUMA node
 *  without cores (GH200); it is counted by sysconf(). */
size_t
host_memory()
{
    cpu_set_t cores;
    size_t kb{0};
    std::ifstream online("/sys/devices/system/node/has_cpu");
    if (online && sched_getaffinity(0, sizeof(cores), &cores) == 0) {
        /* lists like 0-3,8 */
        auto read_list = [](std::istream& in__) {
            std::vector<int> v;
            int a{0};
            while (in__ >> a) {
                int b = a;
                if (in__.peek() == '-') {
                    in__.get();
                    in__ >> b;
                }
                for (int i = a; i <= b; i++) {
                    v.push_back(i);
                }
                if (in__.peek() != ',') {
                    break;
                }
                in__.get();
            }
            return v;
        };
        for (int node : read_list(online)) {
            auto const folder = "/sys/devices/system/node/node" + std::to_string(node);
            std::ifstream list(folder + "/cpulist");
            auto const v = read_list(list);
            if (std::none_of(v.begin(), v.end(), [&](int i) { return i < CPU_SETSIZE && CPU_ISSET(i, &cores); })) {
                continue;
            }
            std::ifstream info(folder + "/meminfo");
            std::string word;
            while (info >> word) {
                if (word == "MemTotal:") {
                    size_t n{0};
                    info >> n;
                    kb += n;
                    break;
                }
            }
        }
    }
    size_t const all = static_cast<size_t>(sysconf(_SC_PHYS_PAGES)) * static_cast<size_t>(sysconf(_SC_PAGE_SIZE));
    return kb ? std::min(all, kb << 10) : all;
}

/// Memory which this process occupies at the moment.
size_t
resident_memory()
{
    std::ifstream f("/proc/self/statm");
    size_t total{0}, resident{0};
    f >> total >> resident;
    return resident * static_cast<size_t>(sysconf(_SC_PAGE_SIZE));
}

class Stream
{
  private:
    using clock_t = std::chrono::steady_clock;

    /// A crystal and its place in the queues.
    struct Item
    {
        std::unique_ptr<Crystal> crystal;
        /* occupies memory of the device */
        bool active{false};
        /* which part of the device; only for active crystals */
        int lane{0};
        /* copy of Crystal::stage(): searches do not have to touch each crystal */
        stage_t stage{stage_t::host};
        Device_memory memory;
        /* known after the setup */
        Host_memory host;
        /* memory for wave-functions on the host, which is promised to this crystal */
        size_t host_extra{0};
        /* the item belongs to a worker or to the device thread at the moment */
        bool in_work{false};
        /* it is in the open stack of its lane (and in_work) */
        bool solving{false};
        int64_t order{0};
        /* number in the order of the list */
        int64_t number{0};
        /* host work: device stage which comes after it and place in the queue; set when the item was put back */
        stage_t coming{stage_t::open};
        int64_t queue{0};
    };

    /// One thread of the device with its backend and the crystals which live there.
    struct Lane
    {
        int index{0};
        /* core of the device thread if it has one of its own */
        int core{0};
        std::unique_ptr<Backend> backend;
        /* copy after the last stage, for the other threads; it includes the work of earlier backends */
        Backend_stats stats;
        Backend_stats earlier;
        std::condition_variable cv;
        /* only with the option open_stack; uses the backend, so it must be deleted before */
        std::unique_ptr<Open_band_solver> solver;
        std::vector<Item*> solving;
        /* the device thread waits for more crystals for the density since then */
        clock_t::time_point density_since;
        bool density_waits{false};
        size_t limit{0};
        /* what active crystals store on the device, and work space which they could use */
        size_t used{0};
        size_t work{0};
        int num_active{0};
    };

    Stream_options const& options_;
    /* smaller than in the options if the device threads have their own cores */
    int num_workers_{1};
    bool cores_{false};
    cpu_set_t worker_cores_;
    std::function<bool(Job&)> next_job_;
    std::function<void(Crystal const&)> done_;
    std::function<void(Crystal const&)> dropped_;
    std::atomic<bool> const& stop_;

    /* without a device thread there is one lane which only counts memory */
    std::vector<std::unique_ptr<Lane>> lanes_;
    /* true if there are device threads */
    std::atomic<bool> stack_{false};
    /* the first ones of the list are in use: all, or a single one after unite() */
    int num_lanes_{0};
    /* a crystal needs more than the part of one lane: no other one enters, the device is given to one lane when it is
       empty */
    bool uniting_{false};
    /* largest memory on the device, all lanes together, before unite() */
    size_t earlier_peak_{0};
    /* seconds of work and of waiting for the device in it, mean value of the lanes which were there */
    double mean_busy_{0};
    /* seconds after the start: begin of the first and end of the last work of the device */
    double first_work_{0};
    double last_work_{0};
    double mean_waiting_{0};

    std::mutex mutex_;
    std::mutex mutex_done_;
    std::mutex mutex_next_;
    std::condition_variable cv_host_;
    std::list<Item> items_;
    bool no_more_jobs_{false};
    int num_reading_{0};
    int num_active_{0};
    int num_idle_{0};
    /* cores which are used by the workers */
    int num_cores_used_{0};
    size_t host_limit_{0};
    /* seconds since the start when the free memory was looked at */
    std::atomic<double> next_trim_{0};
    /* memory of the process and when it was read */
    size_t resident_{0};
    double last_resident_{-1};
    clock_t::time_point start_;
    /* largest crystal so far, and largest memory for wave-functions */
    size_t host_largest_{0};
    size_t host_largest_extra_{0};
    /* memory of the process without crystals */
    size_t host_base_{0};
    /* crystals which were started; the first of them which are all of known size: number, sum and sum of squares of the
       sizes; the others of known size */
    int64_t num_started_{0};
    int64_t num_first_{0};
    double host_sum_{0};
    double host_sum2_{0};
    std::map<int64_t, double> later_;
    double host_sum_later_{0};
    int64_t counter_{0};
    std::exception_ptr error_;
    std::mutex mutex_timers_;

    Stream_stats stats_;
    /* part of the run, see Stream_stats */
    int phase_{Stream_stats::start};
    clock_t::time_point phase_start_;
    int num_finished_{0};

    /* all functions below with the name ending with "locked" need the mutex */

    bool
    finished_locked() const
    {
        return error_ || ((no_more_jobs_ || stop_) && items_.empty() && num_reading_ == 0);
    }

    static bool
    on_device(stage_t s__)
    {
        return s__ != stage_t::host && s__ != stage_t::done;
    }

    /// Crystals which were read but have not been on the device yet.
    int
    num_waiting_locked() const
    {
        int n{0};
        for (auto& e : items_) {
            n += !e.active;
        }
        return n;
    }

    static double
    seconds_since(clock_t::time_point t__)
    {
        return std::chrono::duration<double>(clock_t::now() - t__).count();
    }

    static double
    seconds_since_1970()
    {
        return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    }

    void
    update_phase_locked()
    {
        int next = phase_;
        /* easy crystals finish first: after two generations the mixture is that of the list */
        if (next == Stream_stats::start && num_finished_ > 0 && num_finished_ >= 2 * stats_.max_active) {
            next = Stream_stats::steady;
        }
        if (stop_ || (no_more_jobs_ && num_waiting_locked() == 0)) {
            next = Stream_stats::end;
        }
        if (next != phase_) {
            stats_.phase[phase_].seconds += seconds_since(phase_start_);
            phase_start_               = clock_t::now();
            phase_                     = next;
            stats_.phase[phase_].begin = seconds_since_1970();
        }
    }

    void
    notify_devices()
    {
        for (auto& l : lanes_) {
            l->cv.notify_all();
        }
    }

    void
    notify_all()
    {
        cv_host_.notify_all();
        notify_devices();
    }

    /// True if a worker can take this crystal now.
    bool
    ready_for_host_locked(Item const& e__, std::optional<size_t>& room__)
    {
        return !e__.in_work && for_host(e__) && may_fetch_locked(e__, room__);
    }

    /// Wake up as many workers as there is work for: each one which looks for work needs the mutex.
    void
    notify_workers_locked()
    {
        if (!num_idle_) {
            return;
        }
        int n = want_job_locked() ? 1 : 0;
        std::optional<size_t> room;
        for (auto& e : items_) {
            n += ready_for_host_locked(e, room);
        }
        for (int i = 0; i < std::min(n, num_idle_); i++) {
            cv_host_.notify_one();
        }
    }

    /// True if a worker can do the next stage of this crystal.
    bool
    for_host(Item const& e__) const
    {
        return e__.stage == stage_t::host ||
               (!stack_ && on_device(e__.stage) && (e__.stage != stage_t::open || e__.active));
    }

    /// Crystal::cancel() may change the stage.
    static void
    cancel(Item& e__, std::string const& reason__)
    {
        e__.crystal->cancel(reason__);
        e__.stage = e__.crystal->stage();
    }

    /// Count time which ends now; what was before a change of the phase belongs to the phases before.
    void
    count_locked(double Stream_phase::*what__, double seconds__)
    {
        double length = seconds_since(phase_start_);
        for (int i = phase_; i >= 0; i--) {
            double const part = i ? std::min(seconds__, length) : seconds__;
            stats_.phase[i].*what__ += part;
            seconds__ -= part;
            length = i ? stats_.phase[i - 1].seconds : 0;
        }
    }

    /// A device thread had nothing to do for some time: why?
    void
    count_idle_locked(Lane const& lane__, double seconds__)
    {
        stats_.device_idle += seconds__;
        count_locked(lane__.num_active == 0 ? &Stream_phase::idle_empty
                     : num_idle_ == 0       ? &Stream_phase::idle_threads
                                            : &Stream_phase::idle_serial,
                     seconds__);
    }

    /// True if one more crystal fits into this part of the device.
    bool
    device_memory_left_locked(Lane const& lane__, Device_memory const& m__) const
    {
        size_t stored  = lane__.used + m__.stored();
        size_t work    = lane__.work + m__.work;
        size_t largest = m__.largest_work;
        for (auto& e : items_) {
            if (e.active && e.lane == lane__.index) {
                largest = std::max(largest, e.memory.largest_work);
            }
        }
        /* without the device thread several workers call the solver, each for its own crystal */
        return stored + (stack_ ? work_bytes(lane__, work, largest) : work) <= lane__.limit;
    }

    /// Work space which crystals of a lane share. An open stack keeps it while crystals come and go.
    size_t
    work_bytes(Lane const& lane__, size_t work__, size_t largest__) const
    {
        return shared_work_bytes(lane__.limit, options_.open_stack ? std::numeric_limits<size_t>::max() / 4 : work__,
                                 largest__);
    }

    /// The part of the device with the smallest number of crystals which has room for one more, or null.
    /** The result of a crystal does not depend on this choice. */
    Lane*
    find_lane_locked(Device_memory const& m__) const
    {
        int const most = (options_.max_active + num_lanes_ - 1) / num_lanes_;
        Lane* best{nullptr};
        for (int i = 0; i < num_lanes_; i++) {
            auto& l = lanes_[i];
            if ((!best || l->num_active < best->num_active) &&
                (l->num_active == 0 || (l->num_active < most && device_memory_left_locked(*l, m__)))) {
                best = l.get();
            }
        }
        return best;
    }

    /// Allow crystals to enter the device: first in the queue first, a large one does not block smaller ones behind.
    void
    admit_locked()
    {
        if (uniting_) {
            return;
        }
        std::vector<Item*> list;
        for (auto& e : items_) {
            if (!e.active && !e.in_work && e.stage == stage_t::open) {
                list.push_back(&e);
            }
        }
        std::sort(list.begin(), list.end(), [](Item* a, Item* b) { return a->order < b->order; });
        for (auto e : list) {
            auto m   = e->crystal->device_memory();
            size_t d = m.stored() + shared_work_bytes(0, m.work, m.largest_work);
            if (d > lanes_[0]->limit) {
                if (num_lanes_ > 1 && d <= lanes_[0]->limit * num_lanes_) {
                    uniting_ = true;
                    notify_devices();
                    return;
                }
                std::stringstream s;
                s << "crystal needs " << (d >> 20) << " MB on the device, the limit is " << (lanes_[0]->limit >> 20)
                  << " MB";
                cancel(*e, s.str());
                continue;
            }
            if (auto lane = find_lane_locked(m)) {
                e->active = true;
                e->lane   = lane->index;
                e->memory = m;
                lane->used += m.stored();
                lane->work += m.work;
                lane->num_active++;
                num_active_++;
                stats_.max_active = std::max(stats_.max_active, num_active_);
            }
        }
    }

    /// After a stop request nobody else would take care of crystals which wait for the device memory.
    void
    cancel_waiting_locked()
    {
        for (auto& e : items_) {
            if (!e.active && !e.in_work && e.stage == stage_t::open) {
                cancel(e, "stopped");
            }
        }
    }

    void
    release_locked(Item& e__)
    {
        if (e__.active) {
            e__.active = false;
            auto& lane = *lanes_[e__.lane];
            lane.used -= e__.memory.stored();
            lane.work -= e__.memory.work;
            lane.num_active--;
            num_active_--;
        }
    }

    /// Number of new crystals for which there will be a worker soon.
    int
    num_expected_locked()
    {
        if (!want_job_locked()) {
            return 0;
        }
        return std::min(num_idle_, std::max(1, num_ahead_locked() - num_waiting_locked() - num_reading_));
    }

    /// Number of OpenMP threads for the next work of a worker; the item is already in work.
    /** Threads which have nothing else to do help with large crystals: they need so much memory that only a few of them
     *  are in work. All threads together do not use more cores than there are, and one is left for each device thread. */
    int
    num_omp_threads_locked(Item const& item__)
    {
        if (options_.omp_threads) {
            return options_.omp_threads;
        }
        int const useful = item__.crystal->useful_host_threads();
        if (useful == 1) {
            return 1;
        }
        int num_ready = 1 + num_expected_locked();
        int num_busy{0};
        std::optional<size_t> room;
        for (auto& e : items_) {
            num_ready += ready_for_host_locked(e, room);
            num_busy += e.in_work && for_host(e) && &e != &item__;
        }
        /* with reserve_cores there are less workers already */
        int const num_cores = num_workers_ - (stack_ && !cores_ ? num_lanes_ : 0);
        /* a fair part for each crystal, also for those which are on the device now */
        int const part = num_cores / std::max({1, num_active_, num_busy + num_ready});
        int const free = (num_cores - num_cores_used_) / num_ready;
        return std::max(1, std::min({part, free, useful}));
    }

    /// Host work with the highest priority.
    /** Crystals on the device go first, they feed it. The short step between bands and density goes before all other work:
     *  a stack must come back complete. The rest is done in the order of arrival, such that all crystals advance. */
    Item*
    pick_host_locked()
    {
        Item* best{nullptr};
        std::optional<size_t> room;
        for (auto& e : items_) {
            if (e.in_work || !for_host(e)) {
                continue;
            }
            auto rank = [](Item const& i) { return std::make_tuple(!i.active, i.coming != stage_t::density, i.queue); };
            if ((!best || rank(e) < rank(*best)) && may_fetch_locked(e, room)) {
                best = &e;
            }
        }
        return best;
    }

    /// Next work of a device thread or stage_t::done if it has to wait. waited__: how long it waits already.
    stage_t
    pick_device_locked(Lane& lane__, double waited__) const
    {
        std::map<stage_t, int> ready;
        std::map<stage_t, int> coming;
        int num_long{0};
        int num_new{0};
        for (auto& e : items_) {
            auto s = e.in_work ? stage_t::host : e.stage;
            if (!e.active) {
                /* nobody knows yet which part of the device will get it */
                num_new += e.in_work && e.coming == stage_t::open;
                continue;
            }
            if (e.lane != lane__.index || e.solving) {
                continue;
            }
            if (s == stage_t::host) {
                coming[e.coming]++;
                num_long += e.coming == stage_t::done;
            } else if (s != stage_t::done) {
                ready[s]++;
            }
        }
        /* cheap stages which bring a crystal back to the host */
        for (auto s : {stage_t::close, stage_t::fetch}) {
            if (ready[s]) {
                return s;
            }
        }
        bool late = waited__ > options_.max_wait * (num_idle_ ? 1 : 10);
        if (!lane__.solving.empty()) {
            /* The open stack does not stop, crystals enter it at any time. The density needs a few launches for any
               number of crystals: wait a little for others while there is something to do. */
            if (ready[stage_t::density]) {
                auto const now = clock_t::now();
                if (!lane__.density_waits) {
                    lane__.density_waits = true;
                    lane__.density_since = now;
                }
                if (ready[stage_t::density] * 8 >= lane__.num_active ||
                    std::chrono::duration<double>(now - lane__.density_since).count() > 0.02) {
                    lane__.density_waits = false;
                    return stage_t::density;
                }
            }
            return stage_t::bands;
        }
        /* density needs all crystals of the last band stage, they arrive soon */
        if (ready[stage_t::density] && (!coming[stage_t::density] || late)) {
            return stage_t::density;
        }
        /* new and moved crystals enter the device together, just before the bands */
        int num_ready = ready[stage_t::open] + ready[stage_t::move] + ready[stage_t::bands];
        /* these will come if we wait */
        int num_more = coming[stage_t::bands] + coming[stage_t::density] + ready[stage_t::density] + num_long;
        if (num_active_ < options_.max_active && !uniting_) {
            num_more += coming[stage_t::open] + num_new / num_lanes_;
        }
        if (num_ready && (late || num_ready >= options_.min_stack * (num_ready + num_more))) {
            for (auto s : {stage_t::open, stage_t::move}) {
                if (ready[s]) {
                    return s;
                }
            }
            return stage_t::bands;
        }
        return stage_t::done;
    }

    /// Host memory of all crystals and of num_new__ more, without wave-functions which can come later.
    /** The size of a crystal is known only after its setup. Large crystals need more time for it: those which are known first
     *  are the small ones, and those which are not known the large ones. Therefore the average is that of the first crystals
     *  of the list without a gap, and from this follows what all others together need, those of known size included. While
     *  this is less than 16 crystals each could need 1/8 of the memory. */
    size_t
    host_used_locked(int num_new__)
    {
        size_t used        = host_base_;
        size_t num_unknown = num_reading_ + num_new__;
        for (auto& e : items_) {
            used += e.host.stored + e.host_extra;
            num_unknown += e.host.stored == 0;
        }
        /* small arrays and free memory which was not given back are only there */
        double const now = seconds_since(start_);
        if (now > last_resident_ + 0.5) {
            last_resident_ = now;
            resident_      = resident_memory();
        }
        if (num_first_ < 16) {
            return std::max(used + num_unknown * std::max(host_largest_, host_limit_ / 8), resident_);
        }
        double unknown{0};
        if (num_unknown) {
            double const average = host_sum_ / num_first_;
            double const sigma   = std::sqrt(std::max(0.0, host_sum2_ / num_first_ - average * average));
            /* started after the first crystals without a gap */
            double const n = static_cast<double>(num_started_ + num_reading_ + num_new__ - num_first_);
            unknown        = std::max(num_unknown * average, n * average + 2 * std::sqrt(n) * sigma - host_sum_later_);
        }
        return std::max(used, resident_) + static_cast<size_t>(unknown);
    }

    /// The size of one more crystal is known.
    void
    add_size_locked(int64_t number__, double size__)
    {
        later_[number__] = size__;
        host_sum_later_ += size__;
        for (auto it = later_.begin(); it != later_.end() && it->first == num_first_; it = later_.erase(it)) {
            num_first_++;
            host_sum_ += it->second;
            host_sum2_ += it->second * it->second;
            host_sum_later_ -= it->second;
        }
    }

    /// True if the host has memory for one more crystal.
    /** Wave-functions come to the host at the end of SCF. Crystals which were started together also want this together: there
     *  is always room for some of them, the others wait, see may_fetch_locked(). */
    bool
    host_memory_left_locked()
    {
        size_t extra{0};
        size_t all{0};
        for (auto& e : items_) {
            extra += e.host_extra;
            all += e.host.wave_functions;
        }
        size_t const room = std::max(host_largest_extra_, all / 4);
        return host_used_locked(1) + room - std::min(room, extra) <= host_limit_ ||
               (items_.empty() && num_reading_ == 0);
    }

    /// Largest wave-functions which can come to the host now; no limit if no other crystal will give memory back.
    size_t
    room_to_fetch_locked()
    {
        for (auto& e : items_) {
            /* those which wait for memory of the device could wait for this crystal */
            if (e.host_extra && (e.in_work || e.stage != stage_t::open || e.active)) {
                size_t const used = host_used_locked(0);
                return host_limit_ - std::min(host_limit_, used);
            }
        }
        return std::numeric_limits<size_t>::max();
    }

    /// True if there is host memory for the wave-functions of this crystal.
    /** Hundreds of crystals can wait for it at the same time, therefore room__ is computed once for all of them. */
    bool
    may_fetch_locked(Item const& e__, std::optional<size_t>& room__)
    {
        size_t const size = e__.crystal->host_wave_functions();
        if (e__.host_extra || !size || stop_) {
            return true;
        }
        if (!room__) {
            room__ = room_to_fetch_locked();
        }
        return size <= *room__;
    }

    /// A few crystals must be ready to replace those which leave the device.
    int
    num_ahead_locked() const
    {
        return stack_ ? std::max(num_workers_, num_active_ / 8) : num_workers_;
    }

    /// True if it is worth to prepare one more crystal.
    bool
    want_job_locked()
    {
        if (no_more_jobs_ || stop_ || !host_memory_left_locked()) {
            return false;
        }
        int waiting = num_waiting_locked() + num_reading_;
        if (!stack_) {
            /* nobody else can feed a worker, but do not start more crystals than workers */
            return static_cast<int>(items_.size()) + num_reading_ < num_workers_;
        }
        return waiting < num_ahead_locked() && (num_active_ < options_.max_active || waiting < num_workers_);
    }

    void
    after_work(Item& e__)
    {
        /* called without the mutex */
        if (e__.crystal->stage() == stage_t::done) {
            std::lock_guard<std::mutex> lock(mutex_done_);
            stats_.num_done++;
            auto const& r = e__.crystal->result();
            stats_.num_failed += r["status"] == "failed";
            if (r.contains("repeated")) {
                if (!stats_.num_repeated++) {
                    stats_.first_repeated = e__.crystal->id() + ": " + r["repeated"].get<std::string>();
                }
            }
            done_(*e__.crystal);
        }
    }

    void
    put_back(std::vector<Item*> const& list__)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto e : list__) {
            e->in_work = false;
            e->stage   = e->crystal->stage();
            e->coming  = e->crystal->coming_stage();
            e->queue   = counter_++;
            /* the stage is over, nobody else changes the crystal now */
            bool const known = e->host.stored != 0;
            e->host          = e->crystal->host_memory();
            if (!known && (e->host.stored || e->stage == stage_t::done)) {
                add_size_locked(e->number, static_cast<double>(e->host.stored + e->host.wave_functions));
            }
            host_largest_       = std::max(host_largest_, e->host.stored + e->host.wave_functions);
            host_largest_extra_ = std::max(host_largest_extra_, e->host.wave_functions);
            /* not needed any more, or starting functions which are there now */
            size_t const extra = e->crystal->host_wave_functions();
            if (!extra || e->stage == stage_t::open) {
                e->host_extra = extra;
            }
            /* the wave-functions are gone from the device */
            if (!e->crystal->has_bands() && e->stage != stage_t::open) {
                release_locked(*e);
            }
            if (e->stage == stage_t::done) {
                num_finished_++;
                stats_.phase[phase_].num_done += !stop_;
                items_.remove_if([e](Item& i) { return &i == e; });
            }
        }
        admit_locked();
        update_phase_locked();
        size_t bytes{0};
        for (auto& e : items_) {
            bytes += e.host.stored + e.host_extra;
        }
        stats_.host_estimate = std::max(stats_.host_estimate, bytes);
        notify_workers_locked();
        if (finished_locked()) {
            cv_host_.notify_all();
        }
        notify_devices();
    }

    /// Host memory which is resident but free: malloc keeps it for the thread which had it before.
    size_t
    free_memory(size_t resident__)
    {
#if __GLIBC_PREREQ(2, 33)
        auto const m = mallinfo2();
        size_t used  = m.uordblks + m.hblkhd;
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto& e : items_) {
            /* these pages were given back, but not the array */
            if (!e.host_extra) {
                used -= std::min(used, e.host.wave_functions);
            }
        }
#else
        size_t used = host_base_;
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto& e : items_) {
            used += e.host.stored + e.host_extra;
        }
#endif
        return resident__ - std::min(used, resident__);
    }

    /// Memory of a finished crystal is used again by the next ones; give it back only if it becomes short.
    /** The free memory of all threads can be more than that of the crystals. It must be given back before it keeps new
     *  crystals out, and at once if the limit is passed. */
    void
    trim_memory()
    {
        if (options_.trim_memory) {
            malloc_trim(size_t(64) << 20);
            return;
        }
        double const now = seconds_since(start_);
        double next      = next_trim_;
        /* one thread looks from time to time */
        if (now < next || !next_trim_.compare_exchange_strong(next, now + 0.5)) {
            return;
        }
        size_t const resident = resident_memory();
        if (resident > host_limit_ / 4 * 3 &&
            this->free_memory(resident) > (resident > host_limit_ ? host_limit_ / 32 : host_limit_ / 8)) {
            /* the other threads can't start before the end */
            next_trim_ = std::numeric_limits<double>::max();
            malloc_trim(size_t(64) << 20);
            double const end = seconds_since(start_);
            /* not more than a small part of the time */
            next_trim_ = end + std::max(resident > host_limit_ ? 0.5 : 2.0, 5 * (end - now));
            std::lock_guard<std::mutex> lock(mutex_);
            last_resident_ = -1;
            stats_.num_trims++;
        }
    }

    /// The other OpenMP threads of a worker: private timer, no record of events, which are shared by all threads.
    static void
    prepare_helpers()
    {
#pragma omp parallel
        if (omp_get_thread_num()) {
            static thread_local rt_graph::Timer timer(1);
            timer.clear(1000);
            thread_rtgraph_timer()    = &timer;
            power::Profile::enabled() = false;
        }
    }

    void
    worker()
    {
        if (cores_) {
            /* its OpenMP threads inherit this */
            sched_setaffinity(0, sizeof(worker_cores_), &worker_cores_);
        }
        rt_graph::Timer timer(1);
        thread_rtgraph_timer()    = &timer;
        power::Profile::enabled() = false;
        /* warnings about one crystal are of no use in the common output */
        std::stringstream warnings;
        rte::warning_stream() = &warnings;

        std::unique_ptr<Backend> backend;
        if (!stack_) {
            backend = make_backend(options_.backend);
        }

        while (true) {
            Item* item{nullptr};
            bool read{false};
            int num_threads{1};
            {
                std::unique_lock<std::mutex> lock(mutex_);
                while (true) {
                    if (finished_locked()) {
                        notify_all();
                        if (options_.print_profile) {
                            std::cout << timer.process().print({rt_graph::Stat::Count, rt_graph::Stat::Total,
                                                                rt_graph::Stat::Percentage,
                                                                rt_graph::Stat::SelfPercentage})
                                      << std::endl;
                        }
                        return;
                    }
                    if (stop_) {
                        cancel_waiting_locked();
                    }
                    item = pick_host_locked();
                    if (item && item->active) {
                        break;
                    }
                    if (!item && want_job_locked()) {
                        read = true;
                        num_reading_++;
                        break;
                    }
                    if (item) {
                        break;
                    }
                    /* the first idle thread changes the time which the device may wait */
                    if (num_idle_++ == 0) {
                        notify_devices();
                    }
                    cv_host_.wait_for(lock, std::chrono::milliseconds(200));
                    num_idle_--;
                    /* free memory can be the reason why there is no new crystal */
                    if (!options_.trim_memory) {
                        lock.unlock();
                        trim_memory();
                        lock.lock();
                    }
                }
                if (item) {
                    item->in_work    = true;
                    item->host_extra = item->crystal->host_wave_functions();
                    num_threads      = num_omp_threads_locked(*item);
                    num_cores_used_ += num_threads;
                }
                /* there can be more */
                if (read) {
                    notify_workers_locked();
                }
            }
            if (read) {
                Job job;
                bool found{false};
                {
                    std::lock_guard<std::mutex> lock(mutex_next_);
                    found = next_job_(job);
                }
                std::lock_guard<std::mutex> lock(mutex_);
                num_reading_--;
                if (found) {
                    items_.emplace_back();
                    items_.back().crystal = std::make_unique<Crystal>(std::move(job));
                    items_.back().order   = counter_++;
                    items_.back().queue   = items_.back().order;
                    items_.back().number  = num_started_++;
                    notify_workers_locked();
                } else {
                    no_more_jobs_ = true;
                    update_phase_locked();
                    cv_host_.notify_all();
                }
                continue;
            }
            bool done{false};
            auto const start = clock_t::now();
            omp_set_num_threads(num_threads);
            if (num_threads > 1) {
                prepare_helpers();
            }
            {
                In_work w(item->crystal->id());
                auto& c = *item->crystal;
                if (stop_) {
                    c.cancel("stopped");
                }
                if (c.stage() == stage_t::host) {
                    c.run_host();
                } else {
                    Crystal::run_device(*backend, c.stage(), {&c});
                }
                c.count_host_threads(num_threads, seconds_since(start));
                done = c.stage() == stage_t::done;
                if (done) {
                    if (c.result().value("reason", std::string()) == "stopped") {
                        std::lock_guard<std::mutex> lock(mutex_done_);
                        dropped_(c);
                    } else {
                        after_work(*item);
                    }
                }
            }
            warnings.str("");
            warnings.clear();
            {
                std::lock_guard<std::mutex> lock(mutex_);
                count_locked(&Stream_phase::host_busy, num_threads * seconds_since(start));
                num_cores_used_ -= num_threads;
            }
            put_back({item});
            if (!options_.print_profile) {
                timer.clear(1000);
            }
            if (done) {
                trim_memory();
            }
        }
    }

    /// One line about the run up to now. Each band stage of a crystal is one of its SCF iterations.
    void
    print_progress()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        /* each device thread changes only its own numbers, this is a copy of them */
        Backend_stats d;
        for (auto& l : lanes_) {
            add(d, l->stats);
        }
        d.bytes_peak = std::max(d.bytes_peak, earlier_peak_);
        double host{0};
        for (auto& p : stats_.phase) {
            host += p.host_busy;
        }
        std::printf("progress: %.2f s, %i crystals on the device, %i wait for it, %i finished, %lld SCF iterations, "
                    "device thread busy %.2f s, waits for the device %.2f s, host threads busy %.2f s, device memory "
                    "%.2f GB, largest %.2f GB, host memory %.2f GB, largest %.2f GB, device works %.2f to %.2f s\n",
                    seconds_since(start_), num_active_, num_waiting_locked(), num_finished_,
                    static_cast<long long>(stats_.num_band_crystals), mean_busy_, mean_waiting_, host,
                    d.bytes_allocated * 1e-9, d.bytes_peak * 1e-9, process_memory("VmRSS:"), process_memory("VmHWM:"),
                    first_work_, last_work_);
        std::fflush(stdout);
    }

    /// Seconds in which this thread was ready to run but had no core; 0 if the kernel does not count them.
    static double
    seconds_without_core()
    {
        std::ifstream f("/proc/thread-self/schedstat");
        double run{0};
        double wait{0};
        return f >> run >> wait ? 1e-9 * wait : 0;
    }

    /// Choose the cores of the device threads: the last ones which this process may use.
    void
    divide_cores()
    {
        if (!options_.reserve_cores || !stack_ || options_.num_device_threads > 1 ||
            sched_getaffinity(0, sizeof(cpu_set_t), &worker_cores_)) {
            return;
        }
        int const num = CPU_COUNT(&worker_cores_) - static_cast<int>(lanes_.size());
        if (num < 1) {
            return;
        }
        size_t i{0};
        for (int c = CPU_SETSIZE - 1; c >= 0 && i < lanes_.size(); c--) {
            if (CPU_ISSET(c, &worker_cores_)) {
                CPU_CLR(c, &worker_cores_);
                lanes_[i++]->core = c;
            }
        }
        num_workers_ = std::min(num_workers_, num);
        cores_       = true;
    }

    /// The only thread which touches this part of the device.
    void
    device(Lane& lane__)
    {
        if (cores_) {
            cpu_set_t c;
            CPU_ZERO(&c);
            CPU_SET(lane__.core, &c);
            sched_setaffinity(0, sizeof(c), &c);
        }
        double const no_core = seconds_without_core();
        omp_set_num_threads(options_.num_device_threads);
        rt_graph::Timer timer(1);
        thread_rtgraph_timer()    = &timer;
        power::Profile::enabled() = false;
        std::stringstream warnings;
        rte::warning_stream() = &warnings;

        /* do not count the start of the backend */
        lane__.backend->reset_stats();
        if (options_.open_stack) {
            lane__.solver = std::make_unique<Open_band_solver>(*lane__.backend);
        }
        auto last_progress = clock_t::now();
        while (true) {
            std::vector<Item*> list;
            stage_t stage{stage_t::done};
            bool alone{false};
            bool open{false};
            auto t0 = clock_t::now();
            {
                std::unique_lock<std::mutex> lock(mutex_);
                auto last = t0;
                while (true) {
                    if (finished_locked()) {
                        notify_all();
                        break;
                    }
                    if (uniting_ && num_active_ == 0) {
                        /* the last one stays, the others leave */
                        alone = lane__.index == 0 && num_lanes_ == 1;
                        if (alone || (lane__.index > 0 && lane__.index == num_lanes_ - 1)) {
                            break;
                        }
                    }
                    stage = pick_device_locked(lane__, std::chrono::duration<double>(clock_t::now() - t0).count());
                    if (stage != stage_t::done && lane__.solver) {
                        open = select_open_locked(lane__, stage, list);
                        if (!open) {
                            stage = list.at(0)->stage;
                        }
                        break;
                    }
                    if (stage != stage_t::done) {
                        for (auto& e : items_) {
                            if (e.active && e.lane == lane__.index && !e.in_work && e.stage == stage) {
                                e.in_work = true;
                                e.coming  = stage_t::done;
                                list.push_back(&e);
                            }
                        }
                        break;
                    }
                    lane__.cv.wait_for(lock, std::chrono::milliseconds(20));
                    count_idle_locked(lane__, seconds_since(last));
                    last = clock_t::now();
                }
            }
            if (alone) {
                unite(lane__);
                continue;
            }
            if (open) {
                step_open(lane__, list);
                if (options_.progress > 0 && lane__.index == 0 && seconds_since(last_progress) >= options_.progress) {
                    last_progress = clock_t::now();
                    print_progress();
                }
                timer.clear(1000);
                warnings.str("");
                warnings.clear();
                continue;
            }
            if (list.empty()) {
                break;
            }
            auto& backend        = *lane__.backend;
            t0                   = clock_t::now();
            double const waiting = backend.stats().seconds_waiting;
            std::sort(list.begin(), list.end(), [](Item* a, Item* b) { return a->order < b->order; });
            std::vector<Crystal*> crystals;
            int num_problems{0};
            size_t max_work{0};
            {
                std::lock_guard<std::mutex> lock(mutex_);
                max_work = lane__.limit - std::min(lane__.limit - 1, lane__.used);
            }
            for (auto e : list) {
                crystals.push_back(e->crystal.get());
                num_problems += e->crystal->num_band_problems();
            }
            bool const stopped = stop_;
            {
                In_work w(crystals.size() == 1 ? crystals[0]->id() : std::string());
                if (stopped) {
                    for (auto c : crystals) {
                        c->cancel("stopped");
                    }
                    for (auto c : crystals) {
                        if (c->stage() == stage_t::close) {
                            Crystal::run_device(backend, stage_t::close, {c});
                        }
                    }
                } else {
                    Crystal::run_device(backend, stage, crystals, max_work);
                }
            }
            warnings.str("");
            warnings.clear();
            timer.clear(1000);
            double const seconds = seconds_since(t0);
            {
                std::lock_guard<std::mutex> lock(mutex_);
                count_device_locked(lane__, stage, seconds, waiting);
                stats_.num_stacked += crystals.size();
                /* those which were only cancelled have made no iteration */
                if (stage == stage_t::bands && !stopped) {
                    stats_.num_band_calls++;
                    stats_.num_band_crystals += crystals.size();
                    last_work_ = seconds_since(start_);
                    stats_.num_band_problems += num_problems;
                    stats_.max_band_problems = std::max(stats_.max_band_problems, num_problems);
                }
            }
            put_back(list);
            if (options_.progress > 0 && lane__.index == 0 && stage == stage_t::bands &&
                seconds_since(last_progress) >= options_.progress) {
                last_progress = clock_t::now();
                print_progress();
            }
        }
        if (options_.progress > 0 && lane__.index == 0) {
            print_progress();
        }
        std::lock_guard<std::mutex> lock(mutex_);
        stats_.device_no_core += seconds_without_core() - no_core;
        lane__.solver.reset();
        lane__.stats = lane__.earlier;
        add(lane__.stats, lane__.backend->stats());
        add(stats_.device, lane__.stats);
        lane__.backend.reset();
        if (uniting_ && lane__.index > 0) {
            num_lanes_--;
            notify_devices();
        }
    }

    /// Crystals for the next stage of a lane with an open stack. Returns false if they need an ordinary call.
    bool
    select_open_locked(Lane& lane__, stage_t stage__, std::vector<Item*>& list__)
    {
        bool const bands = stage__ == stage_t::open || stage__ == stage_t::move || stage__ == stage_t::bands;
        std::vector<Item*> ready;
        Item* apart{nullptr};
        for (auto& e : items_) {
            if (!e.active || e.lane != lane__.index || e.in_work) {
                continue;
            }
            if (e.stage == stage__ ||
                (bands && (e.stage == stage_t::open || e.stage == stage_t::move || e.stage == stage_t::bands))) {
                ready.push_back(&e);
                if (!apart && e.crystal->apart()) {
                    apart = &e;
                }
            }
        }
        bool open = bands;
        if (bands && apart) {
            /* it needs an ordinary call: until the stack is empty nobody enters */
            ready.clear();
            if (lane__.solving.empty()) {
                ready.push_back(apart);
                open = false;
            }
        }
        for (auto e : ready) {
            e->in_work = true;
            e->coming  = stage_t::done;
            e->solving = open;
            if (open) {
                lane__.solving.push_back(e);
            }
        }
        list__ = std::move(ready);
        return open;
    }

    /// New crystals enter the open stack, then it makes one step.
    void
    step_open(Lane& lane__, std::vector<Item*>& new__)
    {
        auto& backend = *lane__.backend;
        auto const t0 = clock_t::now();
        auto start    = backend.stats();
        size_t max_work{0};
        {
            std::lock_guard<std::mutex> lock(mutex_);
            size_t largest{0};
            for (auto e : lane__.solving) {
                largest = std::max(largest, e->memory.largest_work);
            }
            max_work = std::min(lane__.limit - std::min(lane__.limit - 1, lane__.used), work_bytes(lane__, 0, largest));
        }
        std::vector<Crystal*> out;
        int num_problems{0};
        {
            In_work w(lane__.solving.size() == 1 ? lane__.solving[0]->crystal->id() : std::string());
            if (stop_) {
                lane__.solver->clear();
                for (auto e : lane__.solving) {
                    e->crystal->cancel("stopped");
                    out.push_back(e->crystal.get());
                }
            } else {
                std::sort(new__.begin(), new__.end(), [](Item* a, Item* b) { return a->order < b->order; });
                std::vector<Crystal*> crystals;
                for (auto e : new__) {
                    crystals.push_back(e->crystal.get());
                }
                out = Crystal::join_bands(backend, *lane__.solver, crystals);
                crystals.clear();
                for (auto e : lane__.solving) {
                    if (std::find(out.begin(), out.end(), e->crystal.get()) == out.end()) {
                        crystals.push_back(e->crystal.get());
                    }
                }
                num_problems = lane__.solver->num_problems();
                if (!crystals.empty()) {
                    auto ready = Crystal::step_bands(backend, *lane__.solver, crystals, max_work);
                    out.insert(out.end(), ready.begin(), ready.end());
                }
            }
        }
        std::vector<Item*> ready;
        for (auto e : lane__.solving) {
            if (std::find(out.begin(), out.end(), e->crystal.get()) != out.end()) {
                ready.push_back(e);
            }
        }
        double const seconds = seconds_since(t0);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (auto e : ready) {
                e->solving = false;
            }
            lane__.solving.erase(
                    std::remove_if(lane__.solving.begin(), lane__.solving.end(), [](Item* e) { return !e->solving; }),
                    lane__.solving.end());
            count_device_locked(lane__, stage_t::bands, seconds, start.seconds_waiting);
            stats_.num_stacked += ready.size();
            if (num_problems) {
                stats_.num_band_calls++;
                stats_.num_band_crystals += ready.size();
                last_work_ = seconds_since(start_);
                stats_.num_band_problems += num_problems;
                stats_.max_band_problems = std::max(stats_.max_band_problems, num_problems);
            }
        }
        if (!ready.empty()) {
            put_back(ready);
        }
    }

    /// Add the time of one piece of work of a device thread. waiting__: seconds_waiting of the backend before it.
    void
    count_device_locked(Lane& lane__, stage_t stage__, double seconds__, double waiting__)
    {
        auto const stats = lane__.backend->stats();
        stats_.device_busy += seconds__;
        count_locked(&Stream_phase::device_busy, seconds__);
        count_locked(&Stream_phase::device_waiting, stats.seconds_waiting - waiting__);
        mean_busy_ += seconds__ / num_lanes_;
        double const now = seconds_since(start_);
        if (stats_.num_calls == 0) {
            first_work_ = now - seconds__;
        }
        /* what is only cancelled after a stop is no work */
        if (!stop_) {
            last_work_ = now;
        }
        mean_waiting_ += (stats.seconds_waiting - waiting__) / num_lanes_;
        lane__.stats = lane__.earlier;
        add(lane__.stats, stats);
        stats_.stage_seconds[to_string(stage__)] += seconds__;
        stats_.num_calls++;
    }

    size_t
    lane_limit(Backend const& backend__, int num_lanes__) const
    {
        if (options_.device_memory) {
            return options_.device_memory / num_lanes__;
        }
        /* the CPU backend has no memory of its own */
        return backend__.available() / (backend__.name() == "cpu" ? num_lanes__ : 1);
    }

    /// Give the whole memory of the device to one lane; the threads of the others have ended.
    /** From now on there is a single stack: a list with one crystal of this size has often more of them. */
    void
    unite(Lane& lane__)
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            add(lane__.earlier, lane__.backend->stats());
            earlier_peak_ = lane__.earlier.bytes_peak + stats_.device.bytes_peak;
            for (auto& l : lanes_) {
                l->stats.bytes_peak = 0;
            }
            stats_.device.bytes_peak       = 0;
            lane__.earlier.bytes_peak      = 0;
            lane__.earlier.bytes_allocated = 0;
            lane__.stats                   = lane__.earlier;
        }
        lane__.solver.reset();
        lane__.backend.reset();
        auto backend = make_backend(options_.backend);
        backend->reset_stats();
        std::lock_guard<std::mutex> lock(mutex_);
        lane__.limit   = lane_limit(*backend, 1);
        lane__.backend = std::move(backend);
        if (options_.open_stack) {
            lane__.solver = std::make_unique<Open_band_solver>(*lane__.backend);
        }
        stats_.united = seconds_since(start_);
        uniting_      = false;
        admit_locked();
        notify_all();
    }

    static void
    add(Backend_stats& a__, Backend_stats const& b__)
    {
        if (a__.first_eig_repeated.empty()) {
            a__.first_eig_repeated = b__.first_eig_repeated;
        }
        a__.num_jobs += b__.num_jobs;
        a__.num_fft += b__.num_fft;
        a__.num_fft_calls += b__.num_fft_calls;
        a__.num_device_calls += b__.num_device_calls;
        a__.num_waits += b__.num_waits;
        a__.bytes_allocated += b__.bytes_allocated;
        a__.bytes_peak += b__.bytes_peak;
        a__.num_copies += b__.num_copies;
        a__.bytes_to_device += b__.bytes_to_device;
        a__.bytes_to_host += b__.bytes_to_host;
        a__.num_eig_bad_input += b__.num_eig_bad_input;
        a__.num_eig_repeated += b__.num_eig_repeated;
        a__.num_eig_failed += b__.num_eig_failed;
        a__.num_eig_host += b__.num_eig_host;
        a__.seconds += b__.seconds;
        a__.seconds_waiting += b__.seconds_waiting;
        a__.seconds_between += b__.seconds_between;
        for (size_t i = 0; i < a__.eig.size(); i++) {
            a__.eig[i].num_calls += b__.eig[i].num_calls;
            a__.eig[i].num_matrices += b__.eig[i].num_matrices;
            a__.eig[i].num_alone += b__.eig[i].num_alone;
            a__.eig[i].largest = std::max(a__.eig[i].largest, b__.eig[i].largest);
        }
        a__.num_eig_queries += b__.num_eig_queries;
        a__.seconds_eig_queries += b__.seconds_eig_queries;
        a__.seconds_eig_library += b__.seconds_eig_library;
        a__.seconds_eig_waiting += b__.seconds_eig_waiting;
        for (size_t i = 0; i < a__.work.size(); i++) {
            a__.work[i].num_calls += b__.work[i].num_calls;
            a__.work[i].num_jobs += b__.work[i].num_jobs;
            a__.work[i].flops += b__.work[i].flops;
            a__.work[i].seconds += b__.work[i].seconds;
        }
    }

    void
    guarded(std::function<void()> f__)
    {
        try {
            f__();
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!error_) {
                error_ = std::current_exception();
            }
            notify_all();
        }
    }

  public:
    Stream(Stream_options const& options__, std::function<bool(Job&)> next__,
           std::function<void(Crystal const&)> done__, std::function<void(Crystal const&)> dropped__,
           std::atomic<bool> const& stop__)
        : options_(options__)
        , num_workers_{options__.num_workers}
        , next_job_(next__)
        , done_(done__)
        , dropped_(dropped__)
        , stop_(stop__)
    {
    }

    Stream_stats
    run()
    {
        auto t0      = clock_t::now();
        start_       = t0;
        phase_start_ = t0;

        stats_.phase[phase_].begin = seconds_since_1970();

        host_limit_       = options_.host_memory ? options_.host_memory : host_memory() / 10 * 8;
        stats_.host_limit = host_limit_;

        /* each worker would take most of the memory of a GPU for itself: only one worker can have its own */
        stack_ = options_.stack != Stream_options::stack_t::no ||
                 (options_.num_workers > 1 && options_.backend != "cpu");
        for (int i = 0; i < (stack_ ? std::max(1, options_.num_stacks) : 1); i++) {
            lanes_.push_back(std::make_unique<Lane>());
            lanes_[i]->index = i;
        }
        if (stack_) {
            /* one after another, each takes its part of the memory which is free */
            guarded([&]() {
                for (auto& l : lanes_) {
                    l->backend = make_backend(options_.backend, 1.0 / lanes_.size());
                    if (l->backend->name() == "cpu" && options_.stack != Stream_options::stack_t::yes) {
                        /* cores are the same for host and device stages, a queue between them would only cost time */
                        stack_ = false;
                        break;
                    }
                    l->limit = lane_limit(*l->backend, static_cast<int>(lanes_.size()));
                }
            });
        }
        if (!stack_ && !error_) {
            lanes_.resize(1);
            lanes_[0]->backend.reset();
            lanes_[0]->limit = options_.device_memory ? options_.device_memory : host_limit_;
        }
        /* the smallest one decides which crystals are too large */
        std::sort(lanes_.begin(), lanes_.end(), [](auto& a, auto& b) { return a->limit < b->limit; });
        for (int i = 0; i < static_cast<int>(lanes_.size()); i++) {
            lanes_[i]->index = i;
        }
        num_lanes_ = static_cast<int>(lanes_.size());
        divide_cores();
        host_base_ = resident_memory();
        std::vector<std::thread> threads;
        if (stack_ && !error_) {
            stats_.num_stacks = static_cast<int>(lanes_.size());
            for (auto& l : lanes_) {
                threads.emplace_back([&, lane = l.get()]() { guarded([&]() { device(*lane); }); });
            }
        }
        for (int i = 0; i < num_workers_; i++) {
            threads.emplace_back([&]() { guarded([&]() { worker(); }); });
        }
        for (auto& t : threads) {
            t.join();
        }
        if (error_) {
            std::rethrow_exception(error_);
        }
        stats_.wall              = seconds_since(t0);
        stats_.device.bytes_peak = std::max(stats_.device.bytes_peak, earlier_peak_);
        stats_.phase[phase_].seconds += seconds_since(phase_start_);
        return stats_;
    }
};

} // namespace

char const*
crystal_in_work() noexcept
{
    return current_id;
}

Stream_stats
run_stream(Stream_options const& options__, std::function<bool(Job&)> next__,
           std::function<void(Crystal const&)> done__, std::function<void(Crystal const&)> dropped__,
           std::atomic<bool> const& stop__)
{
    /* the default handler of GSL ends the program */
    gsl_set_error_handler_off();

    Stream s(options__, next__, done__, dropped__, stop__);
    return s.run();
}

} // namespace sirius::stacked
