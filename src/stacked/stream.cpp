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
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <list>
#include <map>
#include <mutex>
#include <thread>
#include <tuple>
#include <malloc.h>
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
        Device_memory memory;
        /* known after the setup */
        size_t host_bytes{0};
        /* the item belongs to a worker or to the device thread at the moment */
        bool in_work{false};
        int64_t order{0};
        /* host work: device stage which comes after it and place in the queue; set when the item was put back */
        stage_t coming{stage_t::open};
        int64_t queue{0};
    };

    Stream_options const& options_;
    std::function<bool(Job&)> next_job_;
    std::function<void(Crystal const&)> done_;
    std::function<void(Crystal const&)> dropped_;
    std::atomic<bool> const& stop_;

    std::unique_ptr<Backend> backend_;
    /* true if there is a device thread */
    std::atomic<bool> stack_{false};

    std::mutex mutex_;
    std::mutex mutex_done_;
    std::mutex mutex_next_;
    std::condition_variable cv_host_;
    std::condition_variable cv_device_;
    std::list<Item> items_;
    bool no_more_jobs_{false};
    int num_reading_{0};
    int num_active_{0};
    int num_idle_{0};
    size_t device_limit_{0};
    /* what active crystals store on the device, and work space which they could use */
    size_t device_used_{0};
    size_t device_work_{0};
    size_t host_limit_{0};
    /* largest crystal so far */
    size_t host_largest_{0};
    /* number of crystals of known size so far */
    int num_known_{0};
    int64_t counter_{0};
    std::exception_ptr error_;
    std::mutex mutex_timers_;

    Stream_stats stats_;
    /* part of the run, see Stream_stats */
    int phase_{Stream_stats::start};
    clock_t::time_point phase_start_;
    clock_t::time_point run_start_;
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
            phase_start_ = clock_t::now();
            phase_       = next;
            stats_.phase[phase_].begin = seconds_since_1970();
        }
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

    /// The device thread had nothing to do for some time: why?
    void
    count_idle_locked(double seconds__)
    {
        stats_.device_idle += seconds__;
        count_locked(num_active_ == 0 ? &Stream_phase::idle_empty
                     : num_idle_ == 0 ? &Stream_phase::idle_threads
                                      : &Stream_phase::idle_serial,
                     seconds__);
    }

    /// True if one more crystal fits into the device.
    bool
    device_memory_left_locked(Device_memory const& m__) const
    {
        size_t stored  = device_used_ + m__.stored();
        size_t work    = device_work_ + m__.work;
        size_t largest = m__.largest_work;
        for (auto& e : items_) {
            if (e.active) {
                largest = std::max(largest, e.memory.largest_work);
            }
        }
        /* without the device thread several workers call the solver, each for its own crystal */
        return stored + (stack_ ? shared_work_bytes(device_limit_, work, largest) : work) <= device_limit_;
    }

    /// Allow crystals to enter the device: first in the queue first, a large one does not block smaller ones behind.
    void
    admit_locked()
    {
        std::vector<Item*> list;
        for (auto& e : items_) {
            if (!e.active && !e.in_work && e.crystal->stage() == stage_t::open) {
                list.push_back(&e);
            }
        }
        std::sort(list.begin(), list.end(), [](Item* a, Item* b) { return a->order < b->order; });
        for (auto e : list) {
            auto m   = e->crystal->device_memory();
            size_t d = m.stored() + shared_work_bytes(0, m.work, m.largest_work);
            if (d > device_limit_) {
                std::stringstream s;
                s << "crystal needs " << (d >> 20) << " MB on the device, the limit is " << (device_limit_ >> 20)
                  << " MB";
                e->crystal->cancel(s.str());
                continue;
            }
            bool fits = num_active_ == 0 || (num_active_ < options_.max_active && device_memory_left_locked(m));
            if (fits) {
                e->active = true;
                e->memory = m;
                device_used_ += m.stored();
                device_work_ += m.work;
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
            if (!e.active && !e.in_work && e.crystal->stage() == stage_t::open) {
                e.crystal->cancel("stopped");
            }
        }
    }

    void
    release_locked(Item& e__)
    {
        if (e__.active) {
            e__.active = false;
            device_used_ -= e__.memory.stored();
            device_work_ -= e__.memory.work;
            num_active_--;
        }
    }

    /// Host work with the highest priority.
    /** Crystals on the device go first, they feed it. The short step between bands and density goes before all other work:
     *  a stack must come back complete. The rest is done in the order of arrival, such that all crystals advance. */
    Item*
    pick_host_locked()
    {
        Item* best{nullptr};
        for (auto& e : items_) {
            if (e.in_work) {
                continue;
            }
            auto s    = e.crystal->stage();
            bool mine = s == stage_t::host || (!stack_ && on_device(s) && (s != stage_t::open || e.active));
            auto rank = [](Item const& i) { return std::make_tuple(!i.active, i.coming != stage_t::density, i.queue); };
            if (mine && (!best || rank(e) < rank(*best))) {
                best = &e;
            }
        }
        return best;
    }

    /// Next work of the device or stage_t::done if it has to wait. Argument: how long it waits already.
    stage_t
    pick_device_locked(double waited__) const
    {
        std::map<stage_t, int> ready;
        std::map<stage_t, int> coming;
        int num_long{0};
        for (auto& e : items_) {
            auto s = e.in_work ? stage_t::host : e.crystal->stage();
            if (s == stage_t::host) {
                if (e.active || e.in_work) {
                    coming[e.coming]++;
                    num_long += e.active && e.coming == stage_t::done;
                }
            } else if (s != stage_t::done && (s != stage_t::open || e.active)) {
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
        /* density needs all crystals of the last band stage, they arrive soon */
        if (ready[stage_t::density] && (!coming[stage_t::density] || late)) {
            return stage_t::density;
        }
        /* new and moved crystals enter the device together, just before the bands */
        int num_ready = ready[stage_t::open] + ready[stage_t::move] + ready[stage_t::bands];
        /* these will come if we wait */
        int num_more = coming[stage_t::bands] + coming[stage_t::density] + ready[stage_t::density] + num_long;
        if (num_active_ < options_.max_active) {
            num_more += coming[stage_t::open];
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

    /// True if the host has memory for one more crystal.
    /** All crystals which were read are counted. The size of a crystal is known only after its setup: until then it is
     *  taken as large as the largest one, as 1/8 of the memory while only a few are known, and as one half of it before
     *  the first one is known: eight crystals with 50 atoms can need more than the memory of a module with GH200. */
    bool
    host_memory_left_locked() const
    {
        size_t unknown = num_known_ == 0   ? host_limit_ / 2
                         : num_known_ < 16 ? std::max(host_largest_, host_limit_ / 8)
                                           : host_largest_;
        size_t used    = (num_reading_ + 1) * unknown;
        for (auto& e : items_) {
            used += e.host_bytes ? e.host_bytes : unknown;
        }
        return used <= host_limit_ || (items_.empty() && num_reading_ == 0);
    }

    /// True if it is worth to prepare one more crystal.
    bool
    want_job_locked() const
    {
        if (no_more_jobs_ || stop_ || !host_memory_left_locked()) {
            return false;
        }
        int waiting = num_waiting_locked() + num_reading_;
        if (!stack_) {
            /* nobody else can feed a worker, but do not start more crystals than workers */
            return static_cast<int>(items_.size()) + num_reading_ < options_.num_workers;
        }
        /* a few crystals must be ready to replace those which leave */
        int ahead = std::max(options_.num_workers, num_active_ / 8);
        return waiting < ahead && (num_active_ < options_.max_active || waiting < options_.num_workers);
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
            e->coming  = e->crystal->coming_stage();
            e->queue   = counter_++;
            /* the stage is over, nobody else changes the crystal now */
            num_known_ += (e->host_bytes == 0 && e->crystal->host_bytes() != 0);
            e->host_bytes = e->crystal->host_bytes();
            host_largest_ = std::max(host_largest_, e->host_bytes);
            /* the wave-functions are gone from the device */
            if (!e->crystal->has_bands() && e->crystal->stage() != stage_t::open) {
                release_locked(*e);
            }
            if (e->crystal->stage() == stage_t::done) {
                num_finished_++;
                stats_.phase[phase_].num_done += !stop_;
                items_.remove_if([e](Item& i) { return &i == e; });
            }
        }
        admit_locked();
        update_phase_locked();
        cv_host_.notify_all();
        cv_device_.notify_all();
    }

    void
    worker()
    {
        omp_set_num_threads(options_.omp_threads);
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
            {
                std::unique_lock<std::mutex> lock(mutex_);
                while (true) {
                    if (finished_locked()) {
                        cv_host_.notify_all();
                        cv_device_.notify_all();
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
                    num_idle_++;
                    cv_device_.notify_all();
                    cv_host_.wait_for(lock, std::chrono::milliseconds(200));
                    num_idle_--;
                }
                if (item) {
                    item->in_work = true;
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
                } else {
                    no_more_jobs_ = true;
                    update_phase_locked();
                }
                cv_host_.notify_all();
                continue;
            }
            bool done{false};
            auto const start = clock_t::now();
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
                count_locked(&Stream_phase::host_busy, seconds_since(start));
            }
            put_back({item});
            if (!options_.print_profile) {
                timer.clear(1000);
            }
            if (done) {
                /* give the memory of the finished crystal back to the system */
                malloc_trim(size_t(64) << 20);
            }
        }
    }

    /// One line about the run up to now. Each band stage of a crystal is one of its SCF iterations.
    void
    print_progress()
    {
        auto const d = backend_->stats();
        std::lock_guard<std::mutex> lock(mutex_);
        double host{0};
        for (auto& p : stats_.phase) {
            host += p.host_busy;
        }
        std::printf("progress: %.2f s, %i crystals on the device, %i wait for it, %i finished, %lld SCF iterations, "
                    "device thread busy %.2f s, waits for the device %.2f s, host threads busy %.2f s, device memory "
                    "%.2f GB, largest %.2f GB, host memory %.2f GB, largest %.2f GB\n",
                    seconds_since(run_start_), num_active_, num_waiting_locked(), num_finished_,
                    static_cast<long long>(stats_.num_band_crystals), stats_.device_busy, d.seconds_waiting, host,
                    d.bytes_allocated * 1e-9, d.bytes_peak * 1e-9, process_memory("VmRSS:"), process_memory("VmHWM:"));
        std::fflush(stdout);
    }

    /// The only thread which touches the device.
    void
    device()
    {
        omp_set_num_threads(options_.num_device_threads);
        rt_graph::Timer timer(1);
        thread_rtgraph_timer()    = &timer;
        power::Profile::enabled() = false;
        std::stringstream warnings;
        rte::warning_stream() = &warnings;

        /* do not count the start of the backend */
        backend_->reset_stats();
        auto last_progress = clock_t::now();
        while (true) {
            std::vector<Item*> list;
            stage_t stage{stage_t::done};
            auto t0 = clock_t::now();
            {
                std::unique_lock<std::mutex> lock(mutex_);
                auto last = t0;
                while (true) {
                    if (finished_locked()) {
                        cv_host_.notify_all();
                        break;
                    }
                    stage = pick_device_locked(std::chrono::duration<double>(clock_t::now() - t0).count());
                    if (stage != stage_t::done) {
                        for (auto& e : items_) {
                            if (!e.in_work && e.crystal->stage() == stage && (stage != stage_t::open || e.active)) {
                                e.in_work = true;
                                e.coming  = stage_t::done;
                                list.push_back(&e);
                            }
                        }
                        break;
                    }
                    cv_device_.wait_for(lock, std::chrono::milliseconds(20));
                    count_idle_locked(seconds_since(last));
                    last = clock_t::now();
                }
            }
            if (list.empty()) {
                break;
            }
            t0                   = clock_t::now();
            double const waiting = backend_->stats().seconds_waiting;
            std::sort(list.begin(), list.end(), [](Item* a, Item* b) { return a->order < b->order; });
            std::vector<Crystal*> crystals;
            int num_problems{0};
            size_t max_work{0};
            {
                std::lock_guard<std::mutex> lock(mutex_);
                max_work = device_limit_ - std::min(device_limit_ - 1, device_used_);
            }
            for (auto e : list) {
                crystals.push_back(e->crystal.get());
                num_problems += e->crystal->num_band_problems();
            }
            {
                In_work w(crystals.size() == 1 ? crystals[0]->id() : std::string());
                if (stop_) {
                    for (auto c : crystals) {
                        c->cancel("stopped");
                    }
                    for (auto c : crystals) {
                        if (c->stage() == stage_t::close) {
                            Crystal::run_device(*backend_, stage_t::close, {c});
                        }
                    }
                } else {
                    Crystal::run_device(*backend_, stage, crystals, max_work);
                }
            }
            warnings.str("");
            warnings.clear();
            timer.clear(1000);
            double const seconds = seconds_since(t0);
            stats_.device_busy += seconds;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                count_locked(&Stream_phase::device_busy, seconds);
                count_locked(&Stream_phase::device_waiting, backend_->stats().seconds_waiting - waiting);
            }
            stats_.stage_seconds[to_string(stage)] += seconds;
            stats_.num_calls++;
            stats_.num_stacked += crystals.size();
            if (stage == stage_t::bands) {
                stats_.num_band_calls++;
                stats_.num_band_crystals += crystals.size();
                stats_.num_band_problems += num_problems;
                stats_.max_band_problems = std::max(stats_.max_band_problems, num_problems);
            }
            put_back(list);
            if (options_.progress > 0 && stage == stage_t::bands && seconds_since(last_progress) >= options_.progress) {
                last_progress = clock_t::now();
                print_progress();
            }
        }
        if (options_.progress > 0) {
            print_progress();
        }
        stats_.device = backend_->stats();
        backend_.reset();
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
            cv_host_.notify_all();
            cv_device_.notify_all();
        }
    }

  public:
    Stream(Stream_options const& options__, std::function<bool(Job&)> next__,
           std::function<void(Crystal const&)> done__, std::function<void(Crystal const&)> dropped__,
           std::atomic<bool> const& stop__)
        : options_(options__)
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
        run_start_   = t0;
        phase_start_ = t0;
        stats_.phase[phase_].begin = seconds_since_1970();

        size_t ram  = static_cast<size_t>(sysconf(_SC_PHYS_PAGES)) * static_cast<size_t>(sysconf(_SC_PAGE_SIZE));
        host_limit_ = options_.host_memory ? options_.host_memory : ram / 10 * 8;

        /* each worker would take most of the memory of a GPU for itself: only one worker can have its own */
        stack_ = options_.stack != Stream_options::stack_t::no ||
                 (options_.num_workers > 1 && options_.backend != "cpu");
        std::vector<std::thread> threads;
        std::atomic<bool> device_ready{false};
        if (stack_) {
            threads.emplace_back([&]() {
                guarded([&]() {
                    /* a GPU context belongs to the thread which works with it */
                    backend_ = make_backend(options_.backend);
                    if (backend_->name() == "cpu" && options_.stack != Stream_options::stack_t::yes) {
                        /* cores are the same for host and device stages, a queue between them would only cost time */
                        stack_ = false;
                        backend_.reset();
                    } else {
                        device_limit_ = options_.device_memory ? options_.device_memory : backend_->available();
                    }
                });
                device_ready = true;
                if (stack_ && !error_) {
                    guarded([&]() { device(); });
                }
            });
            while (!device_ready) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        if (!stack_) {
            device_limit_ = options_.device_memory ? options_.device_memory : host_limit_;
        }
        for (int i = 0; i < options_.num_workers; i++) {
            threads.emplace_back([&]() { guarded([&]() { worker(); }); });
        }
        for (auto& t : threads) {
            t.join();
        }
        if (error_) {
            std::rethrow_exception(error_);
        }
        stats_.wall = seconds_since(t0);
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
