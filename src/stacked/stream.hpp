/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file stream.hpp
 *
 *  \brief Endless stream of crystals through one device and a few host threads.
 */

#ifndef __STACKED_STREAM_HPP__
#define __STACKED_STREAM_HPP__

#include <array>
#include <atomic>
#include <functional>
#include <map>
#include <string>
#include "stacked/crystal.hpp"

namespace sirius::stacked {

struct Stream_options
{
    /// "cpu", "cuda" or "auto".
    std::string backend{"auto"};
    /// Number of host threads, each works on one crystal at a time.
    int num_workers{1};
    /// Threads of the device stages if the backend is the CPU and the crystals are stacked.
    int num_device_threads{1};
    /// If true, one thread does the device stages of all crystals which are ready together; if false, each worker does
    /// them alone for its crystal. The second way is good only for the CPU backend.
    enum class stack_t
    {
        no,
        yes,
        automatic
    };
    /// automatic: yes for a GPU, no for the CPU.
    stack_t stack{stack_t::automatic};
    /// Number of stacks which are in work at the same time.
    /** Each has its own thread, its own backend and an equal share of the device memory, and a crystal stays with one of
     *  them. The device works on one stack while the threads of the others prepare launches. A crystal which needs more
     *  than such a share waits until the device is empty, then there is one stack for the rest of the run.
     *  Two were 22% faster than one on a GH200 (512 crystals of 1 to 5 atoms, 72 host threads). */
    int num_stacks{2};
    /// Each device thread gets a core of its own, and there are as many workers less.
    /** Not measured yet. */
    bool reserve_cores{false};
    /// Upper limit for the number of crystals on the device; the memory of the device or of the host can be the limit before.
    /** On a GH200 512 were 18% faster than 256 with one stack; 1024 were 3% faster than 512 with two stacks. */
    int max_active{512};
    /// Crystals enter and leave a stack before each step of the band solver, not only when the whole stack is finished.
    /** Results are the same. Most problems need 1 to 3 steps, some up to 20: a closed stack makes most of its steps
     *  with few problems. On four GH200 6% more crystals per hour (16384 crystals of 1 to 5 atoms),
     *  but three differences of energies are not explained yet, therefore off. */
    bool open_stack{false};
    /// Limit of the device memory in bytes, 0: what the backend reports as available.
    size_t device_memory{0};
    /// Limit of the (estimated) host memory, 0: 80% of the memory of the NUMA nodes of this process.
    size_t host_memory{0};
    /// Give free memory back to the operating system after each crystal and not only when it becomes short.
    /** This was the rule before. It empties the free memory of all threads, which then have to get it again page by page:
     *  most of the page faults of a long run came from here. */
    bool trim_memory{false};
    /// Policy of the stacks: bands are computed when this part of the active crystals is ready. A small number
    /// gives smaller stacks, a large one lets the device wait for the host. One quarter was 8% faster than one half in a
    /// single comparison on a GH200 (256 crystals, 72 host threads).
    double min_stack{0.25};
    /// The device does not wait longer than this (seconds) if there are idle host threads. If all host threads are busy
    /// a wait costs nothing, then it can be 10 times longer.
    double max_wait{1.0};
    /// Threads per worker in OpenMP regions, 0: cores without work help with crystals which are large enough.
    /** Large crystals need so much memory that only a few of them fit. Small ones always have one thread. The sums of
     *  several threads have other rounding errors than those of one thread. */
    int omp_threads{0};
    /// Print the state of the run after so many seconds, 0: never.
    double progress{0};
    /// Collect timers of the profiler from all threads and print them at the end.
    bool print_profile{false};
};

/// What happened in one part of a run.
struct Stream_phase
{
    /* start, in seconds since 1970 */
    double begin{0};
    double seconds{0};
    int num_done{0};
    /* seconds of the device threads (sum) in their stages and in waiting for the device in them */
    double device_busy{0};
    double device_waiting{0};
    /* seconds in which a device thread had no work, because
        - there was no crystal ready for the device: start-up or end;
        - all host threads were busy: more or faster threads would help;
        - the crystals were in their host part, which is serial, and some threads had nothing to do: more crystals at
          once would help */
    double idle_empty{0};
    double idle_threads{0};
    double idle_serial{0};
    /* sum over the host threads, counted when the work is finished */
    double host_busy{0};
};

struct Stream_stats
{
    int num_done{0};
    int num_failed{0};
    /* crystals with work of the device that was repeated after an error, and the first of these errors */
    int num_repeated{0};
    std::string first_repeated;
    /* calls of the device stages and the sum of the number of crystals in them */
    int64_t num_calls{0};
    int64_t num_stacked{0};
    /* the same for the band stage, and the sum of the number of eigenvalue problems (k-points times spins) */
    int64_t num_band_calls{0};
    int64_t num_band_crystals{0};
    int64_t num_band_problems{0};
    int max_band_problems{0};
    /* number of device threads; their seconds without and with work */
    int num_stacks{0};
    /* seconds after the start when a single stack got the whole device for a large crystal, 0: this was not necessary */
    double united{0};
    double device_idle{0};
    double device_busy{0};
    /* seconds in which a device thread was ready to go on, but another thread had its core */
    double device_no_core{0};
    double wall{0};
    int max_active{0};
    /* how often free memory was given back because it was short */
    int num_trims{0};
    /* limit of the host memory and the estimate for all crystals in work, largest value */
    size_t host_limit{0};
    size_t host_estimate{0};
    /* counters of the device (sum of all backends); empty if each worker has its own backend */
    Backend_stats device;
    /* seconds of the device thread in its stages, by the name of the stage */
    std::map<std::string, double> stage_seconds;
    /* start: until two times as many crystals are finished as were on the device at once; end: from the moment when there are no
       crystals to replace the finished ones; between them is the steady state, if the list is long enough */
    enum phase_t
    {
        start,
        steady,
        end
    };
    std::array<Stream_phase, 3> phase;
};

/// Compute all crystals which next__() returns.
/** \param next__    Gets the next job, returns false if there are no more jobs. Called from one thread at a time.
 *  \param done__    Receives the finished crystal. Called from one thread at a time.
 *  \param stop__    If it becomes true, crystals in work are dropped (dropped__ is called for them) and the function
 *                   returns.
 */
Stream_stats
run_stream(Stream_options const& options__, std::function<bool(Job&)> next__,
           std::function<void(Crystal const&)> done__, std::function<void(Crystal const&)> dropped__,
           std::atomic<bool> const& stop__);

/// Name of the crystal which the calling thread is working on; empty if there is none or many of them.
/** It is safe to call this function from a signal handler. */
char const*
crystal_in_work() noexcept;

} // namespace sirius::stacked

#endif
