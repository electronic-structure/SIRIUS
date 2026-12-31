/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file sirius.stream.cpp
 *
 *  \brief Compute a long list of crystals in one process, many of them at once.
 *
 *  The program is two processes: a small parent which only watches, and a child which computes. If a crystal kills the
 *  child, the parent writes it down as failed and starts a new child for the rest of the list.
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <csignal>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <thread>
#include <fcntl.h>
#include <malloc.h>
#include <sched.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include "core/json.hpp"
#include "radial/radial_table_cache.hpp"
#include "sirius_init.hpp"
#include "stacked/stream.hpp"

namespace fs = std::filesystem;
using json   = nlohmann::json;
using namespace sirius;
using namespace sirius::stacked;

namespace {

char const* const help_text = R"(sirius.stream - energies, forces, stress and relaxations for a long list of crystals

Usage:
  sirius.stream --input=LIST --output=RESULTS.jsonl [options]

LIST is one of
  file.jsonl   one JSON dictionary per line: the usual content of sirius.json plus
                 "id"    unique name of the crystal (default: line-N)
                 "task"  energy | relax_atoms | relax_cell (default: value of --task)
               instead of the content a line can have
                 "path"  name of an input file (relative to the folder of file.jsonl);
                         other keys of the line are then merged over the content of this file
               entries written by apps/prerelax are used: "relax_hint" (Hessian of a model for the relaxation),
               "prerelax" (a note, it goes to the results)
  folder       every subfolder with a file sirius.json and every *.json input in the folder itself;
               the id is the name of the subfolder or of the file
  file.json    a single input
Names of species files are relative to the folder of the file in which they are written.

RESULTS.jsonl gets one line per crystal as soon as it is finished:
  id, task, status ("ok", "not_converged", "failed"), reason (if not ok), energy [Ha], forces [Ha/bohr],
  stress [Ha/bohr^3], lattice_vectors [bohr], positions [fractional], magnetisation, num_scf_steps, timings [s], ...
If the file exists already, crystals which are in it are skipped: a stopped run is continued with the same command.
Ctrl-C (or SIGTERM) stops the run; unfinished relaxations are continued later from their last geometry.

Options:
  --task=NAME           default task: energy (default), relax_atoms, relax_cell
  --backend=NAME        cpu, cuda or auto (default: auto)
  --threads=N           number of host threads (default: all cores available to the process)
  --omp_threads=N       cores for the host work of one crystal; 0 (default): cores which have nothing else to do help
                        with large crystals, at most 16 for one of them; small crystals always have one
  --stack=yes|no|auto   do the band and density stages of all ready crystals together in one thread
                        (default auto: yes for a GPU, no for the CPU; always yes for a GPU and several threads)
  --device_threads=N    threads of this one thread if the backend is the CPU (default 1)
  --stacks=N            stacks which are in work on the device at the same time (default 2); each has its own thread and
                        its own part of the device memory; one for the rest of the run after a crystal which needs more
  --reserve_cores=yes|no
                        each device thread has a core of its own and there are as many host threads less (default no)
  --open_stack=yes|no   crystals enter and leave a stack before each step of the band solver and not only when all of
                        them are finished; the results are the same (default no)
  --max_active=N        most crystals on the device at once, all stacks together (default 512)
  --min_stack=X         compute bands when this part of the active crystals is ready (default 0.25)
  --max_wait=S          but do not let the device wait longer than S seconds while host threads are idle (default 1)
  --device_memory=GB    limit of the device memory (default: all that is free)
  --host_memory=GB      limit of the host memory (default: 80% of the memory which belongs to the cores)
  --table_dir=FOLDER    keep tables of radial integrals here and use them in the next run
  --set=SECTION.KEY=VALUE  change a parameter of all inputs, for example --set=parameters.density_tol=1e-9;
                        can be repeated
  --retry_failed        compute failed crystals again
  --overwrite           forget old results
  --no_watch            compute in this process (for debuggers)
  --progress=S          print the state every S seconds; crystals which are not finished at the end of the run are
                        written to RESULTS.jsonl.unfinished: size, SCF steps and timings
  --profile             print timers of each host thread at the end
  --quiet               print only the summary
  --help                this text
)";

struct Options
{
    std::string input;
    std::string output;
    std::string task{"energy"};
    std::string table_dir;
    std::vector<std::pair<std::string, json>> set;
    bool retry_failed{false};
    bool overwrite{false};
    bool watch{true};
    bool quiet{false};
    Stream_options stream;
};

[[noreturn]] void
bad_usage(std::string const& msg__)
{
    std::cerr << "sirius.stream: " << msg__ << std::endl << "Try sirius.stream --help" << std::endl;
    std::exit(2);
}

Options
parse_options(int argn__, char** argv__)
{
    Options o;
    cpu_set_t cpus;
    CPU_ZERO(&cpus);
    if (sched_getaffinity(0, sizeof(cpus), &cpus) == 0) {
        o.stream.num_workers = std::max(1, CPU_COUNT(&cpus));
    }
    for (int i = 1; i < argn__; i++) {
        std::string arg(argv__[i]);
        auto pos  = arg.find('=');
        auto key  = arg.substr(0, pos);
        bool has  = pos != std::string::npos;
        auto val  = has ? arg.substr(pos + 1) : std::string();
        auto need = [&]() {
            if (!has || val.empty()) {
                bad_usage(key + " needs a value: " + key + "=...");
            }
        };
        auto number = [&](bool zero_is_good = false) {
            need();
            size_t n{0};
            double x{0};
            try {
                x = std::stod(val, &n);
            } catch (std::exception const&) {
            }
            if (n != val.size() || !(x > 0 || (zero_is_good && x == 0))) {
                bad_usage("wrong value of " + key + ": " + val);
            }
            return x;
        };
        if (key == "--help" || key == "-h") {
            std::cout << help_text;
            std::exit(0);
        } else if (key == "--input") {
            need();
            o.input = val;
        } else if (key == "--output") {
            need();
            o.output = val;
        } else if (key == "--task") {
            need();
            try {
                get_job_task(val);
            } catch (std::exception const& e) {
                bad_usage(e.what());
            }
            o.task = val;
        } else if (key == "--backend") {
            need();
            o.stream.backend = val;
        } else if (key == "--threads") {
            o.stream.num_workers = std::max(1, static_cast<int>(number()));
        } else if (key == "--omp_threads") {
            o.stream.omp_threads = std::max(0, static_cast<int>(number(true)));
        } else if (key == "--stack") {
            using s = Stream_options::stack_t;
            std::map<std::string, s> const m{{"yes", s::yes}, {"no", s::no}, {"auto", s::automatic}};
            if (!m.count(val)) {
                bad_usage("--stack must be yes, no or auto");
            }
            o.stream.stack = m.at(val);
        } else if (key == "--device_threads") {
            o.stream.num_device_threads = std::max(1, static_cast<int>(number()));
        } else if (key == "--stacks") {
            o.stream.num_stacks = std::max(1, static_cast<int>(number()));
        } else if (key == "--reserve_cores") {
            if (val != "yes" && val != "no") {
                bad_usage("--reserve_cores must be yes or no");
            }
            o.stream.reserve_cores = val == "yes";
        } else if (key == "--open_stack") {
            if (val != "yes" && val != "no") {
                bad_usage("--open_stack must be yes or no");
            }
            o.stream.open_stack = val == "yes";
        } else if (key == "--max_active") {
            o.stream.max_active = std::max(1, static_cast<int>(number()));
        } else if (key == "--min_stack") {
            o.stream.min_stack = std::min(1.0, number(true));
        } else if (key == "--max_wait") {
            o.stream.max_wait = number(true);
        } else if (key == "--device_memory") {
            o.stream.device_memory = static_cast<size_t>(number() * (1 << 30));
        } else if (key == "--host_memory") {
            o.stream.host_memory = static_cast<size_t>(number() * (1 << 30));
        } else if (key == "--table_dir") {
            need();
            o.table_dir = val;
        } else if (key == "--set") {
            need();
            auto p = val.find('=');
            auto d = val.find('.');
            if (p == std::string::npos || d == std::string::npos || d > p) {
                bad_usage("--set needs SECTION.KEY=VALUE");
            }
            auto name = "/" + val.substr(0, d) + "/" + val.substr(d + 1, p - d - 1);
            auto text = val.substr(p + 1);
            auto v    = json::parse(text, nullptr, false);
            o.set.push_back({name, v.is_discarded() ? json(text) : v});
        } else if (key == "--retry_failed") {
            o.retry_failed = true;
        } else if (key == "--overwrite") {
            o.overwrite = true;
        } else if (key == "--no_watch") {
            o.watch = false;
        } else if (key == "--progress") {
            o.stream.progress = number();
        } else if (key == "--profile") {
            o.stream.print_profile = true;
        } else if (key == "--quiet") {
            o.quiet = true;
        } else {
            bad_usage("unknown option " + arg);
        }
    }
    if (o.input.empty()) {
        bad_usage("--input is missing");
    }
    if (o.output.empty()) {
        bad_usage("--output is missing");
    }
    if (!fs::exists(o.input)) {
        bad_usage("input " + o.input + " does not exist");
    }
    return o;
}

/// Append a line to a file in one system call.
void
append_line(std::string const& fname__, std::string line__)
{
    line__ += "\n";
    int fd = ::open(fname__.c_str(), O_WRONLY | O_APPEND | O_CREAT, 0644);
    if (fd < 0) {
        throw std::runtime_error("can't write to " + fname__ + ": " + std::strerror(errno));
    }
    size_t n{0};
    while (n < line__.size()) {
        auto k = ::write(fd, line__.data() + n, line__.size() - n);
        if (k < 0) {
            auto err = errno;
            if (err == EINTR) {
                continue;
            }
            ::close(fd);
            throw std::runtime_error("can't write to " + fname__ + ": " + std::strerror(err));
        }
        n += k;
    }
    ::close(fd);
}

void
append_result(std::string const& fname__, json const& result__)
{
    auto s = result__.dump(-1, ' ', false, json::error_handler_t::replace);
    /* some versions of the library put nested arrays on separate lines; line breaks in strings are escaped */
    s.erase(std::remove(s.begin(), s.end(), '\n'), s.end());
    append_line(fname__, s);
}

/// Names of crystals which are in the output already. The end of a line that was cut by a crash is repaired.
std::set<std::string>
finished_crystals(Options const& o__)
{
    std::set<std::string> result;
    std::ifstream in(o__.output);
    if (!in) {
        return result;
    }
    std::string line;
    bool cut{false};
    while (std::getline(in, line)) {
        cut    = in.eof();
        auto d = json::parse(line, nullptr, false);
        if (d.is_object() && d.contains("id") && d["id"].is_string()) {
            auto id = d["id"].get<std::string>();
            if (o__.retry_failed && d.value("status", std::string()) == "failed") {
                /* the last line about a crystal counts */
                result.erase(id);
            } else {
                result.insert(id);
            }
        }
    }
    in.close();
    if (cut) {
        append_line(o__.output, "");
    }
    return result;
}

/// Reads the list of crystals one by one.
class Job_reader
{
  private:
    Options const& options_;
    std::ifstream list_;
    fs::path list_folder_;
    int line_number_{0};
    std::deque<std::pair<std::string, fs::path>> files_;
    std::set<std::string> seen_;
    std::map<std::string, json> const& checkpoints_;

    void
    use_input(json dict__, fs::path const& folder__, Job& job__) const
    {
        for (auto key : {"id", "task", "path"}) {
            dict__.erase(key);
        }
        for (auto const& e : options_.set) {
            dict__[json::json_pointer(e.first)] = e.second;
        }
        if (dict__.contains("unit_cell") && dict__["unit_cell"].contains("atom_files")) {
            for (auto& e : dict__["unit_cell"]["atom_files"].items()) {
                auto f = e.value().get<std::string>();
                if (f.find("{") == std::string::npos) {
                    e.value() = (folder__ / f).lexically_normal().string();
                }
            }
        }
        job__.input = std::move(dict__);
        auto it     = checkpoints_.find(job__.id);
        if (it != checkpoints_.end() && job__.task != job_task_t::energy) {
            auto& uc = job__.input["unit_cell"];
            for (auto key : {"lattice_vectors", "lattice_vectors_scale", "atom_coordinate_units", "atoms"}) {
                uc[key] = it->second[key];
            }
        }
    }

    static job_task_t
    read_task(json const& task__)
    {
        /* numbers of the option --task of sirius.scf */
        if (task__.is_number_integer()) {
            switch (task__.get<int>()) {
                case 0: {
                    return job_task_t::energy;
                }
                case 5: {
                    return job_task_t::relax_atoms;
                }
                case 6: {
                    return job_task_t::relax_cell;
                }
            }
        }
        return get_job_task(task__.is_string() ? task__.get<std::string>() : task__.dump());
    }

    static json
    read_file(fs::path const& name__)
    {
        std::ifstream in(name__);
        if (!in) {
            throw std::runtime_error("can't open " + name__.string());
        }
        try {
            return json::parse(in);
        } catch (std::exception const& e) {
            throw std::runtime_error(name__.string() + " is not a correct JSON file: " + e.what());
        }
    }

    bool
    next_line(Job& job__)
    {
        std::string line;
        while (std::getline(list_, line)) {
            line_number_++;
            if (line.find_first_not_of(" \t\r") == std::string::npos) {
                continue;
            }
            job__      = Job();
            job__.id   = "line-" + std::to_string(line_number_);
            job__.task = get_job_task(options_.task);
            json dict;
            try {
                try {
                    dict = json::parse(line);
                } catch (std::exception const& e) {
                    /* try to find the name for the report */
                    auto p = line.find("\"id\"");
                    if (p != std::string::npos) {
                        auto p1 = line.find('"', line.find(':', p));
                        auto p2 = p1 == std::string::npos ? p1 : line.find('"', p1 + 1);
                        if (p2 != std::string::npos) {
                            job__.id = line.substr(p1 + 1, p2 - p1 - 1);
                        }
                    }
                    throw std::runtime_error("line " + std::to_string(line_number_) +
                                             " of the list is not a correct JSON dictionary: " + e.what());
                }
                if (!dict.is_object()) {
                    throw std::runtime_error("line " + std::to_string(line_number_) + " is not a JSON dictionary");
                }
                if (dict.contains("id")) {
                    job__.id = dict["id"].is_string() ? dict["id"].get<std::string>() : dict["id"].dump();
                }
                if (dict.contains("task")) {
                    job__.task = read_task(dict["task"]);
                }
                auto folder = list_folder_;
                if (dict.contains("path")) {
                    auto name = list_folder_ / dict["path"].get<std::string>();
                    if (fs::is_directory(name)) {
                        name /= "sirius.json";
                    }
                    auto over = dict;
                    for (auto key : {"id", "task", "path"}) {
                        over.erase(key);
                    }
                    dict = read_file(name);
                    dict.merge_patch(over);
                    folder = name.parent_path();
                }
                use_input(std::move(dict), folder, job__);
            } catch (std::exception const& e) {
                job__.error = e.what();
            }
            if (!seen_.insert(job__.id).second) {
                job__.id += " (line " + std::to_string(line_number_) + ")";
                job__.error = "there is another crystal with the same id";
            }
            return true;
        }
        return false;
    }

    bool
    next_file(Job& job__)
    {
        while (!files_.empty()) {
            auto f = files_.front();
            files_.pop_front();
            job__      = Job();
            job__.id   = f.first;
            job__.task = get_job_task(options_.task);
            try {
                auto dict = read_file(f.second);
                if (dict.is_object() && !dict.contains("unit_cell") &&
                    (dict.contains("pseudo_potential") || dict.contains("ground_state"))) {
                    /* species file or an output */
                    continue;
                }
                if (dict.contains("task")) {
                    job__.task = read_task(dict["task"]);
                }
                use_input(std::move(dict), f.second.parent_path(), job__);
            } catch (std::exception const& e) {
                job__.error = e.what();
            }
            return true;
        }
        return false;
    }

  public:
    Job_reader(Options const& options__, std::map<std::string, json> const& checkpoints__)
        : options_(options__)
        , checkpoints_(checkpoints__)
    {
        fs::path p(fs::absolute(options_.input));
        if (fs::is_directory(p)) {
            std::map<std::string, fs::path> files;
            for (auto const& e : fs::directory_iterator(p)) {
                if (e.is_directory() && fs::exists(e.path() / "sirius.json")) {
                    files[e.path().filename().string()] = e.path() / "sirius.json";
                }
            }
            for (auto const& e : fs::directory_iterator(p)) {
                if (e.is_regular_file() && e.path().extension() == ".json") {
                    auto id                                    = e.path().stem().string();
                    files[files.count(id) ? id + ".json" : id] = e.path();
                }
            }
            files_.assign(files.begin(), files.end());
        } else if (p.extension() == ".json") {
            auto id = p.stem() == "sirius" ? p.parent_path().filename().string() : p.stem().string();
            files_.push_back({id, p});
        } else {
            list_.open(p);
            list_folder_ = p.parent_path();
        }
    }

    bool
    next(Job& job__)
    {
        return list_.is_open() ? next_line(job__) : next_file(job__);
    }
};

std::atomic<bool> stop_requested{false};
int journal_fd{-1};

void
on_stop(int)
{
    if (stop_requested.exchange(true)) {
        _exit(130);
    }
}

/// Tell the parent which crystal was in work and die in the usual way.
void
on_crash(int sig__)
{
    char const* id = crystal_in_work();
    if (journal_fd >= 0 && id[0]) {
        char buf[300] = "crash ";
        std::strncat(buf, id, 256);
        std::strcat(buf, "\n");
        auto n = write(journal_fd, buf, std::strlen(buf));
        (void)n;
    }
    std::signal(sig__, SIG_DFL);
    std::raise(sig__);
}

std::string
journal_name(Options const& o__)
{
    return o__.output + ".journal";
}

std::string
checkpoint_name(Options const& o__)
{
    return o__.output + ".checkpoint";
}

/// Start, steady state and end of the run: the steady state is what a long list would give.
static void
print_phases(Stream_stats const& s__, Stream_options const& options__)
{
    auto percent = [](double x, double y) { return y > 0 ? 100 * x / y : 0.0; };
    int const n  = std::max(1, s__.num_stacks);
    std::printf("\n%-8s %8s %9s %10s | %9s %9s | %29s | %8s\n", "", "seconds", "finished", "per hour", "device",
                "device", "device idle, % of time", "threads");
    std::printf("%-8s %8s %9s %10s | %9s %9s | %9s %9s %9s | %8s\n", "", "", "", "", "thread, %", "works, %", "empty",
                "threads", "serial", "busy, %");
    char const* names[] = {"start", "steady", "end"};
    for (int i = 0; i < 3; i++) {
        auto const& p = s__.phase[i];
        std::printf("%-8s %8.1f %9i %10.0f | %9.0f %9.0f | %9.0f %9.0f %9.0f | %8.0f\n", names[i], p.seconds,
                    p.num_done, p.seconds > 0 ? p.num_done * 3600 / p.seconds : 0.0, percent(p.device_busy, p.seconds * n),
                    percent(p.device_waiting, p.seconds * n), percent(p.idle_empty, p.seconds * n),
                    percent(p.idle_threads, p.seconds * n), percent(p.idle_serial, p.seconds * n),
                    percent(p.host_busy, p.seconds * options__.num_workers));
    }
    std::printf("start: until two times as many crystals are finished as were in work at once; end: no crystals are "
                "left to replace "
                "finished ones\n"
                "device idle: empty - no crystal is ready for it; threads - all host threads are busy; serial - all "
                "crystals are in\n             their host part, but there are free host threads: more crystals at once "
                "would help\n");
    if (n > 1) {
        std::printf("all columns of the device are mean values of %i device threads: the device itself works more than the "
                    "second column says\n",
                    n);
    }
    auto const& p = s__.phase[Stream_stats::steady];
    if (p.num_done < s__.max_active || p.seconds < 5) {
        std::printf("NO STEADY STATE: the list or the time was too short, at least %i crystals must be finished\n",
                    3 * std::max(1, s__.max_active));
    } else {
        std::printf("steady state: %.0f crystals per hour\n", p.num_done * 3600 / p.seconds);
        /* for a comparison with other records of this machine */
        std::printf("time of the steady state: %.1f to %.1f (seconds since 1970)\n", p.begin, p.begin + p.seconds);
    }
    std::fflush(stdout);
}

/// Compute everything that is not in the output yet; if the list is not empty then only crystals from this list.
/** Returns 0 if all is done and 3 if it was stopped. */
int
compute(Options const& o__, std::set<std::string> const& only__)
{
    auto finished = finished_crystals(o__);

    std::map<std::string, json> checkpoints;
    {
        std::ifstream in(checkpoint_name(o__));
        std::string line;
        while (std::getline(in, line)) {
            auto d = json::parse(line, nullptr, false);
            if (d.is_object() && d.contains("id") && d.contains("unit_cell")) {
                checkpoints[d["id"].get<std::string>()] = d["unit_cell"];
            }
        }
    }

    journal_fd = ::open(journal_name(o__).c_str(), O_WRONLY | O_APPEND | O_CREAT | O_TRUNC, 0644);

    std::signal(SIGINT, on_stop);
    std::signal(SIGTERM, on_stop);
    for (int s : {SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT}) {
        std::signal(s, on_crash);
    }

    sirius::initialize(1);
    Radial_table_cache::enable(o__.table_dir);

    auto options = o__.stream;
    if (!only__.empty()) {
        /* one of these kills the process: go one by one to find it */
        options.num_workers = 1;
        options.max_active  = 1;
        options.stack       = Stream_options::stack_t::no;
    }

    int num_ok{0}, num_not_converged{0}, num_failed{0};
    {
        Job_reader reader(o__, checkpoints);

        auto next = [&](Job& job__) {
            while (reader.next(job__)) {
                if (finished.count(job__.id) || (!only__.empty() && !only__.count(job__.id))) {
                    continue;
                }
                auto line = "start " + job__.id + "\n";
                if (journal_fd >= 0) {
                    auto n = write(journal_fd, line.data(), line.size());
                    (void)n;
                }
                return true;
            }
            return false;
        };

        /* number of crystals, seconds of host work and the same times threads, by the largest number of atoms */
        std::map<int, std::array<double, 3>> host_work;

        auto done = [&](Crystal const& c__) {
            auto const& r = c__.result();
            append_result(o__.output, r);
            if (r.contains("size") && r.contains("host")) {
                int const na = r["size"]["atoms"].get<int>();
                int const c  = na <= 8 ? 8 : na <= 16 ? 16 : na <= 23 ? 23 : na <= 60 ? 60 : 0;
                double t     = r["host"]["seconds"].get<double>();
                auto& w      = host_work[c ? c : std::numeric_limits<int>::max()];
                w[0] += 1;
                w[1] += t;
                w[2] += t * r["host"]["threads"].get<double>();
            }
            auto status = r["status"].get<std::string>();
            num_ok += status == "ok";
            num_not_converged += status == "not_converged";
            num_failed += status == "failed";
            if (!o__.quiet) {
                std::stringstream s;
                s << std::setw(6) << num_ok + num_not_converged + num_failed << "  " << std::left << std::setw(24)
                  << c__.id() << " " << std::setw(13) << status;
                if (status == "failed") {
                    s << " " << r["reason"].get<std::string>();
                } else {
                    s << " " << std::right << std::fixed << std::setprecision(8) << std::setw(18)
                      << r["energy"].get<double>() << " Ha, " << r["num_scf_steps"] << " SCF steps, "
                      << std::setprecision(1) << r["timings"]["total"].get<double>() << " s";
                }
                s << "\n";
                std::cout << s.str() << std::flush;
            }
        };

        auto dropped = [&](Crystal const& c__) {
            if (options.progress > 0) {
                append_result(o__.output + ".unfinished", c__.result());
            }
            auto p = c__.checkpoint();
            if (!p.is_null()) {
                json d;
                d["id"]        = c__.id();
                d["unit_cell"] = p["unit_cell"];
                auto s         = d.dump();
                s.erase(std::remove(s.begin(), s.end(), '\n'), s.end());
                append_line(checkpoint_name(o__), s);
            }
        };

        auto s = run_stream(options, next, done, dropped, stop_requested);

        if (only__.empty()) {
            auto c = Radial_table_cache::counters();
            std::cout << std::fixed << std::setprecision(1) << (stop_requested ? "stopped" : "finished") << ": "
                      << num_ok << " ok, " << num_not_converged << " not converged, " << num_failed << " failed in "
                      << s.wall << " s, " << (num_ok + num_not_converged) * 3600 / s.wall << " crystals per hour\n";
            if (!host_work.empty()) {
                std::cout << "host work, threads for each crystal (seconds for each crystal), by the number of atoms:";
                for (auto const& e : host_work) {
                    auto const& w = e.second;
                    std::cout << (e.first == host_work.begin()->first ? " " : ", ");
                    if (e.first == std::numeric_limits<int>::max()) {
                        std::cout << "more";
                    } else {
                        std::cout << "up to " << e.first;
                    }
                    std::cout << ": " << w[2] / std::max(w[1], 1e-10) << " (" << w[1] / w[0] << ")";
                }
                std::cout << "\n";
            }
            std::cout << "largest number of crystals at once " << s.max_active;
            if (s.num_band_calls) {
                double n = s.num_band_calls;
                std::cout << ", average stack " << s.num_band_problems / n << " band problems ("
                          << s.num_band_crystals / n << " crystals) in " << s.num_band_calls << " calls, largest "
                          << s.max_band_problems
                          << (options.open_stack ? " (a call is one step of the open stack)" : "") << ", device busy "
                          << 100 * s.device_busy / (s.device_busy + s.device_idle + 1e-10) << "%";
                /* The device is the limit if the thread mostly waits for it (or for host threads); time outside of the
                 * backend is host work which keeps the device idle. */
                auto const& d = s.device;
                std::cout << std::setprecision(2) << "\ndevice thread" << (s.num_stacks > 1 ? "s" : "") << " ("
                          << s.num_stacks << "), seconds: idle " << s.device_idle << ", waiting for the device "
                          << d.seconds_waiting << ", starting work on the device " << d.seconds - d.seconds_waiting
                          << ", own work " << s.device_busy - d.seconds << "; ready but without a core "
                          << s.device_no_core << "\n  stages:";
                for (auto const& e : s.stage_seconds) {
                    std::cout << " " << e.first << " " << e.second;
                }
                std::cout << "\ndevice, per call of the band stage: launches " << d.num_device_calls / n << ", waits "
                          << d.num_waits / n << ", copies " << d.num_copies / n << ", MB to device "
                          << d.bytes_to_device / n / 1e6 << ", MB to host " << d.bytes_to_host / n / 1e6
                          << "; peak memory " << d.bytes_peak / 1e9 << " GB";
                double sum = d.seconds_between;
                for (auto const& e : d.work) {
                    sum += e.seconds;
                }
                if (sum > d.seconds_between) {
                    std::printf(
                            "\n%-14s %9s %7s %10s %10s %9s   seconds on the device, sum over the stacks: from the time "
                            "when the device is\n%-14s %9s %7s %10s %10s %9s   ready for a call to the end of its last "
                            "kernel",
                            "calls", "seconds", "share", "number", "jobs/call", "TFlop/s", "", "", "", "", "", "");
                    std::fflush(stdout);
                    for (size_t i = 0; i < d.work.size(); i++) {
                        auto const& e = d.work[i];
                        if (e.num_calls) {
                            std::printf("\n%-14s %9.2f %6.1f%% %10lld %10.1f %9.2f", to_string(static_cast<work_t>(i)),
                                        e.seconds, 100 * e.seconds / sum, static_cast<long long>(e.num_calls),
                                        static_cast<double>(e.num_jobs) / e.num_calls,
                                        e.flops / (e.seconds + 1e-30) * 1e-12);
                        }
                    }
                    std::printf("\n%-14s %9.2f %6.1f%%   the queue of a stack is empty", "between", d.seconds_between,
                                100 * d.seconds_between / sum);
                    std::fflush(stdout);
                }
                if (d.num_eig_queries) {
                    std::printf("\neigen-solver, seconds of the device threads: %.2f in %lld questions for the size of "
                                "the work "
                                "space, %.2f in calls of the library, %.2f in waiting for the results",
                                d.seconds_eig_queries, static_cast<long long>(d.num_eig_queries), d.seconds_eig_library,
                                d.seconds_eig_waiting);
                    for (size_t i = 0; i < d.eig.size(); i++) {
                        auto const& e = d.eig[i];
                        if (e.num_calls) {
                            std::printf("\n  n up to %-10s %9lld calls %11lld matrices %8.1f in a batch %7lld at most "
                                        "%9lld alone",
                                        i + 1 < d.eig.size() ? std::to_string(d.eig_sizes[i]).c_str() : "any",
                                        static_cast<long long>(e.num_calls), static_cast<long long>(e.num_matrices),
                                        static_cast<double>(e.num_matrices) / e.num_calls,
                                        static_cast<long long>(e.largest), static_cast<long long>(e.num_alone));
                        }
                    }
                    std::fflush(stdout);
                }
                if (s.united > 0) {
                    std::cout << std::setprecision(1) << "\none stack after " << s.united
                              << " s: a crystal needed more than its part of the device memory";
                }
            }
            /* something was wrong, also if all crystals are fine in the end */
            if (s.num_repeated) {
                std::cout << "\nREPEATED after an error: " << s.num_repeated << " crystals, first " << s.first_repeated;
            }
            if (s.device.num_eig_repeated || s.device.num_eig_bad_input) {
                std::cout << "\nEIGEN-SOLVER: " << s.device.num_eig_repeated << " matrices were repeated one by one, "
                          << s.device.num_eig_failed << " of them failed again, " << s.device.num_eig_host
                          << " of them solved on the host, " << s.device.num_eig_bad_input
                          << " contained infinite numbers or NaNs; first: " << s.device.first_eig_repeated;
            }
            std::cout << std::flush;
            if (s.num_band_calls) {
                print_phases(s, options);
            }
            rusage u;
            if (getrusage(RUSAGE_SELF, &u) == 0) {
                auto seconds = [](timeval const& t) { return t.tv_sec + 1e-6 * t.tv_usec; };
                std::cout << "\nhost: " << std::setprecision(1) << seconds(u.ru_utime) << " s in the program, "
                          << seconds(u.ru_stime) << " s in the operating system, " << u.ru_minflt << " page faults, "
                          << u.ru_nivcsw << " times a thread had to give up its core"
                          << "\nhost memory: largest " << u.ru_maxrss / 1048576.0 << " GB, estimate for the crystals "
                          << s.host_estimate / 1073741824.0 << " GB, limit " << s.host_limit / 1073741824.0
                          << " GB; free memory was given back " << s.num_trims << " times because it was short";
            }
            std::cout << "\nradial tables: " << c[2] << " computed, " << c[1] << " read from disk, " << c[0]
                      << " reused" << std::endl;
        }
    }
    sirius::finalize(true, false);
    if (stop_requested) {
        return 3;
    }
    return 0;
}

struct Journal
{
    std::set<std::string> started;
    std::string crashed;
};

Journal
read_journal(Options const& o__)
{
    Journal j;
    std::ifstream in(journal_name(o__));
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("start ", 0) == 0) {
            j.started.insert(line.substr(6));
        }
        if (line.rfind("crash ", 0) == 0) {
            j.crashed = line.substr(6);
        }
    }
    return j;
}

pid_t child_pid{0};

void
forward_signal(int sig__)
{
    if (child_pid > 0) {
        kill(child_pid, sig__);
    }
}

/// Start children until the list is finished.
int
watch(Options const& o__)
{
    /* Ctrl-C goes to the child directly */
    std::signal(SIGINT, SIG_IGN);
    std::signal(SIGTERM, forward_signal);

    std::set<std::string> suspects;
    while (true) {
        std::cout << std::flush;
        auto parent = getpid();
        child_pid   = fork();
        if (child_pid < 0) {
            std::cerr << "sirius.stream: can't start a process: " << std::strerror(errno) << std::endl;
            return 1;
        }
        if (child_pid == 0) {
            prctl(PR_SET_PDEATHSIG, SIGTERM);
            if (getppid() != parent) {
                _exit(1);
            }
            int code{1};
            try {
                code = compute(o__, suspects);
            } catch (std::exception const& e) {
                std::cerr << "sirius.stream: " << e.what() << std::endl;
            }
            std::cout << std::flush;
            _exit(code);
        }
        int status{0};
        while (waitpid(child_pid, &status, 0) < 0 && errno == EINTR) {
        }
        child_pid = 0;
        if (WIFEXITED(status)) {
            int code = WEXITSTATUS(status);
            if (code == 0 && !suspects.empty()) {
                suspects.clear();
                continue;
            }
            if (code == 0) {
                std::error_code ec;
                fs::remove(journal_name(o__), ec);
                fs::remove(checkpoint_name(o__), ec);
            }
            return code;
        }
        /* the child was killed by a signal */
        int sig       = WTERMSIG(status);
        auto j        = read_journal(o__);
        auto finished = finished_crystals(o__);
        std::set<std::string> in_work;
        for (auto const& id : j.started) {
            if (!finished.count(id)) {
                in_work.insert(id);
            }
        }
        std::string culprit;
        if (in_work.count(j.crashed)) {
            culprit = j.crashed;
        } else if (in_work.size() == 1) {
            culprit = *in_work.begin();
        }
        if (in_work.empty()) {
            std::cerr << "sirius.stream: stopped by signal " << sig << " (" << strsignal(sig) << ")" << std::endl;
            return 1;
        }
        if (!culprit.empty()) {
            json r;
            r["id"]     = culprit;
            r["status"] = "failed";
            r["reason"] = std::string("the calculation was killed by signal ") + std::to_string(sig) + " (" +
                          strsignal(sig) + ")" + (sig == SIGKILL ? ", probably not enough memory" : "");
            append_result(o__.output, r);
            suspects.erase(culprit);
            std::cout << "        " << culprit << " failed: " << r["reason"].get<std::string>() << std::endl;
        } else {
            std::cout << "        killed by signal " << sig << ", " << in_work.size()
                      << " crystals in work will be repeated one by one" << std::endl;
            suspects = in_work;
        }
    }
}

} // namespace

/// Keep freed memory in the program.
/** By default glibc returns large arrays to the operating system and gets them back again and again. All threads of the
 *  program share one lock for that. SIRIUS_STACKED_MALLOC=default switches this off to measure the difference: then free memory is
 *  also given back after each crystal and not only when the memory of the host gets short. */
static bool
keep_memory()
{
    auto e = std::getenv("SIRIUS_STACKED_MALLOC");
    if (e && std::string(e) == "default") {
        return false;
    }
    /* the largest value that glibc accepts */
    mallopt(M_MMAP_THRESHOLD, 32 << 20);
    mallopt(M_TRIM_THRESHOLD, 1 << 30);
    return true;
}

/// OpenMP threads without work must sleep at once and not spin: the next crystal of another worker needs their cores.
/** The library reads its environment before main(), therefore the program starts itself again. */
void
let_threads_sleep(char** argv__)
{
    for (auto name : {"OMP_WAIT_POLICY", "GOMP_SPINCOUNT", "KMP_BLOCKTIME"}) {
        if (std::getenv(name)) {
            return;
        }
    }
    std::error_code ec;
    auto const path = fs::read_symlink("/proc/self/exe", ec);
    if (!ec && setenv("OMP_WAIT_POLICY", "passive", 1) == 0) {
        execv(path.c_str(), argv__);
    }
    /* without this the results are the same */
}

int
main(int argn, char** argv)
{
    let_threads_sleep(argv);
    auto o               = parse_options(argn, argv);
    o.stream.trim_memory = !keep_memory();
    try {
        auto folder = fs::absolute(o.output).parent_path();
        fs::create_directories(folder);
        if (o.overwrite) {
            for (auto const& f : {o.output, journal_name(o), checkpoint_name(o), o.output + ".unfinished"}) {
                fs::remove(f);
            }
        }
        return o.watch ? watch(o) : compute(o, {});
    } catch (std::exception const& e) {
        std::cerr << "sirius.stream: " << e.what() << std::endl;
        return 1;
    }
}
