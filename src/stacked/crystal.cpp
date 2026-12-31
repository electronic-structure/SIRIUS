/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file crystal.cpp
 *
 *  \brief Ground state or relaxation of one crystal, cut into host and device stages.
 */

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <numeric>
#include "core/json.hpp"
#include "core/rte/rte.hpp"
#include "function3d/make_periodic_function.hpp"
#include "hamiltonian/diagonalize.hpp"
#include "stacked/crystal.hpp"
#include "symmetry/symmetrize_field4d.hpp"

namespace sirius::stacked {

job_task_t
get_job_task(std::string name__)
{
    for (auto& c : name__) {
        c = (c == ' ' || c == '-') ? '_' : static_cast<char>(std::tolower(c));
    }
    if (name__ == "energy" || name__ == "scf") {
        return job_task_t::energy;
    }
    if (name__ == "relax_atoms") {
        return job_task_t::relax_atoms;
    }
    if (name__ == "relax_cell") {
        return job_task_t::relax_cell;
    }
    throw std::runtime_error("unknown task \"" + name__ + "\", must be one of energy, relax_atoms, relax_cell");
}

static std::string
to_string(job_task_t task__)
{
    switch (task__) {
        case job_task_t::energy: {
            return "energy";
        }
        case job_task_t::relax_atoms: {
            return "relax_atoms";
        }
        default: {
            return "relax_cell";
        }
    }
}

std::string
to_string(stage_t stage__)
{
    switch (stage__) {
        case stage_t::host: {
            return "host";
        }
        case stage_t::open: {
            return "open";
        }
        case stage_t::bands: {
            return "bands";
        }
        case stage_t::density: {
            return "density";
        }
        case stage_t::fetch: {
            return "fetch";
        }
        case stage_t::move: {
            return "move";
        }
        case stage_t::close: {
            return "close";
        }
        default: {
            return "done";
        }
    }
}

/// Adds the time of a scope to one of the timers of a crystal.
class Crystal::Timer
{
  private:
    double& t_;
    clock_t::time_point t0_{clock_t::now()};

  public:
    Timer(Crystal& c__, std::string const& name__)
        : t_(c__.timers_[name__])
    {
    }
    ~Timer()
    {
        t_ += std::chrono::duration<double>(clock_t::now() - t0_).count();
    }
};

/// Density and wave-functions as lists of plane-waves.
struct Crystal::Saved_state
{
    struct K
    {
        r3::vector<double> vk;
        std::vector<r3::vector<int>> gvec;
        /* plane-waves, bands, spins */
        mdarray<std::complex<double>, 3> wf;
        std::vector<double> energy;
    };
    double omega{0};
    std::vector<r3::vector<int>> gvec;
    std::vector<std::vector<std::complex<double>>> f;
    std::vector<mdarray<std::complex<double>, 3>> density_matrix;
    std::vector<mdarray<std::complex<double>, 3>> occ_local;
    std::vector<mdarray<std::complex<double>, 3>> occ_nonlocal;
    std::vector<K> kpoints;
    std::unique_ptr<Compact_mixer> mixer;
};

struct Crystal::Past_point
{
    Geometry geometry;
    /* components of the density multiplied by the volume, without the density of free atoms */
    std::vector<std::vector<std::complex<double>>> f;
    std::vector<std::vector<std::complex<double>>> density_matrix;
};

/* ---------------------------------------------- checks of the input ---------------------------------------------- */

static void
check_species(std::string const& label__, std::string const& fname__)
{
    if (fname__.find("{") != std::string::npos) {
        return;
    }
    std::error_code ec;
    if (!std::filesystem::is_regular_file(fname__, ec)) {
        throw std::runtime_error("species file of " + label__ + " is not found: " + fname__);
    }
}

std::string
check_input(nlohmann::json const& input__)
{
    try {
        if (!input__.is_object() || !input__.contains("unit_cell")) {
            return "no unit_cell section in the input";
        }
        auto const& uc = input__.at("unit_cell");
        auto lv        = uc.at("lattice_vectors").get<std::vector<std::vector<double>>>();
        double scale   = uc.value("lattice_vectors_scale", 1.0);
        if (lv.size() != 3) {
            return "wrong number of lattice vectors";
        }
        Geometry g;
        for (int i : {0, 1, 2}) {
            if (lv[i].size() != 3) {
                return "wrong size of a lattice vector";
            }
            for (int x : {0, 1, 2}) {
                g.lattice(x, i) = lv[i][x] * scale;
                if (!std::isfinite(g.lattice(x, i))) {
                    return "lattice vector is not a finite number";
                }
            }
        }
        double omega = std::abs(g.lattice.det());
        if (!(omega > 1)) {
            return "volume of the unit cell is " + std::to_string(omega) + " bohr^3";
        }
        double to_au{0};
        auto units = uc.value("atom_coordinate_units", std::string("lattice"));
        if (units == "au") {
            to_au = 1;
        } else if (units == "A") {
            to_au = 1 / bohr_radius;
        } else if (units != "lattice") {
            return "unknown atom_coordinate_units " + units;
        }
        auto inv = inverse(g.lattice);
        std::vector<std::string> labels;
        for (auto const& e : uc.at("atom_types")) {
            auto label = e.get<std::string>();
            if (!uc.at("atom_files").contains(label)) {
                return "no species file for " + label;
            }
            if (!uc.at("atoms").contains(label)) {
                return "no atoms of type " + label;
            }
            check_species(label, uc.at("atom_files").at(label).get<std::string>());
            for (auto const& a : uc.at("atoms").at(label)) {
                if (!a.is_array() || (a.size() != 3 && a.size() != 6)) {
                    return "position of " + label + " must have 3 or 6 numbers";
                }
                r3::vector<double> p;
                for (size_t x = 0; x < a.size(); x++) {
                    if (!a[x].is_number() || !std::isfinite(a[x].get<double>())) {
                        return "position of atom " + std::to_string(labels.size() + 1) + " (" + label +
                               ") is not a finite number";
                    }
                    if (x < 3) {
                        p[x] = a[x].get<double>();
                    }
                }
                g.positions.push_back(to_au != 0 ? dot(inv, p * to_au) : p);
                labels.push_back(label);
            }
        }
        if (labels.empty()) {
            return "there are no atoms";
        }
        int ia{0}, ja{0};
        double d = shortest_distance(g, ia, ja);
        if (d < 0.7) {
            std::stringstream s;
            s << "atoms " << ia + 1 << " (" << labels[ia] << ") and " << ja + 1 << " (" << labels[ja]
              << ") overlap, distance is " << d << " bohr";
            return s.str();
        }
    } catch (std::exception const& e) {
        return std::string("wrong input: ") + e.what();
    }
    return "";
}

Host_memory
estimate_host_memory(Simulation_context const& ctx__, K_point_set const& kset__, bool single__)
{
    size_t nr   = ctx__.spfft<double>().local_slice_size();
    size_t ng   = ctx__.gvec().count();
    size_t nmag = ctx__.num_mag_dims() + 1;
    size_t hist = ctx__.cfg().mixer().max_history();
    /* functions on the fine grid: density, potential, their parts, work arrays; history of the mixer in G-space */
    size_t bytes = nr * sizeof(double) * (12 * nmag + 16) + ng * 16 * (2 * hist * nmag + 20 * nmag);
    size_t nproj = ctx__.unit_cell().num_ps_atomic_wf().first * (ctx__.hubbard_correction() ? 1 : 0);
    size_t largest{0};
    for (int iat = 0; iat < ctx__.unit_cell().num_atom_types(); iat++) {
        auto& type = ctx__.unit_cell().atom_type(iat);
        size_t nbf = type.mt_basis_size();
        nproj += nbf * type.num_atoms();
        /* on the host sums with the augmentation charges are computed without this matrix, see Augmentation_sum */
        if (type.augment() && ctx__.processing_unit() != device_t::CPU) {
            size_t q = nbf * (nbf + 1) / 2 * ng * sizeof(double) * 2;
            bytes += q;
            largest = std::max(largest, q);
        }
        bytes += 3 * type.num_atoms() * ng * 16 / 10;
    }
    /* temporary arrays of the augmentation, forces and stress */
    bytes += largest * nmag;

    size_t num_gk{0};
    for (int ik = 0; ik < kset__.num_kpoints(); ik++) {
        num_gk += kset__.get<double>(ik)->num_gkvec();
    }
    Host_memory r;
    if (single__) {
        size_t nwf = ctx__.num_bands() * ctx__.num_spins();
        bytes += num_gk * 16 *
                         (nwf + nproj + ctx__.unit_cell().num_atoms() + ctx__.unit_cell().num_ps_atomic_wf().first) +
                 num_gk * 100;
    } else {
        auto m = Crystal_bands::device_memory(ctx__, kset__);
        /* measured: projectors of each atom type and phases of the atoms, tables of the k-points */
        r.stored         = m.projectors + num_gk * 300;
        r.wave_functions = m.wave_functions;
        if (ctx__.hubbard_correction()) {
            /* the occupation matrix needs them in each iteration */
            r.stored += r.wave_functions;
            r.wave_functions = 0;
        }
    }
    /* measured: tables, small arrays and what the memory pool keeps */
    r.stored += bytes + bytes / 2 + (size_t(30) << 20);
    return r;
}

/* ------------------------------------------------- state machine ------------------------------------------------- */

/// Points of the real-space grid for the density. The setup needs this number, therefore it is taken from the input.
static double
estimate_grid_points(nlohmann::json const& input__)
{
    try {
        auto const& uc = input__.at("unit_cell");
        r3::matrix<double> a;
        for (int i : {0, 1, 2}) {
            for (int x : {0, 1, 2}) {
                a(x, i) = uc.at("lattice_vectors").at(i).at(x).get<double>();
            }
        }
        double const scale = uc.value("lattice_vectors_scale", 1.0);
        double const omega = std::abs(a.det()) * scale * scale * scale;
        /* a box around the sphere of G-vectors */
        double const points = omega * std::pow(input__.at("parameters").at("pw_cutoff").get<double>() / pi, 3);
        return std::isfinite(points) ? points : 0;
    } catch (nlohmann::json::exception const&) {
        /* the setup will report what is wrong */
        return 0;
    }
}

Crystal::Crystal(Job job__)
    : job_(std::move(job__))
    , start_(clock_t::now())
    , ready_since_(clock_t::now())
{
    result_["id"]     = job_.id;
    result_["task"]   = to_string(job_.task);
    result_["status"] = "failed";
    history_          = nlohmann::json::array();
    num_grid_points_  = estimate_grid_points(job_.input);
    if (job_.input.is_object()) {
        /* entries of apps/prerelax, not known to the simulation context */
        if (job_.task != job_task_t::energy && job_.input.contains("relax_hint")) {
            relax_hint_ = job_.input["relax_hint"];
        }
        if (job_.input.contains("prerelax")) {
            result_["prerelax"] = job_.input["prerelax"];
            if (result_["prerelax"].is_object()) {
                result_["prerelax"].erase("original");
            }
        }
        if (job_.input.contains("relax_start") && job_.input["relax_start"].is_object()) {
            auto const& in                   = job_.input["relax_start"];
            relax_start_.loose_scf           = in.value("loose_scf", false);
            relax_start_.mixer_history       = in.value("mixer_history", false);
            relax_start_.extrapolate_density = in.value("extrapolate_density", false);
            relax_start_.move_density        = relax_start_.extrapolate_density || in.value("move_density", false);
            relax_start_.saved_density       = in.value("saved_density", false);
        }
        job_.input.erase("relax_start");
        job_.input.erase("relax_hint");
        job_.input.erase("prerelax");
    }
}

Crystal::~Crystal()
{
    destroy_context();
}

int
Crystal::useful_host_threads() const
{
    /* Threads need some work, and small crystals keep all threads busy by their number. More than 16 threads do not make
     * the work of one crystal faster. */
    double const points_per_thread{1e5};
    return static_cast<int>(std::min(16.0, std::max(1.0, num_grid_points_ / points_per_thread)));
}

void
Crystal::count_host_threads(int num_threads__, double seconds__)
{
    host_seconds_ += seconds__;
    host_thread_seconds_ += num_threads__ * seconds__;
    result_["host"] = {{"seconds", host_seconds_},
                       {"threads", host_thread_seconds_ / std::max(host_seconds_, 1e-10)}};
}

stage_t
Crystal::coming_stage() const
{
    if (stage_ != stage_t::host || failed_) {
        return stage_t::done;
    }
    switch (phase_) {
        case phase_t::setup: {
            return stage_t::open;
        }
        case phase_t::occupancies: {
            return stage_t::density;
        }
        case phase_t::potential: {
            return stage_t::bands;
        }
        case phase_t::fetch: {
            return stage_t::fetch;
        }
        default: {
            return stage_t::done;
        }
    }
}

size_t
Crystal::host_wave_functions() const
{
    bool const there = phase_ == phase_t::fetch || phase_ == phase_t::end_of_scf || phase_ == phase_t::rebuild ||
                       stage_ == stage_t::open;
    /* a new basis needs the old and the new ones; the starting functions of a new crystal are less */
    bool const twice = job_.task != job_task_t::energy && (stage_ != stage_t::open || num_relax_steps_);
    return there && !failed_ ? host_memory_.wave_functions * (twice ? 2 : 1) : 0;
}

int
Crystal::num_band_problems() const
{
    return kset_ ? kset_->num_kpoints() * ctx_->num_spinors() : 0;
}

void
Crystal::next(stage_t stage__, phase_t phase__)
{
    stage_       = stage__;
    phase_       = phase__;
    ready_since_ = clock_t::now();
}

void
Crystal::fail(std::string const& reason__)
{
    if (stage_ == stage_t::done) {
        return;
    }
    if (!failed_) {
        failed_           = true;
        result_["status"] = "failed";
        /* one line without the technical header of the exception */
        std::string s;
        for (auto c : reason__) {
            s += (c == '\n' || c == '\t') ? ' ' : c;
        }
        while (!s.empty() && s.back() == ' ') {
            s.pop_back();
        }
        result_["reason"] = s;
    }
    saved_.reset();
    next(this->has_bands() ? stage_t::close : stage_t::host, phase_t::finish);
}

void
Crystal::run_host()
{
    timers_["wait_host"] += std::chrono::duration<double>(clock_t::now() - ready_since_).count();
    try {
        switch (phase_) {
            case phase_t::setup: {
                setup();
                break;
            }
            case phase_t::occupancies: {
                occupancies();
                break;
            }
            case phase_t::potential: {
                potential();
                break;
            }
            case phase_t::fetch: {
                bands_->prepare_fetch();
                next(stage_t::fetch, phase_t::end_of_scf);
                break;
            }
            case phase_t::end_of_scf: {
                end_of_scf();
                if (bands_ && !failed_) {
                    bands_->release_host_wave_functions();
                }
                break;
            }
            case phase_t::rebuild: {
                rebuild();
                break;
            }
            case phase_t::finish: {
                finish();
                break;
            }
        }
    } catch (std::bad_alloc const&) {
        fail("not enough host memory");
    } catch (nlohmann::json::exception const& e) {
        fail(std::string("wrong content of the input or of a species file: ") + e.what());
    } catch (std::exception const& e) {
        fail(e.what());
    }
}

/// Reason why forces of a LAPW calculation can not be computed or nullptr.
/** The present code for these forces needs the matching coefficients which only the exact solver sets up (it crashes with
 *  the Davidson solver) and matrix products from ScaLAPACK. */
static char const*
no_lapw_forces(Simulation_context const& ctx__)
{
    if (!ctx__.full_potential()) {
        return nullptr;
    }
    if (ctx__.cfg().iterative_solver().type() != "exact") {
        return "LAPW forces are available only with the exact solver";
    }
#ifdef SIRIUS_SCALAPACK
    return nullptr;
#else
    return "LAPW forces are available only if SIRIUS is compiled with ScaLAPACK";
#endif
}

void
Crystal::create_context()
{
    auto& in = job_.input;
    /* the crystal is computed by one host thread, the device is used only through the backend */
    in["control"]["processing_unit"]     = "cpu";
    in["control"]["mpi_grid_dims"]       = {1, 1};
    in["control"]["verbosity"]           = 0;
    in["control"]["std_evp_solver_name"] = "lapack";
    in["control"]["gen_evp_solver_name"] = "lapack";
    in["control"]["save_rf"]             = false;
    in["control"]["fft_mode"]            = "serial";
    in["control"].erase("output");

    comm_ = std::make_unique<mpi::Communicator>(mpi::Communicator::self().duplicate());
    ctx_  = std::make_unique<Simulation_context>(in, *comm_);
    /* the engine makes them on the device; for all atoms they are as large as the wave-functions */
    ctx_->store_beta_projectors(false);

    auto& inp = ctx_->cfg().parameters();
    if (inp.gamma_point() && !(inp.ngridk()[0] * inp.ngridk()[1] * inp.ngridk()[2] == 1)) {
        throw std::runtime_error("this is not a Gamma-point calculation");
    }
    ctx_->initialize();

    /* a wrong number of electrons or bands ends with an endless search of the Fermi level */
    double ne   = ctx_->unit_cell().num_valence_electrons() - inp.extra_charge();
    double nmax = static_cast<double>(ctx_->num_bands()) * ctx_->max_occupancy() * ctx_->num_spinors();
    if (!(ne > 0) || ne > nmax + 1e-10) {
        std::stringstream s;
        s << "wrong number of electrons: " << ne << " electrons for " << ctx_->num_bands() << " bands which can hold "
          << nmax;
        throw std::runtime_error(s.str());
    }

    kset_ = std::make_unique<K_point_set>(*ctx_, inp.ngridk(), inp.shiftk(), ctx_->use_symmetry() && inp.use_ibz());
    dft_  = std::make_unique<DFT_ground_state>(*kset_);

    num_sym_start_ = ctx_->unit_cell().symmetry().size();
    basis_lattice_ = ctx_->unit_cell().lattice_vectors();
    if (!num_sym_first_) {
        num_sym_first_ = num_sym_start_;
    }
}

void
Crystal::destroy_context()
{
    bands_.reset();
    rho1_.reset();
    dft_.reset();
    kset_.reset();
    {
        /* FFT objects free MPI communicators */
        std::lock_guard<std::recursive_mutex> lock(mpi::comm_mutex());
        ctx_.reset();
    }
    comm_.reset();
}

void
Crystal::setup()
{
    Timer t(*this, "setup");

    if (!job_.error.empty()) {
        fail(job_.error);
        return;
    }
    auto err = check_input(job_.input);
    if (!err.empty()) {
        fail(err);
        return;
    }
    create_context();

    auto& p = ctx_->cfg().parameters();
    if (job_.task != job_task_t::energy && ctx_->full_potential() && job_.task == job_task_t::relax_cell) {
        throw std::runtime_error("stress is not available for LAPW, the cell can not be relaxed");
    }
    if (job_.task != job_task_t::energy && no_lapw_forces(*ctx_)) {
        throw std::runtime_error(no_lapw_forces(*ctx_));
    }
    if (job_.task != job_task_t::energy && ctx_->so_correction()) {
        throw std::runtime_error("forces and stress are not available with spin-orbit coupling");
    }
    max_iter_    = p.num_dft_iter();
    density_tol_ = p.density_tol();
    energy_tol_  = p.energy_tol();

    auto reason  = Crystal_bands::unsupported(*ctx_);
    host_memory_ = estimate_host_memory(*ctx_, *kset_, !reason.empty());
    if (!reason.empty()) {
        single_                  = true;
        result_["engine"]        = "single";
        result_["engine_reason"] = reason;
        dft_->initial_state();
        single_scf();
        return;
    }
    result_["engine"] = "stacked";

    device_memory_ = Crystal_bands::device_memory(*ctx_, *kset_);

    size_t num_pw{0};
    for (int ik = 0; ik < kset_->num_kpoints(); ik++) {
        num_pw += kset_->get<double>(ik)->num_gkvec();
    }
    /* what it needs, also known if the crystal is not finished */
    result_["size"] = {{"atoms", ctx_->unit_cell().num_atoms()},
                       {"kpoints", kset_->num_kpoints()},
                       {"spins", ctx_->num_spins()},
                       {"bands", ctx_->num_bands()},
                       {"plane_waves", num_pw / kset_->num_kpoints()},
                       {"device_stored_GB", device_memory_.stored() * 1e-9},
                       {"device_work_GB", device_memory_.work * 1e-9},
                       {"host_GB", host_memory_.stored * 1e-9},
                       {"host_wave_functions_GB", host_memory_.wave_functions * 1e-9}};

    dft_->density().initial_density();
    dft_->potential().generate(dft_->density(), ctx_->use_symmetry(), true, true);
    bands_ = std::make_unique<Crystal_bands>(*ctx_, *kset_);
    bands_->prepare_starting_functions();
    prepare_hamiltonian();
    if (job_.task != job_task_t::energy && relax_start_.loose_scf) {
        /* forces of the first point are not known yet, usually they are large */
        loose_          = true;
        relax_residual_ = 200;
    }
    begin_scf(ctx_->cfg().iterative_solver().energy_tolerance());
    next(stage_t::open, phase_t::occupancies);
}

/// Everything that the band solver needs from the present potential.
void
Crystal::prepare_hamiltonian()
{
    Hamiltonian0<double> H0(dft_->potential());
    bands_->prepare_potential(H0);
}

/// Tolerance of the band solver for the first SCF step after a move of atoms.
/** Later steps take it from the residual r of the density as r^2 / N. This residual is not known yet, but after a move it
 *  is close to the sum of forces before the move. */
double
Crystal::restart_tolerance() const
{
    if (!relax_start_.loose_scf) {
        return ctx_->cfg().iterative_solver().energy_tolerance();
    }
    double f = relax_residual_ * ctx_->cfg().vcsqnm().forces_tol();
    return std::min(ctx_->cfg().iterative_solver().energy_tolerance(), std::min(1e-4, std::max(1e-10, 0.3 * f * f)));
}

void
Crystal::begin_scf(double solver_tol__, std::unique_ptr<Compact_mixer> mixer__, std::vector<int> const& gvec_map__)
{
    auto& density = dft_->density();
    /* then SCF steps use only plane-wave coefficients of the output density and of the potential */
    pw_only_ = dft_->potential().pw_only() && density.mixer_restart(std::move(mixer__), gvec_map__);
    if (!pw_only_) {
        pw_only_ = density.mixer_init(ctx_->cfg().mixer(), dft_->potential().pw_only());
    }
    if (!rho1_) {
        rho1_ = std::make_unique<Density>(*ctx_);
    }
    iter_          = 0;
    eold_          = 0;
    rms_           = 0;
    rms_min_       = std::numeric_limits<double>::max();
    solver_tol_    = solver_tol__;
    scf_converged_ = false;

    scf_density_tol_ = density_tol_;
    scf_energy_tol_  = energy_tol_;
    if (loose_) {
        /* Errors of forces and stress are not larger than a few times the residual of the density. For an intermediate
         * point of a relaxation it is enough to keep them well below the target and below the forces which are
         * expected here: a step of the optimizer makes them about ten times smaller. */
        double tol       = 0.05 * ctx_->cfg().vcsqnm().forces_tol() * std::max(1.0, 0.1 * relax_residual_);
        scf_density_tol_ = std::max(density_tol_, std::min(1e-4, tol));
        scf_energy_tol_  = std::max(energy_tol_, scf_density_tol_);
    }
}

/// The whole SCF loop with the present code.
void
Crystal::single_scf()
{
    Timer t(*this, "single_scf");
    auto r = dft_->find(density_tol_, energy_tol_, ctx_->cfg().iterative_solver().energy_tolerance(), max_iter_, false);
    scf_converged_ = r["converged"].get<bool>();
    int n          = scf_converged_ ? r["num_scf_iterations"].get<int>() + 1 : max_iter_;
    num_scf_steps_ += n;
    if (!std::isfinite(dft_->total_energy())) {
        throw std::runtime_error("total energy is not a finite number");
    }
    next(stage_t::host, phase_t::end_of_scf);
}

void
Crystal::occupancies()
{
    Timer t(*this, "occupancies");

    for (int ik = 0; ik < kset_->num_kpoints(); ik++) {
        for (int is = 0; is < ctx_->num_spinors(); is++) {
            for (int j = 0; j < ctx_->num_bands(); j++) {
                if (!std::isfinite(kset_->get<double>(ik)->band_energy(j, is))) {
                    throw std::runtime_error("band energies are not finite numbers at SCF step " +
                                             std::to_string(iter_ + 1));
                }
            }
        }
    }
    ne_diff_ = kset_->find_band_occupancies<double>();
    next(stage_t::density, phase_t::potential);
}

/// Second half of an iteration in DFT_ground_state::find().
void
Crystal::potential()
{
    auto& density   = dft_->density();
    auto& potential = dft_->potential();
    auto& itso      = ctx_->cfg().iterative_solver();
    {
        Timer t(*this, "density_host");
        bands_->finish_valence(density);
        density.generate_from_smooth_valence(*kset_, ctx_->use_symmetry(), pw_only_);
    }
    {
        Timer t(*this, "mixer");
        e1_ = energy_potential(density, potential, pw_only_);
        copy(density, *rho1_, pw_only_);
        rms_ = density.mix();
    }

    double tol{rms_};
    if (ctx_->cfg().mixer().use_hartree()) {
        tol = rms_ * rms_ / std::max(1.0, ctx_->unit_cell().num_electrons());
    }
    tol         = std::min(itso.tolerance_scale()[0] * tol, itso.tolerance_scale()[1] * solver_tol_);
    solver_tol_ = std::max(itso.min_tolerance(), tol);

    {
        Timer t(*this, "potential");
        potential.generate(density, ctx_->use_symmetry(), true, true);
    }
    Timer t(*this, "hamiltonian");
    if (ctx_->cfg().parameters().use_scf_correction()) {
        double e2 = energy_potential(*rho1_, potential, pw_only_);
        dft_->scf_correction_energy(e2 - e1_);
    }
    double etot = dft_->total_energy();

    num_scf_steps_++;
    iter_++;

    if (!std::isfinite(etot) || !std::isfinite(rms_)) {
        throw std::runtime_error("total energy or density is not a finite number at SCF step " + std::to_string(iter_));
    }
    rms_min_ = std::min(rms_min_, rms_);
    if (iter_ > 10 && rms_ > 1e4 * rms_min_ && rms_ > 1) {
        std::stringstream s;
        s << "SCF diverged: residual of the density is " << rms_ << " at step " << iter_ << ", the smallest was "
          << rms_min_;
        throw std::runtime_error(s.str());
    }

    scf_converged_ = (std::abs(eold_ - etot) < scf_energy_tol_) && (rms_ < scf_density_tol_);
    double de      = etot - eold_;
    eold_          = etot;

    if (scf_converged_ || iter_ >= max_iter_) {
        if (!scf_converged_) {
            std::stringstream s;
            s << "SCF is not converged in " << max_iter_ << " steps: residual of the density " << std::scientific
              << std::setprecision(2) << rms_ << " (target " << scf_density_tol_ << "), last change of the energy "
              << de << " (target " << scf_energy_tol_ << ")";
            result_["reason"] = s.str();
        }
        next(stage_t::host, phase_t::fetch);
        return;
    }
    prepare_hamiltonian();
    next(stage_t::bands, phase_t::occupancies);
}

/* --------------------------------------------------- relaxation --------------------------------------------------- */

Geometry
Crystal::geometry() const
{
    auto& uc = ctx_->unit_cell();
    Geometry g;
    g.lattice = uc.lattice_vectors();
    for (int ia = 0; ia < uc.num_atoms(); ia++) {
        g.positions.push_back(uc.atom(ia).position());
    }
    return g;
}

void
Crystal::set_geometry(Geometry const& g__)
{
    auto& uc                    = job_.input["unit_cell"];
    uc["lattice_vectors_scale"] = 1.0;
    uc["atom_coordinate_units"] = "lattice";
    for (int i : {0, 1, 2}) {
        for (int x : {0, 1, 2}) {
            uc["lattice_vectors"][i][x] = g__.lattice(x, i);
        }
    }
    int ia{0};
    for (auto const& label : uc["atom_types"]) {
        for (auto& a : uc["atoms"][label.get<std::string>()]) {
            for (int x : {0, 1, 2}) {
                a[x] = g__.positions[ia][x];
            }
            ia++;
        }
    }
}

nlohmann::json
Crystal::checkpoint() const
{
    if (job_.task == job_task_t::energy || num_moves_ == 0) {
        return nullptr;
    }
    return job_.input;
}

/// Plane-wave coefficients of the density of free (pseudo) atoms.
static auto
atomic_density(Simulation_context const& ctx__)
{
    auto q        = ctx__.gvec().shells_len();
    auto const ff = ctx__.ri().ps_rho_->values(q, ctx__.comm());
    return make_periodic_function<true>(ctx__.unit_cell(), ctx__.gvec(), ctx__.phase_factors_t(), ff);
}

/// Forces and stress; then decide what is next.
void
Crystal::end_of_scf()
{
    if (bands_) {
        bands_->unpack_wave_functions();
    }

    auto& uc = ctx_->unit_cell();
    int na   = uc.num_atoms();
    std::vector<r3::vector<double>> forces(na);
    r3::matrix<double> stress;

    bool with_so     = ctx_->so_correction();
    bool with_forces = !with_so && !no_lapw_forces(*ctx_);
    bool with_stress = !with_so && !ctx_->full_potential();
    if (job_.task == job_task_t::energy) {
        /* the same switches as in sirius.scf, but on by default */
        if (job_.input["control"].contains("print_forces")) {
            with_forces = with_forces && job_.input["control"]["print_forces"].get<bool>();
        }
        if (job_.input["control"].contains("print_stress")) {
            with_stress = with_stress && job_.input["control"]["print_stress"].get<bool>();
        }
    }

    if (bands_ && with_forces && with_stress) {
        /* the largest part of both for big cells: done together */
        Timer t(*this, "forces");
        mdarray<double, 2> f, s;
        if (bands_->nonlocal_forces_stress(dft_->potential(), f, s)) {
            dft_->forces().nonlocal_sum(std::move(f));
            dft_->stress().nonlocal_sum(std::move(s));
        }
    }

    double fsum{0}, ssum{0};
    if (with_stress && (job_.task != job_task_t::relax_atoms)) {
        Timer t(*this, "stress");
        stress = dft_->stress().calc_stress_total();
        for (int x : {0, 1, 2}) {
            for (int y : {0, 1, 2}) {
                ssum += std::abs(stress(x, y));
            }
        }
    }
    if (with_forces) {
        Timer t(*this, "forces");
        auto& f = dft_->forces().calc_forces_total();
        for (int ia = 0; ia < na; ia++) {
            for (int x : {0, 1, 2}) {
                forces[ia][x] = f(x, ia);
                fsum += std::abs(f(x, ia));
            }
        }
    }
    if (!std::isfinite(fsum) || !std::isfinite(ssum)) {
        throw std::runtime_error("forces or stress are not finite numbers");
    }

    double etot  = dft_->total_energy();
    double efree = etot + kset_->entropy_sum();

    auto done = [&]() {
        if (with_stress && job_.task == job_task_t::relax_atoms) {
            Timer t(*this, "stress");
            stress = dft_->stress().calc_stress_total();
        }
        make_result();
        if (with_stress) {
            for (int i : {0, 1, 2}) {
                for (int j : {0, 1, 2}) {
                    result_["stress"][i][j] = stress(j, i);
                }
            }
        }
        if (with_forces) {
            for (int ia = 0; ia < na; ia++) {
                result_["forces"][ia] = {forces[ia][0], forces[ia][1], forces[ia][2]};
            }
        }
        if (with_so) {
            result_["note"] = "forces and stress are not available with spin-orbit coupling";
        } else if (no_lapw_forces(*ctx_)) {
            result_["note"] = no_lapw_forces(*ctx_);
        }
        next(this->has_bands() ? stage_t::close : stage_t::host, phase_t::finish);
    };

    if (job_.task == job_task_t::energy) {
        result_["status"] = scf_converged_ ? "ok" : "not_converged";
        done();
        return;
    }

    /* relaxation: same tolerances and the same meaning as in Lattice_relaxation */
    auto& cfg       = ctx_->cfg().vcsqnm();
    bool relax_cell = job_.task == job_task_t::relax_cell;
    double ftol     = cfg.forces_tol();
    double stol     = cfg.stress_tol();
    bool relaxed    = fsum < ftol && (!relax_cell || ssum < stol);
    int const max_rebuilds{30};
    relax_residual_ = std::max(fsum / ftol, relax_cell ? ssum / stol : 0.0);

    /* the last point must be the same as a new calculation at this geometry */
    bool fresh        = fresh_ || same_basis();
    bool out_of_steps = num_relax_steps_ + 1 >= cfg.num_steps() || (fresh && num_rebuilds_ >= max_rebuilds);

    if (scf_converged_ && loose_ && fresh && (relaxed || out_of_steps)) {
        /* this can be the last point: continue SCF to the final tolerance */
        loose_           = false;
        scf_density_tol_ = density_tol_;
        scf_energy_tol_  = energy_tol_;
        prepare_hamiltonian();
        next(stage_t::bands, phase_t::occupancies);
        return;
    }

    nlohmann::json h;
    h["energy"]           = etot;
    h["free_energy"]      = efree;
    h["forces"]           = fsum;
    h["scf_steps"]        = iter_;
    h["density_residual"] = rms_;
    if (relax_cell) {
        h["stress"] = ssum;
        h["volume"] = uc.omega();
    }
    if (ctx_->num_mag_dims() == 1 && !ctx_->full_potential()) {
        h["magnetisation"] = uc.omega() * dft_->density().component(1).rg().f_pw_local(0).real();
    }
    history_.push_back(h);
    num_relax_steps_++;

    if (scf_converged_) {
        /* If a later point fails, for example the last SCF loop in the basis of the relaxed cell, then this one is the
         * result of the relaxation. */
        auto& p      = last_good_point_;
        p            = h;
        p["relaxed"] = relaxed;
        p["step"]    = num_relax_steps_;
        for (int i : {0, 1, 2}) {
            for (int j : {0, 1, 2}) {
                p["lattice_vectors"][i][j] = uc.lattice_vectors()(j, i);
            }
        }
        for (int ia = 0; ia < na; ia++) {
            auto r             = uc.atom(ia).position();
            p["positions"][ia] = {r[0], r[1], r[2]};
            p["atoms"][ia]     = uc.atom(ia).type().label();
        }
    }

    if (!scf_converged_) {
        /* forces are wrong, there is no reason to go on */
        result_["status"] = "not_converged";
        done();
        return;
    }

    if (fresh && (relaxed || out_of_steps || last_point_)) {
        result_["status"] = relaxed ? "ok" : "not_converged";
        if (!relaxed) {
            std::stringstream s;
            s << "relaxation is not converged in " << num_relax_steps_ << " steps: sum of forces " << fsum
              << " (target " << ftol << ")";
            if (relax_cell) {
                s << ", sum of stress " << ssum << " (target " << stol << ")";
            }
            result_["reason"] = s.str();
        }
        done();
        return;
    }

    if (relaxed || out_of_steps) {
        /* go on with the basis, symmetry and k-points of the present geometry, most probably this is the last point */
        last_point_    = out_of_steps;
        relaxed_once_  = true;
        same_gradient_ = false;
        loose_         = false;
        if (single_) {
            /* the density of these methods has parts which are not saved */
            if (relax_start_.saved_density && !ctx_->full_potential() && !ctx_->meta_gga()) {
                save_state();
            }
            next(stage_t::host, phase_t::rebuild);
            return;
        }
        save_state();
        next(stage_t::close, phase_t::rebuild);
        return;
    }
    loose_ = !single_ && relax_start_.loose_scf;

    /* next step */
    Geometry g;
    {
        Timer t(*this, "optimizer");
        if (!optimizer_) {
            std::vector<int> zn(na);
            for (int ia = 0; ia < na; ia++) {
                zn[ia] = atomic_number(uc.atom(ia).type().symbol());
            }
            optimizer_ = std::make_unique<Geometry_optimizer>(geometry(), zn, relax_cell);
            /* The energy of a metal with few k-points is not smooth: occupancies jump when the cell changes and the
               curvature of a model, which stands for converged k-points, tells nothing about the next step. */
            double dk  = k_spacing();
            bool check = !relax_hint_.is_null() && !relax_hint_.value("always", false);
            if (check && kset_->band_gap() <= 0 && dk > max_hint_k_spacing) {
                result_["relax_hint"] = "not used: metal with few k-points";
            } else if (!relax_hint_.is_null()) {
                /* it only makes the relaxation shorter: a wrong one is not a reason to fail */
                try {
                    optimizer_->set_hint(relax_hint_, check);
                    result_["relax_hint"] = "used";
                } catch (std::exception const& e) {
                    result_["relax_hint"] = std::string("not used: ") + e.what();
                }
            }
        } else if (new_basis_) {
            optimizer_->new_basis(same_gradient_);
        }
        new_basis_ = false;
        if (fresh_) {
            std::vector<Symmetry_operation> ops;
            for (int i = 0; i < uc.symmetry().size(); i++) {
                auto const& op = uc.symmetry()[i].spg_op;
                ops.push_back({op.Rc, op.sym_atom});
            }
            optimizer_->set_symmetry(std::move(ops));
        }
        /* forces and stress are derivatives of the free energy */
        g = optimizer_->step(efree, forces, stress);
        if (optimizer_->hint_ratio() != 0) {
            result_["relax_hint_ratio"] = optimizer_->hint_ratio();
            if (optimizer_->hint_dropped()) {
                result_["relax_hint"] = "dropped after the first step";
            }
        }
        int ia{0}, ja{0};
        double d = shortest_distance(g, ia, ja);
        if (d < 0.7) {
            throw std::runtime_error("atoms overlap after a relaxation step");
        }
    }
    move(g);
}

double
Crystal::k_spacing() const
{
    auto grid = ctx_->cfg().parameters().ngridk();
    auto b    = ctx_->unit_cell().reciprocal_lattice_vectors();
    double result{0};
    for (int x : {0, 1, 2}) {
        result = std::max(result, r3::vector<double>(b(0, x), b(1, x), b(2, x)).length() / std::max(1, grid[x]));
    }
    return result;
}

/// Largest element of the strain which transforms one cell into another.
static double
max_strain(r3::matrix<double> const& from__, r3::matrix<double> const& to__)
{
    auto f = dot(to__, inverse(from__));
    double result{0};
    for (int x : {0, 1, 2}) {
        for (int y : {0, 1, 2}) {
            result = std::max(result, std::abs(f(x, y) - (x == y)));
        }
    }
    return result;
}

/// True if a new simulation context for the present geometry would have the same plane-waves, k-points and symmetry.
bool
Crystal::same_basis() const
{
    auto& uc = ctx_->unit_cell();
    if (static_cast<int>(uc.symmetry().size()) != num_sym_start_) {
        return false;
    }
    double diff{0};
    for (int x : {0, 1, 2}) {
        for (int y : {0, 1, 2}) {
            diff = std::max(diff, std::abs(uc.lattice_vectors()(x, y) - basis_lattice_(x, y)));
        }
    }
    if (diff == 0) {
        return true;
    }
    if (ctx_->full_potential()) {
        return false;
    }
    auto b0 = transpose(inverse(basis_lattice_)) * twopi;
    auto b1 = transpose(inverse(uc.lattice_vectors())) * twopi;

    auto same_grid = [](fft::Grid const& a, fft::Grid const& b) {
        return a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
    };
    /* no vector G + k is allowed to cross the sphere or to be on it */
    auto same_sphere = [&](double cutoff, r3::vector<double> const& vk) {
        auto grid = fft::get_min_grid(cutoff, b0);
        if (!same_grid(grid, fft::get_min_grid(cutoff, b1))) {
            return false;
        }
        double const eps = 1e-7 * cutoff;
        int n[3];
        for (int x : {0, 1, 2}) {
            n[x] = grid[x] / 2 + 1;
        }
        for (int i = -n[0]; i <= n[0]; i++) {
            for (int j = -n[1]; j <= n[1]; j++) {
                for (int k = -n[2]; k <= n[2]; k++) {
                    r3::vector<double> v(i + vk[0], j + vk[1], k + vk[2]);
                    double g0 = dot(b0, v).length();
                    double g1 = dot(b1, v).length();
                    if ((g0 < cutoff) != (g1 < cutoff) || std::abs(g1 - cutoff) < eps || std::abs(g0 - cutoff) < eps) {
                        return false;
                    }
                }
            }
        }
        return true;
    };
    for (int ik = 0; ik < kset_->num_kpoints(); ik++) {
        if (!same_sphere(ctx_->gk_cutoff(), kset_->get<double>(ik)->vk())) {
            return false;
        }
    }
    return same_sphere(2 * ctx_->gk_cutoff(), {0, 0, 0}) && same_sphere(ctx_->pw_cutoff(), {0, 0, 0});
}

std::array<double, 2>
Crystal::next_shells() const
{
    double const cutoff = ctx_->gk_cutoff();
    auto b              = ctx_->unit_cell().reciprocal_lattice_vectors();
    auto grid           = fft::get_min_grid(cutoff, b);
    double outside{std::numeric_limits<double>::max()};
    double inside{0};
    for (int ik = 0; ik < kset_->num_kpoints(); ik++) {
        auto vk = kset_->get<double>(ik)->vk();
        /* one more than the box of the sphere in each direction */
        for (int i = -grid[0] / 2 - 1; i <= grid[0] / 2 + 1; i++) {
            for (int j = -grid[1] / 2 - 1; j <= grid[1] / 2 + 1; j++) {
                for (int k = -grid[2] / 2 - 1; k <= grid[2] / 2 + 1; k++) {
                    double g = dot(b, r3::vector<double>(i + vk[0], j + vk[1], k + vk[2])).length();
                    if (g < cutoff) {
                        inside = std::max(inside, g);
                    } else {
                        outside = std::min(outside, g);
                    }
                }
            }
        }
    }
    return {outside / cutoff - 1, 1 - inside / cutoff};
}

void
Crystal::save_past_point()
{
    if (ctx_->full_potential()) {
        return;
    }
    auto& density      = dft_->density();
    double const omega = ctx_->unit_cell().omega();
    auto atoms         = atomic_density(*ctx_);
    Past_point p;
    p.geometry = geometry();
    for (int j = 0; j < ctx_->num_mag_dims() + 1; j++) {
        std::vector<std::complex<double>> f(ctx_->gvec().count());
        for (size_t ig = 0; ig < f.size(); ig++) {
            f[ig] = omega * (density.component(j).rg().f_pw_local(ig) - (j == 0 ? atoms(ig) : 0.0));
        }
        p.f.push_back(std::move(f));
    }
    for (int ia = 0; ia < ctx_->unit_cell().num_atoms(); ia++) {
        auto& dm = density.density_matrix(ia);
        p.density_matrix.emplace_back(dm.at(memory_t::host), dm.at(memory_t::host) + dm.size());
    }
    past_.push_back(std::move(p));
    /* two differences are enough: the optimizer needs few steps and the response is almost linear */
    if (past_.size() > 3) {
        past_.pop_front();
    }
}

void
Crystal::extrapolate_density()
{
    int const n = static_cast<int>(past_.size()) - 1;
    if (n < 1) {
        return;
    }
    int const na = ctx_->unit_cell().num_atoms();
    /* change of the geometry as displacements of atoms and strain, both as lengths */
    auto difference = [&](Geometry const& a, Geometry const& b) {
        std::vector<double> d;
        auto e         = dot(b.lattice, inverse(a.lattice));
        double const w = std::cbrt(ctx_->unit_cell().omega()) * std::sqrt(static_cast<double>(na));
        for (int x : {0, 1, 2}) {
            for (int y : {0, 1, 2}) {
                d.push_back(0.5 * w * (e(x, y) - (x == y)));
            }
        }
        for (int ia = 0; ia < na; ia++) {
            auto v = dot(a.lattice, b.positions[ia] - a.positions[ia]);
            d.insert(d.end(), {v[0], v[1], v[2]});
        }
        return d;
    };
    auto product = [](std::vector<double> const& a, std::vector<double> const& b) {
        return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
    };

    /* the new displacement as a sum of the previous ones: orthogonalize them, the last one first */
    auto d = difference(past_[n].geometry, geometry());
    std::vector<std::vector<double>> q;
    /* q[i] = sum_k t[i][k] (point k+1 - point k) */
    std::vector<std::vector<double>> t;
    std::vector<double> c(n, 0);
    for (int k = n - 1; k >= 0; k--) {
        auto v            = difference(past_[k].geometry, past_[k + 1].geometry);
        double const len0 = std::sqrt(product(v, v));
        std::vector<double> tk(n, 0);
        tk[k] = 1;
        for (size_t i = 0; i < q.size(); i++) {
            double s = product(q[i], v);
            for (size_t x = 0; x < v.size(); x++) {
                v[x] -= s * q[i][x];
            }
            for (int m = 0; m < n; m++) {
                tk[m] -= s * t[i][m];
            }
        }
        double const len = std::sqrt(product(v, v));
        /* almost the same direction tells nothing new */
        if (len < 0.1 * len0 || len < 1e-8) {
            continue;
        }
        for (auto& e : v) {
            e /= len;
        }
        for (auto& e : tk) {
            e /= len;
        }
        double const s = product(v, d);
        for (int m = 0; m < n; m++) {
            c[m] += s * tk[m];
        }
        q.push_back(std::move(v));
        t.push_back(std::move(tk));
    }
    for (double e : c) {
        /* far from the known points */
        if (std::abs(e) > 3) {
            return;
        }
    }

    auto& density      = dft_->density();
    double const omega = ctx_->unit_cell().omega();
    for (int k = 0; k < n; k++) {
        if (c[k] == 0) {
            continue;
        }
        auto const& p0 = past_[k];
        auto const& p1 = past_[k + 1];
        for (int j = 0; j < ctx_->num_mag_dims() + 1; j++) {
            for (size_t ig = 0; ig < p0.f[j].size(); ig++) {
                density.component(j).rg().f_pw_local(ig) += c[k] / omega * (p1.f[j][ig] - p0.f[j][ig]);
            }
        }
        for (int ia = 0; ia < na; ia++) {
            auto* dm = density.density_matrix(ia).at(memory_t::host);
            for (size_t i = 0; i < p0.density_matrix[ia].size(); i++) {
                dm[i] += c[k] * (p1.density_matrix[ia][i] - p0.density_matrix[ia][i]);
            }
        }
    }
    density.generate_paw_density();
}

/// Go to the next geometry, keep the basis and the k-points.
void
Crystal::move(Geometry const& g__)
{
    Timer t(*this, "update_geometry");

    auto& density = dft_->density();
    auto& uc      = ctx_->unit_cell();

    double omega0 = uc.omega();
    mdarray<std::complex<double>, 1> atoms0;
    if (!ctx_->full_potential()) {
        atoms0 = atomic_density(*ctx_);
    }

    if (!single_ && relax_start_.extrapolate_density) {
        save_past_point();
    }
    set_geometry(g__);
    uc.set_lattice_vectors(g__.lattice);
    for (int ia = 0; ia < uc.num_atoms(); ia++) {
        uc.atom(ia).set_position(g__.positions[ia]);
    }
    dft_->update();
    num_moves_++;
    fresh_ = false;

    if (single_) {
        single_scf();
        return;
    }

    /* Lost symmetry: the set of k-points is not complete any more. Second reason: the crystal was relaxed once and is
     * close to the minimum, but the minimum of a fixed basis is not the final one if the cutoff is low. From now on each
     * cell gets its own basis and the optimizer learns from gradients which all have the final meaning. Third reason:
     * after a large change of the cell the old basis has a wrong cutoff. */
    bool lost      = uc.symmetry().size() < num_sym_start_;
    bool new_basis = lost || (relaxed_once_ && !same_basis()) || max_strain(basis_lattice_, uc.lattice_vectors()) > 0.1;

    if (!new_basis && !relax_start_.move_density) {
        bands_->prepare_geometry();
        prepare_hamiltonian();
        begin_scf(restart_tolerance(), relax_start_.mixer_history ? density.release_mixer() : nullptr);
        next(stage_t::move, phase_t::occupancies);
        return;
    }

    /* density of atoms moves with the atoms, the rest is stretched with the cell */
    double s    = omega0 / uc.omega();
    auto atoms1 = atomic_density(*ctx_);
    for (int j = 0; j < ctx_->num_mag_dims() + 1; j++) {
        for (int ig = 0; ig < ctx_->gvec().count(); ig++) {
            auto& z = density.component(j).rg().f_pw_local(ig);
            if (j == 0) {
                z = s * (z - atoms0(ig)) + atoms1(ig);
            } else {
                z *= s;
            }
        }
    }
    if (relax_start_.extrapolate_density) {
        extrapolate_density();
    }
    density.rho().rg().f_pw_local(0) = uc.num_electrons() / uc.omega();
    density.fft_transform(1);

    if (new_basis) {
        /* the change of the gradient because of the basis is small in comparison with that of a large strain */
        same_gradient_ = !lost;
        save_state();
        next(stage_t::close, phase_t::rebuild);
        return;
    }

    dft_->potential().generate(density, ctx_->use_symmetry(), true, true);
    bands_->prepare_geometry();
    prepare_hamiltonian();
    begin_scf(restart_tolerance(), relax_start_.mixer_history ? density.release_mixer() : nullptr);
    next(stage_t::move, phase_t::occupancies);
}

void
Crystal::save_state()
{
    Timer t(*this, "rebuild");

    auto& density = dft_->density();
    saved_        = std::make_unique<Saved_state>();
    saved_->omega = ctx_->unit_cell().omega();
    if (relax_start_.mixer_history) {
        saved_->mixer = density.release_mixer();
    }
    int ng        = ctx_->gvec().count();
    for (int ig = 0; ig < ng; ig++) {
        saved_->gvec.push_back(ctx_->gvec().gvec(gvec_index_t::local(ig)));
    }
    for (int j = 0; j < ctx_->num_mag_dims() + 1; j++) {
        std::vector<std::complex<double>> f(ng);
        for (int ig = 0; ig < ng; ig++) {
            f[ig] = density.component(j).rg().f_pw_local(ig);
        }
        saved_->f.push_back(std::move(f));
    }
    for (int ia = 0; ia < ctx_->unit_cell().num_atoms(); ia++) {
        auto& dm = density.density_matrix(ia);
        mdarray<std::complex<double>, 3> a({dm.size(0), dm.size(1), dm.size(2)});
        copy(dm, a);
        saved_->density_matrix.push_back(std::move(a));
    }
    if (ctx_->hubbard_correction()) {
        auto& om   = density.occupation_matrix();
        auto clone = [](mdarray<std::complex<double>, 3> const& src) {
            mdarray<std::complex<double>, 3> a({src.size(0), src.size(1), src.size(2)});
            copy(src, a);
            return a;
        };
        for (int i = 0; i < om.num_atomic_levels(); i++) {
            saved_->occ_local.push_back(clone(om.local(i)));
        }
        for (int i = 0; i < om.num_nonlocal(); i++) {
            saved_->occ_nonlocal.push_back(clone(om.nonlocal(i)));
        }
    }
    int ns = ctx_->num_spins();
    for (int ik = 0; ik < kset_->num_kpoints(); ik++) {
        auto& kp = *kset_->get<double>(ik);
        Saved_state::K k;
        k.vk = kp.vk();
        for (int ig = 0; ig < kp.num_gkvec(); ig++) {
            k.gvec.push_back(kp.gkvec().gvec(gvec_index_t::local(ig)));
        }
        k.wf = mdarray<std::complex<double>, 3>({kp.num_gkvec(), ctx_->num_bands(), ns});
        for (int is = 0; is < ns; is++) {
            for (int j = 0; j < ctx_->num_bands(); j++) {
                auto src = &kp.spinor_wave_functions().pw_coeffs(0, wf::spin_index(is), wf::band_index(j));
                std::copy(src, src + kp.num_gkvec(), &k.wf(0, j, is));
            }
        }
        for (int is = 0; is < ctx_->num_spinors(); is++) {
            for (int j = 0; j < ctx_->num_bands(); j++) {
                k.energy.push_back(kp.band_energy(j, is));
            }
        }
        saved_->kpoints.push_back(std::move(k));
    }
}

namespace {

/// Index of a G-vector in another set or -1.
/** Gvec::index_by_gvec() expects a vector inside of the box of its set. Vectors of the previous basis can be outside if
 *  the cell became smaller. */
class Gvec_lookup
{
  private:
    fft::Gvec const& gvec_;
    r3::vector<int> min_{0, 0, 0};
    r3::vector<int> max_{0, 0, 0};

  public:
    explicit Gvec_lookup(fft::Gvec const& gvec__)
        : gvec_(gvec__)
    {
        for (int ig = 0; ig < gvec__.count(); ig++) {
            auto G = gvec__.gvec(gvec_index_t::local(ig));
            for (int x : {0, 1, 2}) {
                min_[x] = std::min(min_[x], G[x]);
                max_[x] = std::max(max_[x], G[x]);
            }
        }
    }

    int
    operator()(r3::vector<int> const& G__) const
    {
        for (int x : {0, 1, 2}) {
            if (G__[x] < min_[x] || G__[x] > max_[x]) {
                return -1;
            }
        }
        return gvec_.index_by_gvec(G__);
    }
};

} // namespace

/// For each G-vector its position i in another list as i + 1, as -(i + 1) if the opposite vector is there, otherwise 0.
static std::vector<int>
gvec_map(fft::Gvec const& gvec__, std::vector<r3::vector<int>> const& from__)
{
    std::vector<int> result(gvec__.count(), 0);
    Gvec_lookup lookup(gvec__);
    for (int i = 0; i < static_cast<int>(from__.size()); i++) {
        int ig = lookup(from__[i]);
        if (ig >= 0) {
            result[ig] = i + 1;
        }
        if (gvec__.reduced()) {
            /* another half of the sphere can be stored in the new set */
            ig = lookup(from__[i] * (-1));
            if (ig >= 0 && !result[ig]) {
                result[ig] = -(i + 1);
            }
        }
    }
    return result;
}

void
Crystal::restore_density()
{
    auto& density = dft_->density();
    double s      = saved_->omega / ctx_->unit_cell().omega();
    density.zero();
    Gvec_lookup lookup(ctx_->gvec());
    for (int j = 0; j < ctx_->num_mag_dims() + 1; j++) {
        for (size_t ig = 0; ig < saved_->gvec.size(); ig++) {
            auto z  = saved_->f[j][ig] * s;
            int ig1 = lookup(saved_->gvec[ig]);
            if (ig1 >= 0) {
                density.component(j).rg().f_pw_local(ig1) = z;
            }
            if (ctx_->gvec().reduced()) {
                /* another half of the sphere can be stored in the new set */
                ig1 = lookup(saved_->gvec[ig] * (-1));
                if (ig1 >= 0) {
                    density.component(j).rg().f_pw_local(ig1) = std::conj(z);
                }
            }
        }
    }
    density.rho().rg().f_pw_local(0) = ctx_->unit_cell().num_electrons() / ctx_->unit_cell().omega();
    for (int ia = 0; ia < ctx_->unit_cell().num_atoms(); ia++) {
        copy(saved_->density_matrix[ia], density.density_matrix(ia));
    }
    if (ctx_->hubbard_correction()) {
        auto& om = density.occupation_matrix();
        om.init();
        for (int i = 0; i < om.num_atomic_levels() && i < static_cast<int>(saved_->occ_local.size()); i++) {
            copy(saved_->occ_local[i], om.local(i));
        }
        /* the list of neighbours could change with the geometry */
        if (om.num_nonlocal() == static_cast<int>(saved_->occ_nonlocal.size())) {
            for (int i = 0; i < om.num_nonlocal(); i++) {
                if (om.nonlocal(i).size() == saved_->occ_nonlocal[i].size()) {
                    copy(saved_->occ_nonlocal[i], om.nonlocal(i));
                }
            }
        }
    }
    if (ctx_->use_symmetry()) {
        symmetrize_field4d(density);
    }
    density.fft_transform(1);
    density.generate_paw_density();
}

/// Take the wave-functions if all k-points are known.
void
Crystal::restore_wave_functions()
{
    wf_from_saved_ = false;
    std::vector<Saved_state::K const*> src;
    /* a look-up in the input is too slow for the loop over G-vectors */
    int const num_bands   = ctx_->num_bands();
    int const num_spins   = ctx_->num_spins();
    int const num_spinors = ctx_->num_spinors();
    for (int ik = 0; ik < kset_->num_kpoints(); ik++) {
        auto vk = kset_->get<double>(ik)->vk();
        Saved_state::K const* found{nullptr};
        for (auto const& k : saved_->kpoints) {
            if ((k.vk - vk).length() < 1e-10) {
                found = &k;
            }
        }
        if (!found || static_cast<int>(found->wf.size(1)) != num_bands) {
            return;
        }
        src.push_back(found);
    }
    for (int ik = 0; ik < kset_->num_kpoints(); ik++) {
        auto& kp = *kset_->get<double>(ik);
        auto& wf = kp.spinor_wave_functions();
        for (int is = 0; is < num_spins; is++) {
            wf.zero(memory_t::host, wf::spin_index(is), wf::band_range(0, num_bands));
        }
        Gvec_lookup lookup(kp.gkvec());
        for (size_t ig = 0; ig < src[ik]->gvec.size(); ig++) {
            int ig1 = lookup(src[ik]->gvec[ig]);
            int ig2 = kp.gkvec().reduced() ? lookup(src[ik]->gvec[ig] * (-1)) : -1;
            for (int is = 0; is < num_spins; is++) {
                for (int j = 0; j < num_bands; j++) {
                    auto z = src[ik]->wf(ig, j, is);
                    if (ig1 >= 0) {
                        wf.pw_coeffs(ig1, wf::spin_index(is), wf::band_index(j)) = z;
                    }
                    if (ig2 >= 0) {
                        wf.pw_coeffs(ig2, wf::spin_index(is), wf::band_index(j)) = std::conj(z);
                    }
                }
            }
        }
        int i{0};
        for (int is = 0; is < num_spinors; is++) {
            for (int j = 0; j < num_bands; j++) {
                kp.band_energy(j, is, src[ik]->energy[i++]);
            }
        }
    }
    wf_from_saved_ = true;
}

/// New simulation context for the current geometry.
void
Crystal::rebuild()
{
    Timer t(*this, "rebuild");

    num_rebuilds_++;
    destroy_context();
    create_context();
    fresh_     = true;
    new_basis_ = true;

    if (single_) {
        if (saved_) {
            restore_density();
            dft_->potential().generate(dft_->density(), ctx_->use_symmetry(), true);
            restore_wave_functions();
            saved_.reset();
            if (!wf_from_saved_) {
                Hamiltonian0<double> H0(dft_->potential());
                sirius::initialize_subspace(*kset_, H0);
            }
        } else {
            dft_->initial_state();
        }
        single_scf();
        return;
    }
    device_memory_ = Crystal_bands::device_memory(*ctx_, *kset_);
    host_memory_   = estimate_host_memory(*ctx_, *kset_, false);

    restore_density();
    restore_wave_functions();
    auto mixer = std::move(saved_->mixer);
    std::vector<int> map;
    if (mixer || !past_.empty()) {
        map = gvec_map(ctx_->gvec(), saved_->gvec);
    }
    saved_.reset();
    for (auto& p : past_) {
        for (auto& f : p.f) {
            std::vector<std::complex<double>> f1(map.size(), 0);
            for (size_t ig = 0; ig < map.size(); ig++) {
                if (map[ig]) {
                    auto z = f[std::abs(map[ig]) - 1];
                    f1[ig] = map[ig] > 0 ? z : std::conj(z);
                }
            }
            f = std::move(f1);
        }
    }

    dft_->potential().generate(dft_->density(), ctx_->use_symmetry(), true, true);
    bands_ = std::make_unique<Crystal_bands>(*ctx_, *kset_);
    if (wf_from_saved_) {
        bands_->prepare_wave_functions();
        bands_->release_host_wave_functions();
    } else {
        bands_->prepare_starting_functions();
    }
    prepare_hamiltonian();
    begin_scf(restart_tolerance(), std::move(mixer), map);
    next(stage_t::open, phase_t::occupancies);
}

/* ----------------------------------------------------- result ----------------------------------------------------- */

void
Crystal::make_result()
{
    Timer t(*this, "result");

    auto& uc                = ctx_->unit_cell();
    auto d                  = dft_->serialize();
    result_["energy"]       = d["energy"]["total"];
    result_["free_energy"]  = d["energy"]["free"];
    result_["energy_terms"] = d["energy"];
    result_["efermi"]       = d["efermi"];
    result_["band_gap"]     = d["band_gap"];
    result_["num_atoms"]    = uc.num_atoms();
    result_["volume"]       = uc.omega();
    result_["num_symmetry"] = uc.symmetry().size();
    result_["num_kpoints"]  = kset_->num_kpoints();
    result_["num_gvec"]     = ctx_->gvec().num_gvec();
    /* all k-points together: tells if two relaxations have ended in the same basis */
    int num_gkvec{0};
    for (int ik = 0; ik < kset_->num_kpoints(); ik++) {
        num_gkvec += kset_->get<double>(ik)->num_gkvec();
    }
    result_["num_gkvec"] = num_gkvec;
    for (int i : {0, 1, 2}) {
        auto v                        = uc.lattice_vector(i);
        result_["lattice_vectors"][i] = {v[0], v[1], v[2]};
    }
    for (int ia = 0; ia < uc.num_atoms(); ia++) {
        auto p                   = uc.atom(ia).position();
        result_["positions"][ia] = {p[0], p[1], p[2]};
        result_["atoms"][ia]     = uc.atom(ia).type().label();
    }
    if (ctx_->num_mag_dims()) {
        auto m                            = dft_->density().get_magnetisation();
        result_["magnetisation"]["total"] = {m[0].total, m[1].total, m[2].total};
        for (int ia = 0; ia < uc.num_atoms(); ia++) {
            result_["magnetisation"]["atoms"][ia] = {m[0].mt[ia], m[1].mt[ia], m[2].mt[ia]};
        }
    }
    if (!single_) {
        result_["density_residual"] = rms_;
    }
    if (job_.task != job_task_t::energy) {
        result_["num_relax_steps"]    = num_relax_steps_;
        result_["num_basis_sets"]     = num_rebuilds_ + 1;
        result_["num_symmetry_start"] = num_sym_first_;
        result_["relaxation"]         = history_;
        auto e                        = next_shells();
        result_["next_shell"]         = {{"outside", e[0]}, {"inside", e[1]}};
    }
}

void
Crystal::count_repeat(std::string const& name__, std::string const& reason__)
{
    counters_[name__]++;
    if (!result_.contains("repeated")) {
        result_["repeated"] = reason__;
    }
}

void
Crystal::finish()
{
    {
        Timer t(*this, "finish");
        optimizer_.reset();
        saved_.reset();
        destroy_context();
    }
    if (result_["status"] != "ok" && !last_good_point_.is_null()) {
        result_["last_good_point"] = last_good_point_;
        if (!result_.contains("relaxation")) {
            result_["relaxation"] = history_;
        }
    }
    result_["num_scf_steps"] = num_scf_steps_;
    timers_["total"]         = std::chrono::duration<double>(clock_t::now() - start_).count();
    for (auto& e : timers_) {
        result_["timings"][e.first] = std::round(e.second * 1e6) * 1e-6;
    }
    for (auto& e : counters_) {
        result_["counters"][e.first] = e.second;
    }
    next(stage_t::done, phase_t::finish);
}

/* ------------------------------------------------- device stages ------------------------------------------------- */

void
Crystal::count_eig(Band_request const& request__)
{
    counters_["eig_repeated"] += request__.num_eig_repeated;
    counters_["eig_on_host"] += request__.num_eig_host;
}

Band_request
Crystal::band_request() const
{
    auto& itso = ctx_->cfg().iterative_solver();
    Band_request r;
    r.crystal         = bands_.get();
    r.tolerance       = solver_tol_;
    r.empty_tolerance = solver_tol_;
    if (itso.type() == "davidson") {
        r.empty_tolerance = std::max(solver_tol_ * itso.tolerance_ratio(), itso.empty_states_tolerance());
    }
    if (relax_start_.loose_scf) {
        /* Wave-functions from the previous point can have residuals below the default limit (1e-6) from the first
         * step on; then they are never improved, the density looks converged and forces have an error of 1e-6. */
        r.residual_tolerance = std::min(itso.residual_tolerance(), std::max(1e-8, 0.1 * scf_density_tol_));
    }
    r.num_steps = itso.num_steps();
    return r;
}

void
Crystal::run_device(Backend& backend__, stage_t stage__, std::vector<Crystal*> const& crystals__, size_t max_work__)
{
    auto t0 = clock_t::now();
    for (auto c : crystals__) {
        c->apart_ = false;
        c->timers_["wait_device"] += std::chrono::duration<double>(t0 - c->ready_since_).count();
    }

    /* call f(c) and catch the errors of this crystal */
    auto guarded = [](Crystal& c, auto&& f) {
        if (c.failed_) {
            return;
        }
        try {
            f(c);
        } catch (std::bad_alloc const&) {
            c.fail("not enough memory on the device");
        } catch (std::exception const& e) {
            c.fail(e.what());
        }
    };

    /* call f(requests) for all crystals together; if it throws, repeat for each crystal alone */
    auto together = [&](auto&& make_request, auto&& f, auto&& use_answer) {
        std::vector<Crystal*> list;
        for (auto c : crystals__) {
            if (!c->failed_) {
                list.push_back(c);
            }
        }
        if (list.empty()) {
            return;
        }
        auto run = [&](std::vector<Crystal*> const& l) {
            std::vector<decltype(make_request(*l[0]))> r;
            for (auto c : l) {
                r.push_back(make_request(*c));
            }
            f(r);
            for (size_t i = 0; i < l.size(); i++) {
                if (!r[i].error.empty()) {
                    l[i]->fail(r[i].error);
                } else {
                    use_answer(*l[i], r[i]);
                }
            }
        };
        try {
            run(list);
        } catch (std::exception const& e) {
            for (auto c : list) {
                c->count_repeat("stack_repeated", std::string("the whole stack: ") + e.what());
                guarded(*c, [&](Crystal& c) { run({&c}); });
            }
        }
    };

    auto band_request = [](Crystal& c) { return c.band_request(); };

    /* An error of the bands is always the error of one crystal. One repetition alone, from new starting functions, tells
     * if its potential is good and the error came from the stack; it is counted and the first error stays in the result. */
    auto repeat_alone = [&](Band_request& r) {
        for (auto c : crystals__) {
            if (c->bands_.get() != r.crystal) {
                continue;
            }
            c->count_repeat("bands_repeated", r.error);
            std::vector<Band_request> r1{band_request(*c)};
            /* the subspace is started again, therefore a few steps more */
            r1[0].num_steps *= 2;
            try {
                initialize_subspace(backend__, r1, max_work__);
                if (r1[0].error.empty()) {
                    diagonalize(backend__, r1, max_work__);
                }
            } catch (std::exception const& e) {
                r1[0].error = e.what();
            }
            if (r1[0].error.empty()) {
                r = r1[0];
            } else {
                r.error += "; repeated alone: " + r1[0].error;
            }
        }
    };

    switch (stage__) {
        case stage_t::open: {
            for (auto c : crystals__) {
                guarded(*c, [&](Crystal& c) {
                    /* wave-functions of the previous basis are a part of it */
                    c.bands_->to_device(backend__);
                });
            }
            std::vector<Crystal*> list;
            for (auto c : crystals__) {
                if (!c->failed_ && !c->wf_from_saved_) {
                    list.push_back(c);
                }
            }
            if (!list.empty()) {
                std::vector<Band_request> r;
                for (auto c : list) {
                    r.push_back(band_request(*c));
                }
                std::string error;
                try {
                    initialize_subspace(backend__, r, max_work__);
                } catch (std::exception const& e) {
                    error = e.what();
                }
                for (size_t i = 0; i < list.size(); i++) {
                    guarded(*list[i], [&](Crystal& c) {
                        if (!error.empty()) {
                            std::vector<Band_request> r1{band_request(*list[i])};
                            initialize_subspace(backend__, r1, max_work__);
                            r[i] = r1[0];
                        }
                        c.count_eig(r[i]);
                        if (!r[i].error.empty()) {
                            throw std::runtime_error(r[i].error);
                        }
                    });
                }
            }
            for (auto c : crystals__) {
                c->wf_from_saved_ = false;
                if (!c->failed_) {
                    c->next(stage_t::bands, phase_t::occupancies);
                }
            }
            break;
        }
        case stage_t::move: {
            for (auto c : crystals__) {
                guarded(*c, [&](Crystal& c) {
                    c.bands_->upload();
                    c.next(stage_t::bands, phase_t::occupancies);
                });
            }
            break;
        }
        case stage_t::bands: {
            for (auto c : crystals__) {
                guarded(*c, [&](Crystal& c) { c.bands_->upload(); });
            }
            together(
                    band_request,
                    [&](std::vector<Band_request>& r) {
                        diagonalize(backend__, r, max_work__);
                        for (auto& e : r) {
                            if (!e.error.empty()) {
                                repeat_alone(e);
                            }
                        }
                    },
                    [&](Crystal& c, Band_request const& r) {
                        c.counters_["h_applied"] += r.num_h_applied;
                        c.count_eig(r);
                        c.next(stage_t::host, phase_t::occupancies);
                    });
            break;
        }
        case stage_t::density: {
            together(
                    [](Crystal& c) {
                        Density_request r;
                        r.crystal = c.bands_.get();
                        r.density = &c.dft_->density();
                        r.split   = true;
                        return r;
                    },
                    [&](std::vector<Density_request>& r) { generate_valence(backend__, r); },
                    [](Crystal& c, Density_request const&) { c.next(stage_t::host, phase_t::potential); });
            break;
        }
        case stage_t::fetch: {
            for (auto c : crystals__) {
                guarded(*c, [&](Crystal& c) {
                    c.bands_->fetch_wave_functions();
                    c.next(stage_t::host, phase_t::end_of_scf);
                });
            }
            break;
        }
        case stage_t::close: {
            for (auto c : crystals__) {
                /* host memory is released by a worker */
                c->bands_->release_device();
                c->next(stage_t::host, c->failed_ ? phase_t::finish : c->phase_);
            }
            break;
        }
        default: {
            RTE_THROW("this is not a device stage: " + to_string(stage__));
        }
    }

    double t = std::chrono::duration<double>(clock_t::now() - t0).count();
    for (auto c : crystals__) {
        c->timers_["device_" + to_string(stage__)] += t;
    }
}

std::vector<Crystal*>
Crystal::join_bands(Backend& backend__, Open_band_solver& solver__, std::vector<Crystal*> const& crystals__)
{
    std::vector<Crystal*> out;
    auto const t0 = clock_t::now();
    for (auto c : crystals__) {
        c->timers_["wait_device"] += std::chrono::duration<double>(t0 - c->ready_since_).count();
        c->ready_since_ = t0;
        bool const open = c->stage_ == stage_t::open;
        try {
            if (open) {
                try {
                    c->bands_->to_device(backend__);
                } catch (std::bad_alloc const&) {
                    /* the free memory is in pieces: the stack has to give back its part */
                    c->bands_->release_device();
                    c->apart_ = true;
                    out.push_back(c);
                    continue;
                }
            } else {
                c->bands_->upload();
            }
            c->request_      = c->band_request();
            c->request_init_ = open && !c->wf_from_saved_;
            if (open && !c->request_init_) {
                c->bands_->upload();
            }
            c->wf_from_saved_ = false;
            solver__.add(c->request_, c->request_init_);
        } catch (std::bad_alloc const&) {
            c->fail("not enough memory on the device");
            out.push_back(c);
        } catch (std::exception const& e) {
            c->fail(e.what());
            out.push_back(c);
        }
    }
    return out;
}

std::vector<Crystal*>
Crystal::step_bands(Backend& backend__, Open_band_solver& solver__, std::vector<Crystal*> const& in_work__,
                    size_t max_work__)
{
    std::vector<Crystal*> out;
    auto leave = [&](Crystal& c) {
        c.timers_["device_bands"] += std::chrono::duration<double>(clock_t::now() - c.ready_since_).count();
        out.push_back(&c);
    };
    std::vector<Band_request*> finished;
    try {
        finished = solver__.step(max_work__);
    } catch (std::exception const& e) {
        /* nobody knows whose error it was: all are repeated one by one */
        std::string const reason = std::string("the whole stack: ") + e.what();
        solver__.clear();
        for (auto c : in_work__) {
            c->count_repeat("stack_repeated", reason);
            if (c->request_init_) {
                try {
                    std::vector<Band_request> r{c->band_request()};
                    initialize_subspace(backend__, r, max_work__);
                    if (!r[0].error.empty()) {
                        throw std::runtime_error(r[0].error);
                    }
                } catch (std::exception const& e1) {
                    c->fail(e1.what());
                }
            }
            if (!c->failed_) {
                c->apart_ = true;
                c->next(stage_t::bands, phase_t::occupancies);
            }
            leave(*c);
        }
        return out;
    }
    for (auto r : finished) {
        auto it = std::find_if(in_work__.begin(), in_work__.end(), [r](Crystal* c) { return &c->request_ == r; });
        if (it == in_work__.end()) {
            throw std::runtime_error("stacked engine: unknown request");
        }
        auto& c = **it;
        c.count_eig(*r);
        if (c.request_init_) {
            /* starting functions are ready */
            c.request_init_ = false;
            try {
                if (!r->error.empty()) {
                    throw std::runtime_error(r->error);
                }
                c.bands_->upload();
                c.request_ = c.band_request();
                solver__.add(c.request_, false);
                continue;
            } catch (std::exception const& e) {
                c.fail(e.what());
            }
        } else if (!r->error.empty()) {
            c.count_repeat("bands_repeated", r->error);
            c.apart_ = true;
            c.next(stage_t::bands, phase_t::occupancies);
        } else {
            c.counters_["h_applied"] += r->num_h_applied;
            c.next(stage_t::host, phase_t::occupancies);
        }
        leave(c);
    }
    return out;
}

} // namespace sirius::stacked
