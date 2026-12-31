/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file energy.cpp
 *
 *  \brief Total energy terms.
 */

#include "energy.hpp"
#include "core/json.hpp"

namespace sirius {

double
ewald_energy(Simulation_context const& ctx, fft::Gvec const& gvec, Unit_cell const& unit_cell)
{
    double alpha{ctx.ewald_lambda()};
    double ewald_g{0};

    #pragma omp parallel for reduction(+ : ewald_g)
    for (int igloc = gvec.skip_g0(); igloc < gvec.count(); igloc++) {
        double g2 = std::pow(gvec.gvec_len(gvec_index_t::local(igloc)), 2);

        std::complex<double> rho(0, 0);

        for (int ia = 0; ia < unit_cell.num_atoms(); ia++) {
            rho += ctx.gvec_phase_factor(gvec.gvec(gvec_index_t::local(igloc)), ia) *
                   static_cast<double>(unit_cell.atom(ia).zn());
        }

        ewald_g += std::pow(std::abs(rho), 2) * std::exp(-g2 / 4 / alpha) / g2;
    }

    ctx.comm().allreduce(&ewald_g, 1);
    if (gvec.reduced()) {
        ewald_g *= 2;
    }
    /* remaining G=0 contribution */
    ewald_g -= std::pow(unit_cell.num_electrons(), 2) / alpha / 4;
    ewald_g *= (twopi / unit_cell.omega());

    /* remove self-interaction */
    for (int ia = 0; ia < unit_cell.num_atoms(); ia++) {
        ewald_g -= std::sqrt(alpha / pi) * std::pow(unit_cell.atom(ia).zn(), 2);
    }

    double ewald_r{0};
    #pragma omp parallel for reduction(+ : ewald_r)
    for (int ia = 0; ia < unit_cell.num_atoms(); ia++) {
        for (int i = 1; i < unit_cell.num_nearest_neighbours(ia); i++) {
            int ja   = unit_cell.nearest_neighbour(i, ia).atom_id;
            double d = unit_cell.nearest_neighbour(i, ia).distance;
            ewald_r += 0.5 * unit_cell.atom(ia).zn() * unit_cell.atom(ja).zn() * std::erfc(std::sqrt(alpha) * d) / d;
        }
    }

    return (ewald_g + ewald_r);
}

double
energy_vxc(Density const& density, Potential const& potential)
{
    return potential.energy_vxc(density);
}

double
energy_exc(Density const& density, Potential const& potential)
{
    return potential.energy_exc(density);
}

double
energy_vha(Potential const& potential)
{
    return potential.energy_vha();
}

double
energy_bxc(Density const& density, Potential const& potential)
{
    double ebxc{0};
    for (int j = 0; j < density.ctx().num_mag_dims(); j++) {
        auto const& b = potential.effective_magnetic_field(j);
        /* without the symmetrization the field of a point of the grid is still that of the XC functional */
        ebxc += (potential.pw_only() && density.ctx().use_symmetry()) ? sirius::inner_pw(density.mag(j).rg(), b.rg())
                                                                      : sirius::inner(density.mag(j), b);
    }
    return potential.lapw_point_xc() ? ebxc + potential.lapw_xc_contractions(density).magnetic : ebxc;
}

double
energy_enuc(Simulation_context const& ctx, Potential const& potential)
{
    auto& unit_cell = ctx.unit_cell();
    double enuc{0};
    if (ctx.full_potential()) {
        for (auto it : unit_cell.spl_num_atoms()) {
            int zn = unit_cell.atom(it.i).zn();
            enuc -= 0.5 * zn * potential.vh_el(it.i);
        }
        ctx.comm().allreduce(&enuc, 1);
    }
    return enuc;
}

double
energy_vloc(Density const& density, Potential const& potential)
{
    double result = sirius::inner(potential.local_potential(), density.rho().rg());
    if (density.ctx().cb().external_xc_) {
        result -= density.ctx().cfg().parameters().extra_charge() * potential.local_potential().f_0().real();
    }
    return result;
}

double
eval_sum(Density const& density, K_point_set const& kset)
{
    return density.core_eval_sum() + kset.valence_eval_sum();
}

double
energy_veff(Density const& density, Potential const& potential)
{
    double result = (potential.pw_only() ? sirius::inner_pw(density.rho().rg(), potential.effective_potential().rg())
                                         : sirius::inner(density.rho(), potential.effective_potential())) -
                    potential.external_xc_background_contraction() + potential.energy_external_augmentation(density);
    if (potential.lapw_point_xc()) {
        return result + potential.lapw_xc_contractions(density).rho;
    }
    if (density.ctx().cb().external_xc_) {
        // The Hartree potential has zero cell average; the remaining background is the local PP term.
        result -= density.ctx().cfg().parameters().extra_charge() * potential.local_potential().f_0().real();
    }
    return result;
}

double
energy_kin(Simulation_context const& ctx, K_point_set const& kset, Density const& density, Potential const& potential)
{
    return eval_sum(density, kset) - energy_veff(density, potential) - energy_bxc(density, potential) -
           potential.energy_vtau(density);
}

double
ks_energy(Simulation_context const& ctx, std::map<std::string, double> const& energies)
{
    double tot_en{0};

    switch (ctx.electronic_structure_method()) {
        case electronic_structure_method_t::full_potential_lapwlo: {
            tot_en = energies.at("ekin") + energies.at("exc") + 0.5 * energies.at("vha") + energies.at("enuc");
            if (ctx.cfg().parameters().dftd4_correction()) {
                tot_en += energies.at("dftd4_energy");
            }
            break;
        }

        case electronic_structure_method_t::pseudopotential: {
            tot_en = energies.at("valence_eval_sum") - energies.at("vxc") - energies.at("bxc") -
                     energies.at("PAW_one_elec");
            tot_en += -0.5 * energies.at("vha") + energies.at("exc") + energies.at("PAW_total_energy") +
                      energies.at("ewald");
            if (energies.count("vtau")) {
                tot_en -= energies.at("vtau");
            }
            if (ctx.hubbard_correction()) {
                tot_en += energies.at("hubbard_energy") - energies.at("hubbard_one_el_contribution");
            }
            if (ctx.cfg().parameters().dftd3_correction()) {
                tot_en += energies.at("dftd3_energy");
            }
            if (ctx.cfg().parameters().dftd4_correction()) {
                tot_en += energies.at("dftd4_energy");
            }
            break;
        }
    }

    return tot_en;
}

double
ks_energy(Simulation_context const& ctx, K_point_set const& kset, Density const& density, Potential const& potential)
{
    return ks_energy(ctx, total_energy_components(ctx, kset, density, potential));
}

/** Total energy is an alias for Kohn-Sham total energy. It is computed without entropy contribution. */
double
total_energy(Simulation_context const& ctx, K_point_set const& kset, Density const& density, Potential const& potential)
{
    return ks_energy(ctx, kset, density, potential);
}

/** F = E - TS, where -TS is the entropy sum. */
double
free_energy(Simulation_context const& ctx, K_point_set const& kset, Density const& density, Potential const& potential)
{
    return ks_energy(ctx, kset, density, potential) + kset.entropy_sum();
}

std::map<std::string, double>
total_energy_components(Simulation_context const& ctx, K_point_set const& kset, Density const& density,
                        Potential const& potential)
{
    std::map<std::string, double> table;
    switch (ctx.electronic_structure_method()) {
        case electronic_structure_method_t::full_potential_lapwlo: {
            table["ekin"]         = energy_kin(ctx, kset, density, potential);
            table["exc"]          = energy_exc(density, potential);
            table["vha"]          = energy_vha(potential);
            table["enuc"]         = energy_enuc(ctx, potential);
            table["dftd3_energy"] = energy_dftd3(potential);
            table["dftd4_energy"] = energy_dftd4(potential);
            break;
        }

        case electronic_structure_method_t::pseudopotential: {
            table["valence_eval_sum"] = kset.valence_eval_sum();
            table["vxc"]              = energy_vxc(density, potential);
            table["bxc"]              = energy_bxc(density, potential);
            table["PAW_one_elec"]     = potential.PAW_one_elec_energy(density);
            table["vha"]              = energy_vha(potential);
            table["exc"]              = energy_exc(density, potential);
            table["ewald"]            = potential.ewald_energy();
            table["PAW_total_energy"] = potential.PAW_total_energy(density);
            table["dftd3_energy"]     = energy_dftd3(potential);
            table["dftd4_energy"]     = energy_dftd4(potential);
            break;
        }
    }

    if (ctx.hubbard_correction()) {
        table["hubbard_one_el_contribution"] = one_electron_energy_hubbard(density, potential);
        table["hubbard_energy"]              = ::sirius::hubbard_energy(density);
    }

    table["entropy"] = kset.entropy_sum();
    if (potential.has_kinetic_potential()) {
        table["vtau"] = potential.energy_vtau(density);
    }

    return table;
}

double
hubbard_energy(Density const& density)
{
    if (density.ctx().hubbard_correction()) {
        return energy(density.occupation_matrix());
    } else {
        return 0.0;
    }
}

double
one_electron_energy(Density const& density, Potential const& potential)
{
    return energy_vha(potential) + energy_vxc(density, potential) + energy_bxc(density, potential) +
           potential.PAW_one_elec_energy(density) + one_electron_energy_hubbard(density, potential) +
           potential.energy_vtau(density);
}

double
one_electron_energy_hubbard(Density const& density, Potential const& potential)
{
    auto& ctx = density.ctx();
    if (ctx.hubbard_correction()) {
        return one_electron_energy_hubbard(density.occupation_matrix(), potential.hubbard_potential());
    }
    return 0.0;
}

double
energy_potential(Density const& density, Potential const& potential, bool density_pw_only__)
{
    if (density_pw_only__) {
        double e = sirius::inner_pw(density.rho().rg(), potential.effective_potential().rg()) +
                   potential.PAW_one_elec_energy(density) + ::sirius::hubbard_energy(density);
        for (int j = 0; j < density.ctx().num_mag_dims(); j++) {
            e += sirius::inner_pw(density.mag(j).rg(), potential.effective_magnetic_field(j).rg());
        }
        return e;
    }
    const double e = energy_veff(density, potential) + energy_bxc(density, potential) +
                     potential.PAW_one_elec_energy(density) + ::sirius::hubbard_energy(density) +
                     potential.energy_vtau(density);
    return e;
}

double
energy_dftd3(Potential const& potential)
{
    double e = 0.0;

    if (potential.ctx().cfg().parameters().dftd3_correction())
        e = potential.dftd3_ctx().energy();

    return e;
}

double
energy_dftd4(Potential const& potential)
{
    double e = 0.0;

    if (potential.ctx().cfg().parameters().dftd4_correction())
        e = potential.dftd4_ctx().energy();

    return e;
}
nlohmann::json
energy_dict(Simulation_context const& ctx__, K_point_set const& kset__, Density const& density__,
            Potential const& potential__, double scf_correction__)
{
    nlohmann::json dict;

    dict["energy"] = nlohmann::json::object();

    dict["energy"]["total"]          = total_energy(ctx__, kset__, density__, potential__) + scf_correction__;
    dict["energy"]["free"]           = free_energy(ctx__, kset__, density__, potential__) + scf_correction__;
    dict["energy"]["vha"]            = energy_vha(potential__);
    dict["energy"]["vxc"]            = energy_vxc(density__, potential__);
    dict["energy"]["exc"]            = energy_exc(density__, potential__);
    dict["energy"]["bxc"]            = energy_bxc(density__, potential__);
    dict["energy"]["veff"]           = energy_veff(density__, potential__);
    dict["energy"]["eval_sum"]       = eval_sum(density__, kset__);
    dict["energy"]["kin"]            = energy_kin(ctx__, kset__, density__, potential__);
    dict["energy"]["ewald"]          = potential__.ewald_energy();
    dict["energy"]["scf_correction"] = scf_correction__;
    dict["energy"]["entropy_sum"]    = kset__.entropy_sum();
    dict["efermi"]                   = kset__.energy_fermi();
    dict["band_gap"]                 = kset__.band_gap();
    dict["energy"]["dftd3"]          = energy_dftd3(potential__);
    dict["energy"]["dftd4"]          = energy_dftd4(potential__);
    if (ctx__.full_potential()) {
        dict["energy"]["core_eval_sum"] = density__.core_eval_sum();
        dict["energy"]["enuc"]          = energy_enuc(ctx__, potential__);
        dict["core_leakage"]            = density__.core_leakage();
    } else {
        dict["energy"]["vloc"] = energy_vloc(density__, potential__);
    }

    return dict;
}

} // namespace sirius
