/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file beta_projectors_strain_deriv.hpp
 *
 *  \brief Contains declaration and implementation of sirius::Beta_projectors_strain_deriv class.
 */

#ifndef __BETA_PROJECTORS_STRAIN_DERIV_HPP__
#define __BETA_PROJECTORS_STRAIN_DERIV_HPP__

#include "beta_projectors_base.hpp"

namespace sirius {

/// Compute derivative of beta-projectors with respect to strain tensor.
/**
*  First way to take strain derivative of beta-projectors (here and below \f$ {\bf G+k} = {\bf q} \f$):
*  \f[
*  \frac{\partial}{\partial \varepsilon_{\mu \nu}}
*  \beta_{\xi}^{\alpha}({\bf q}) =
*    -\frac{4\pi}{2\sqrt{\Omega}} \delta_{\mu \nu} e^{-i{\bf q r_{\alpha}}}(-i)^{\ell}
*    R_{\ell m}(\theta_q, \phi_q) \int \beta_{\ell}(r) j_{\ell}(q r) r^2 dr + \\
*    \frac{4\pi}{\sqrt{\Omega}} e^{-i{\bf q r_{\alpha}}}(-i)^{\ell}
*    \frac{\partial R_{\ell m}(\theta_q, \phi_q)}{\partial \varepsilon_{\mu \nu}}
*      \int \beta_{\ell}(r) j_{\ell}(q r) r^2 dr + \\
*    \frac{4\pi}{\sqrt{\Omega}} e^{-i{\bf q r_{\alpha}}}(-i)^{\ell} R_{\ell m}(\theta_q, \phi_q)
*       \int \beta_{\ell}(r) \frac{\partial j_{\ell}(q r)}{\partial \varepsilon_{\mu \nu}} r^2 dr = \\
*    \frac{4\pi}{\sqrt{\Omega}} e^{-i{\bf q r_{\alpha}}}(-i)^{\ell}
*    \Bigg[ \int \beta_{\ell}(r) j_{\ell}(q r) r^2 dr
*    \Big(\frac{\partial R_{\ell m}(\theta_q, \phi_q)}{\partial \varepsilon_{\mu \nu}} -
*    \frac{1}{2} R_{\ell m}(\theta_q, \phi_q) \delta_{\mu \nu}\Big) + R_{\ell m}(\theta_q, \phi_q)
*    \int \beta_{\ell}(r) \frac{\partial j_{\ell}(q r)}{\partial \varepsilon_{\mu \nu}} r^2 dr \Bigg]
*  \f]
*
*  Strain derivative of the real spherical harmonics:
*  \f[
*    \frac{\partial R_{\ell m}(\theta, \phi)}{\partial \varepsilon_{\mu \nu}} =
*      \sum_{\tau} \frac{\partial R_{\ell m}(\theta, \phi)}{\partial q_{\tau}} \frac{\partial q_{\tau}}{\partial
*   \varepsilon_{\mu \nu}} = -q_{\mu} \frac{\partial R_{\ell m}(\theta, \phi)}{\partial q_{\nu}}
*  \f]
*  For the derivatives of spherical harmonics over Cartesian components of vector please refer to
*  the sht::dRlm_dr function.
*
*  Strain derivative of spherical Bessel function integral:
*  \f[
*    \int \beta_{\ell}(r) \frac{\partial j_{\ell}(qr) }{\partial \varepsilon_{\mu \nu}}  r^2 dr =
*     \int \beta_{\ell}(r) \frac{\partial j_{\ell}(qr) }{\partial q} \frac{-q_{\mu} q_{\nu}}{q} r^2 dr
*  \f]
*  Second way to compute strain derivative of beta-projectors is trough Gaunt coefficients:
*  \f[
*   \frac{\partial}{\partial \varepsilon_{\mu \nu}} \beta_{\xi}^{\alpha}({\bf q}) =
*   -\frac{1}{2\sqrt{\Omega}} \delta_{\mu \nu} \int e^{-i{\bf q r}} \beta_{\xi}^{\alpha}({\bf r}) d{\bf r} +
*   \frac{1}{\sqrt{\Omega}} \int i r_{\nu} q_{\mu} e^{-i{\bf q r}} \beta_{\xi}^{\alpha}({\bf r}) d{\bf r}
*  \f]
*  (second term comes from the strain derivative of \f$ e^{-i{\bf q r}} \f$). Remembering that \f$ {\bf r} \f$ is
*  proportional to p-like real spherical harmonics, we can rewrite the second part of beta-projector derivative as:
*  \f[
*   \frac{1}{\sqrt{\Omega}} \int i r_{\nu} q_{\mu} e^{-i{\bf q r}} \beta_{\xi}^{\alpha}({\bf r}) d{\bf r} =
*    \frac{1}{\sqrt{\Omega}} i q_{\mu} \int r \bar R_{1 \nu}(\theta, \phi) 4\pi \sum_{\ell_3 m_3} (-i)^{\ell_3}
*   R_{\ell_3 m_3}(\theta_q, \phi_q) R_{\ell_3 m_3}(\theta, \phi) j_{\ell_3}(q r) \beta_{\ell_2}^{\alpha}(r)
*   R_{\ell_2 m_2}(\theta, \phi) d{\bf r} = \\
*   \frac{4 \pi}{\sqrt{\Omega}} i q_{\mu} \sum_{\ell_3 m_3} (-i)^{\ell_3} R_{\ell_3 m_3}(\theta_q, \phi_q)
*      \langle \bar R_{1\nu} | R_{\ell_3 m_3} | R_{\ell_2 m_2} \rangle
*      \int j_{\ell_3}(q r) \beta_{\ell_2}^{\alpha}(r) r^3 dr
*  \f]
*  where
*  \f[
*    \bar R_{1 x}(\theta, \phi) = -2 \sqrt{\frac{\pi}{3}} R_{11}(\theta, \phi) = \sin(\theta) \cos(\phi) \\
*    \bar R_{1 y}(\theta, \phi) = -2 \sqrt{\frac{\pi}{3}} R_{1-1}(\theta,\phi) = \sin(\theta) \sin(\phi) \\
*    \bar R_{1 z}(\theta, \phi) = 2 \sqrt{\frac{\pi}{3}} R_{10}(\theta, \phi) = \cos(\theta)
*  \f]
*/
template <typename T>
class Beta_projectors_strain_deriv : public Beta_projectors_base<T>
{
  private:
    void
    generate_pw_coefs_t()
    {
        PROFILE("sirius::Beta_projectors_strain_deriv::generate_pw_coefs_t");

        if (!this->num_beta_t()) {
            return;
        }

        auto& uc = this->ctx_.unit_cell();

        std::vector<int> offset_t(uc.num_atom_types());
        std::generate(offset_t.begin(), offset_t.end(), [n = 0, iat = 0, &uc]() mutable {
            int offs = n;
            n += uc.atom_type(iat++).mt_basis_size();
            return offs;
        });

        auto& beta_ri0 = *this->ctx_.ri().beta_;
        auto& beta_ri1 = *this->ctx_.ri().beta_djl_;

        int lmax  = uc.lmax();
        int lmmax = sf::lmmax(lmax);
        int ngk   = this->num_gkvec_loc();

        /* real spherical harmonics, their derivatives and G+k; the index of G+k is the first one because the loops over
         * G+k are the inner ones */
        mdarray<double, 2> rlm_g({ngk, lmmax});
        mdarray<double, 3> rlm_dg({ngk, lmmax, 3});
        mdarray<double, 2> gk({ngk, 3});
        std::vector<double> gk_len(ngk);
        std::vector<double> inv_len(ngk);

        #pragma omp parallel
        {
            std::vector<double> rlm(lmmax);
            mdarray<double, 2> drlm({lmmax, 3});
            #pragma omp for schedule(static)
            for (int igkloc = 0; igkloc < ngk; igkloc++) {
                auto gvc = this->gkvec_.gkvec_cart(gvec_index_t::local(igkloc));
                /* vs = {r, theta, phi} */
                auto gvs = r3::spherical_coordinates(gvc);

                sf::spherical_harmonics(lmax, gvs[1], gvs[2], rlm.data());
                sf::dRlm_dr(lmax, gvc, drlm);

                gk_len[igkloc]  = gvs[0];
                inv_len[igkloc] = (gvs[0] < 1e-10) ? 0 : 1.0 / gvs[0];
                for (int lm = 0; lm < lmmax; lm++) {
                    rlm_g(igkloc, lm) = rlm[lm];
                    for (int x = 0; x < 3; x++) {
                        rlm_dg(igkloc, lm, x) = drlm(lm, x);
                    }
                }
                for (int x = 0; x < 3; x++) {
                    gk(igkloc, x) = gvc[x];
                }
            }
        }

        /* (-i)^l * 4 * pi / sqrt(omega) */
        std::vector<std::complex<double>> zl(lmax + 1);
        for (int l = 0; l <= lmax; l++) {
            zl[l] = std::pow(std::complex<double>(0, -1), l) * fourpi / std::sqrt(uc.omega());
        }

        /* compute d <G+k|beta> / d epsilon_{mu, nu} */
        for (int iat = 0; iat < uc.num_atom_types(); iat++) {
            auto& atom_type = uc.atom_type(iat);
            int nbf         = atom_type.mt_basis_size();
            int nrf         = atom_type.mt_radial_basis_size();
            if (!nbf) {
                continue;
            }

            /* radial integrals and their derivatives */
            mdarray<double, 2> ri0({ngk, nrf});
            mdarray<double, 2> ri1({ngk, nrf});
            #pragma omp parallel for schedule(static)
            for (int igkloc = 0; igkloc < ngk; igkloc++) {
                auto v0 = beta_ri0.values(iat, gk_len[igkloc]);
                auto v1 = beta_ri1.values(iat, gk_len[igkloc]);
                for (int i = 0; i < nrf; i++) {
                    ri0(igkloc, i) = v0(i);
                    ri1(igkloc, i) = v1(i);
                }
            }

            #pragma omp parallel for schedule(static)
            for (int xi = 0; xi < nbf; xi++) {
                int lm    = atom_type.indexb(xi).lm;
                int idxrf = atom_type.indexb(xi).idxrf;
                auto z    = zl[atom_type.indexb(xi).am.l()];

                double const* r  = &rlm_g(0, lm);
                double const* v0 = &ri0(0, idxrf);
                double const* v1 = &ri1(0, idxrf);
                for (int nu = 0; nu < 3; nu++) {
                    double const* dr   = &rlm_dg(0, lm, nu);
                    double const* g_nu = &gk(0, nu);
                    for (int mu = 0; mu < 3; mu++) {
                        double p           = (mu == nu) ? 0.5 : 0;
                        double const* g_mu = &gk(0, mu);
                        auto* out = reinterpret_cast<T*>(&this->pw_coeffs_t_(0, offset_t[iat] + xi, mu + nu * 3));
                        #pragma omp simd
                        for (int ig = 0; ig < ngk; ig++) {
                            double d1       = v0[ig] * (-g_mu[ig] * dr[ig] - p * r[ig]);
                            double d2       = v1[ig] * r[ig] * (-g_mu[ig] * g_nu[ig] * inv_len[ig]);
                            out[2 * ig]     = static_cast<T>(z.real() * (d1 + d2));
                            out[2 * ig + 1] = static_cast<T>(z.imag() * (d1 + d2));
                        }
                    }
                }
            }
        }
    }

  public:
    Beta_projectors_strain_deriv(Simulation_context& ctx__, fft::Gvec const& gkvec__)
        : Beta_projectors_base<T>(ctx__, gkvec__, 9)
    {
        generate_pw_coefs_t();
    }
};

} // namespace sirius

#endif
