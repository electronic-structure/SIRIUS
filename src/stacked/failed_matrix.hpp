/* This file is part of SIRIUS electronic structure library.
 *
 * Copyright (c), ETH Zurich.  All rights reserved.
 *
 * Please, refer to the LICENSE file in the root directory.
 * SPDX-License-Identifier: BSD-3-Clause
 */

/** \file failed_matrix.hpp
 *
 *  \brief Files with matrices for which an eigen-value solver has failed.
 */

#ifndef __STACKED_FAILED_MATRIX_HPP__
#define __STACKED_FAILED_MATRIX_HPP__

#include <atomic>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace sirius::stacked {

/// Write a matrix into the folder SIRIUS_STACKED_DUMP; returns the name of the file or an empty string.
/** The first line is a comment, the second one the size. Then come real and imaginary parts by columns, written as
 *  hexadecimal numbers without rounding. Nothing is written if the variable is not set or if this program has already
 *  written max_files__ files. */
inline std::string
save_failed_matrix(std::vector<std::complex<double>> const& a__, int n__, std::string comment__, int max_files__ = 20)
{
    static std::atomic<int> num_files{0};
    char const* folder = std::getenv("SIRIUS_STACKED_DUMP");
    if (!folder || !*folder || num_files >= max_files__) {
        return "";
    }
    std::string name;
    std::FILE* f{nullptr};
    /* several programs can use the same folder */
    for (int i = 0; i < 1000 && !f; i++) {
        name = std::string(folder) + "/matrix_" + std::to_string(i) + ".txt";
        f    = std::fopen(name.c_str(), "wx");
    }
    if (!f) {
        return "";
    }
    num_files++;
    for (auto& c : comment__) {
        c = c == '\n' ? ' ' : c;
    }
    std::fprintf(f, "# %s\n%i\n", comment__.c_str(), n__);
    for (int i = 0; i < n__ * n__; i++) {
        std::fprintf(f, "%a %a\n", a__[i].real(), a__[i].imag());
    }
    std::fclose(f);
    return name;
}

/// Read such a file; returns the size, 0 if this is not possible.
inline int
read_matrix(std::string const& name__, std::vector<std::complex<double>>& a__)
{
    std::FILE* f = std::fopen(name__.c_str(), "r");
    if (!f) {
        return 0;
    }
    int c;
    do {
        c = std::fgetc(f);
    } while (c != '\n' && c != EOF);
    int n{0};
    bool ok = std::fscanf(f, "%d", &n) == 1 && n > 0 && n < 100000;
    a__.assign(ok ? static_cast<size_t>(n) * n : 0, 0.0);
    for (auto& z : a__) {
        double x{0}, y{0};
        ok = ok && std::fscanf(f, "%la %la", &x, &y) == 2;
        z  = std::complex<double>(x, y);
    }
    std::fclose(f);
    return ok ? n : 0;
}

} // namespace sirius::stacked

#endif
