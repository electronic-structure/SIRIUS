# mixer
Parameters of the mixer
 - **type**: Type of the mixer.
 - **beta**: Mixing parameter
 - **beta0**: For Anderson mixer only: minimum allowed value of mixing parameter beta
 - **max_history**: Number of history steps for Broyden-type mixers
 - **beta_scaling_factor**: For Anderson mixer only: scaling factor for mixing parameter beta
 - **use_hartree**: Use Hartree potential in the inner() product for residuals
 - **rms_min**: Minimum value of allowed RMS for the mixer.

# settings
Parameters of the 'settings' section influence numerical implementation.
 - **tol_ne**: tol_ne in Newton protocol
 - **nprii_vloc**: Point density (in a.u.^-1) for interpolating radial integrals of the local part of pseudopotential
 - **nprii_beta**: Point density (in a.u.^-1) for interpolating radial integrals of the beta projectors
 - **nprii_aug**: Point density (in a.u.^-1) for interpolating radial integrals of the augmentation operator
 - **nprii_rho_core**: Point density (in a.u.^-1) for interpolating radial integrals of the core charge density
 - **auto_enu_tol**: Tolerance to recompute the LAPW linearisation energies.
 - **fft_grid_size**: Initial dimenstions for the fine-grain FFT grid
 - **pseudo_grid_cutoff**: Hard cutoff of the pseudopotential radial grids (a.u.)
 - **use_coarse_fft_grid**: If true, coarse FFT grid is used to apply Hamiltonian and compute charge density from wave-functions.
 - **simple_lapw_ri**: Simplified calculation of LAPW radial integrals.
 - **radial_grid**: Default radial grid for LAPW species.
 - **sht_coverage**: Coverage of sphere in case of spherical harmonics transformation
 - **sht_lmax**: Maximum orbital quantum number for which spherical coverage need to be generated.
 - **fp32_to_fp64_rms**: Density RMS tolerance to switch to FP64 implementation. If zero, estimation of iterative solver tolerance is used.
 - **xc_use_lapl**: When true, use Laplacian in the expression for GGA; otherwise use divergence of gradient.
 - **smooth_initial_mag**: Use more expensive but more accurate way to compute initial magnetisation in PP-PW case.
 - **real_occupation_matrix**: Force occupation matrix of DFT+U+V method to be strictly real.

# unit_cell
Unit cell representation
 - **lattice_vectors**: Three non-collinear vectors of the primitive unit cell.
 - **lattice_vectors_scale**: Scaling factor for the lattice vectors
 - **atom_coordinate_units**: Type of atomic coordinates: lattice, atomic units or Angstroms
 - **atom_types**: List of atom type labels
 - **atom_files**: Mapping between atom type labels and atomic files
 - **atom_type_rmt**: Mapping between atom type labels and muffin-tin radii (LAPW only)
 - **atoms**: Atomic coordinates

# iterative_solver
Parameters of the iterative solver.
 - **type**: Type of the iterative solver.
 - **num_steps**: Number of steps (iterations) of the solver.
 - **subspace_size**: Size of the variational subspace is this number times the number of bands.
 - **locking**: Lock eigenvectors of the smallest eigenvalues when they have converged at restart.
 - **early_restart**: Restart early when the ratio unconverged vs lockable vectors drops below this threshold.
 - **energy_tolerance**: Tolerance for the eigen-energy difference \f$ |\epsilon_i^{old} - \epsilon_i^{new} | \f$
 - **residual_tolerance**: Tolerance for the residual L2 norm.
 - **relative_tolerance**: Relative tolerance for the residual L2 norm. (0 means this criterion is effectively not used.
 - **empty_states_tolerance**: Additional tolerance for empty states.
 - **min_tolerance**: Minimum tolerance of the iterative solver.
 - **converge_by_energy**: Defines the flavour of the iterative solver.
 - **min_num_res**: Minimum number of residuals to continue iterative diagonalization process.
 - **num_singular**: Number of singular components for the LAPW Davidson solver.
 - **init_eval_old**: Initialize eigen-values with previous (old) values.
 - **init_subspace**: Tell how to initialize the subspace.
 - **extra_ortho**: Orthogonalize the new subspace basis functions one more time in order to improve the numerical stability.
 - **min_occupancy**: Minimum occupancy below which the band is treated as being 'empty'
 - **tolerance_ratio**: Fine control of the empty states tolerance.
 - **tolerance_scale**: Scaling parameters of the iterative  solver tolerance.

# control
Control parameters
 - **mpi_grid_dims**: MPI grid is setting the parameters for blacs grid / band parallelisation, the rest is going to k-point parallelization.
 - **cyclic_block_size**: Block size for ScaLAPACK, ELPA, and DLA-Future.
 - **reduce_gvec**: Reduce G-vectors by inversion symmetry.
 - **std_evp_solver_name**: Standard eigen-value solver to use.
 - **gen_evp_solver_name**: Generalized eigen-value solver to use.
 - **fft_mode**: Coarse grid FFT mode (`serial` or `parallel`).
 - **processing_unit**: Main processing unit to use during the execution.
 - **rmt_max**: Maximum allowed muffin-tin radius in case of LAPW.
 - **spglib_tolerance**: Tolerance of the spglib in finding crystal symmetries
 - **verbosity**: Level of verbosity.
 - **verification**: Level of internal verification.
 - **num_bands_to_print**: Number of eigen-values that are printed to the standard output.
 - **print_stress**: If true then the stress tensor components are printed at the end of SCF run.
 - **print_forces**: If true then the atomic forces are printed at the end of SCF run.
 - **print_neighbors**: If true then the list of nearest neighbours for each atom is printed to the standard output.
 - **use_second_variation**: True if second-variational diagonalization is used in LAPW method.
 - **max_atom_chunk_size**: Maximum number of atoms per chunk when splitting the full atom index.
 - **beta_on_device**: True if whole set of beta-projectors can be allocated on device for the entire run.
 - **ortho_rf**: Orthogonalize LAPW radial functions.
 - **save_rf**: Save LAPW radial functions in text file for inspection.
 - **save_wf**: Save wave-functions.
 - **output**: Type of the output stream (stdout:, file:name)
 - **gvec_chunk_size**: Split local G-vectors in chunks to reduce the GPU memory consumption of augmentation operator.

# parameters
Parameters of the simulation.
 - **electronic_structure_method**: Type of electronic structure method.
 - **xc_functionals**: List of XC functionals (typically contains exchange term and correlation term).
 - **xc_functionals_weight**: Weight associated to each functional.
 - **core_relativity**: Type of core-states relativity in full-potential LAPW case.
 - **valence_relativity**: Type of valence states relativity in full-potential LAPW case.
 - **num_bands**: Number of bands.
 - **num_fv_states**: Number of first-variational states.
 - **smearing_width**: Width of the smearing delta-function in the units of [Ha].
 - **smearing**: Type of occupancy smearing.
 - **pw_cutoff**: Cutoff for plane-waves (for density and potential expansion) in the units of [a.u.^-1]
 - **veff_pw_cutoff**: Second cutoff for effective potential expansion in the units of [a.u.^-1]
 - **aw_cutoff**: Cutoff for augmented-wave functions.
 - **gk_cutoff**: Cutoff for |G+k| plane-waves in the units of [a.u.^-1].
 - **lmax_apw**: Maximum l for APW functions.
 - **lmax_rho**: Maximum l for density expansion in real spherical harmonics.
 - **lmax_pot**: Maximum l for potential expansion in real spherical harmonics.
 - **num_mag_dims**: Number of dimensions of the magnetization and effective magnetic field vector.
 - **auto_rmt**: A choice of scaleing muffin-tin radii automatically.
 - **ngridk**: Regular k-point grid for the SCF ground state.
 - **shiftk**: Shift in the k-point grid.
 - **vk**: Specific list of k-point coordinates.
 - **num_dft_iter**: Number of SCF iterations.
 - **energy_tol**: Tolerance in total energy change (in units of [Ha]).
 - **density_tol**: Tolerance for the density mixing.
 - **molecule**:  True if this is a molecule calculation.
 - **gamma_point**: True if gamma-point (real) version of the PW code is used.
 - **so_correction**: True if spin-orbit correction is applied.
 - **dftd3_correction**: True if the dft-d3 dispersion correction is applied.
 - **dftd4_correction**: True if the dft-d4 dispersion correction is applied.
 - **hubbard_correction**: True if Hubbard U correction is applied.
 - **use_symmetry**: True if symmetry is used.
 - **use_ibz**: Use irreducible Brillouin zone.
 - **nn_radius**: Radius of atom nearest-neighbour cluster.
 - **reduce_aux_bf**: Reduction of the auxiliary magnetic field at each SCF step.
 - **extra_charge**: Introduce extra charge to the system. Positive charge means extra holes, negative charge - extra electrons.
 - **fixed_mag**: Fixed magnetic moment
 - **xc_dens_tre**: XC density threshold (debug purposes).
 - **use_scf_correction**: True if SCF correction to total energy should be computed.
 - **precision_wf**: The floating point precision of the Kohn-Sham wave-functions.
 - **precision_hs**: The floating point precision of the Hamiltonian subspace matrices.
 - **precision_gs**: The final floating point precision of the ground state DFT calculation (dev options).

# nlcg
Non-linear conjugate gradient minimisation
 - **maxiter**: Maximum number of CG iterations
 - **restart**: CG restart
 - **tau**: Backtracking search, step parameter
 - **T**: Temperature in Kelvin
 - **kappa**: Scalar preconditioning of pseudo Hamiltonian
 - **tol**: CG tolerance
 - **processing_unit**: NLCG processing unit

# vcsqnm
Variable cell shape stabilized quasi Newton method (VC-SQNM)
 - **initial_step_size**: Initial step size
 - **nhist_max**: Maximal number of steps that will be stored in the history list
 - **lattice_weight**: Weight / size of the supercell that is used to transform lattice derivatives. Use a value between 1 and 2.
 - **alpha0**: Lower limit on the step size
 - **eps_subsp**: Lower limit on linear dependencies of basis vectors in history list
 - **forces_tol**: Total error tolerance on the atomic forces
 - **stress_tol**: Total error tolerance on the lattice stress
 - **num_steps**: Number of lattice relaxation steps

# dftd4
parameters controlling the dft-d4 correction
 - **method**: name of the xc functional that determinates the default parameters. It should match the XC functional from libxc
 - **damping**: Control the damping term of the correction D4 and all parameters associated to the correction
 - **damping_values**: Use the default values for the damping term if set to auto. If set to manual then the parameters section should be included
 - **three_body**: Include the three-body dispersion in the calculations
 - **cutoff_disp2**: Two-body dispersion cutoff (Bohr)
 - **cutoff_disp3**: Three-body dispersion cutoff (Bohr)
 - **cutoff_cn**: Coordination-number cutoff (Bohr)
 - **cutoff_width2**: Two-body smooth switching width (Bohr); zero disables smoothing
 - **cutoff_width3**: Three-body smooth switching width (Bohr); zero disables smoothing
 - **parameters**: parameters controlling the damping.

# dftd3
parameters controlling the dft-d3 correction
 - **three_body**: Include the three-body dispersion in the calculations
 - **cutoff_disp2**: Two-body dispersion cutoff (Bohr)
 - **cutoff_disp3**: Three-body dispersion cutoff (Bohr)
 - **cutoff_cn**: Coordination-number cutoff (Bohr)
 - **cutoff_width2**: Two-body smooth switching width (Bohr); zero disables smoothing
 - **cutoff_width3**: Three-body smooth switching width (Bohr); zero disables smoothing
 - **method**: name of the xc functional that determinates the default parameters. It should match the XC functional from libxc
 - **damping**: Control the damping term of the correction D4 and all parameters associated to the correction
 - **damping_values**: Use the default values for the damping term if set to auto. If set to manual then the parameters section should be included
 - **parameters**: parameters controlling the damping.

# hubbard
Hubbard U correction
 - **subspace_method**: Method to use for generating the Hubbard subspace. [none] bare Hubbard orbitals,  [full_orthogonaliation] use all atomic wave functions to generate the Hubbard subspace, [normalize] normalize the original Hubbard wave functions, [orthogonalize] orthogonalize the Hubbard wave functions
 - **simplified**: If true, simplified version of Hubbard correction is used.
 - **local**: Description of the on-site (local) Hubbard interaction
 - **nonlocal**: Description of the off-site (nonlocal) Hubbard interaction
 - **constraint**: Constrained Hubbard calculation

