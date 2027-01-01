# v0.6.5

- Evaluate cumulative ESP ranks zero through five in one tiled Fortran traversal.
  Only requested cutoffs get output vectors. MUL_ESP and ESP_DIFF remain separate.
- Reuse the two full-surface percentile orderings for regional statistics in both
  commands with the updated qcp_objects dependency.
- Integrate sampled ISA profiles with OpenMP and report the total monopole
  charge and signed charge error in DMP results. Rebuild the native libraries
  when upgrading.

# v0.6.4 (unreleased)

- Clip negative radial KLD averages down to -1e-12 electrons per cubic bohr
  from signed angular weights on nonnegative samples. Warn and report the
  corrected charge only when the negative magnitude exceeds 1e-18.

# v0.6.3

- Correct negligible negative spherical averages in radial KLD when signed angular
  weights act on nonnegative samples. Warn and set them to zero only within both
  limits of 1e-18 electrons per cubic bohr and 1e-18 electrons per site.

# v0.6.2

- Reconstruct sampled ISA densities on the fit grid for DMP and KLD.

# v0.6.1

- Evaluate cumulative multipole cutoffs in a single tiled pass per source and center.
- Compare trial maps against a shared density reference with ESP_DIFF. Report per-trial timings and statistics.

# v0.6.0

- Add temporary NPZ surfaces and potentials, portable output settings and molecular ESP evaluation.
