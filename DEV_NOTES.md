# Development notes

Marching cubes could size its bounding box automatically by sampling the density
across all six faces of a candidate box and expanding it until every sampled
density is comfortably below the target iso-density. A tighter box should speed
up marching cubes by reducing the number of grid cells it visits. This is a
low-priority optimization because marching cubes is currently not the bottleneck.

## Integrating an evaluated density with qc-grid

In qc-grid 0.0.9, `grid.integrate(rho)` computes the weighted sum of the
supplied density values in one NumPy `einsum` call. It has no thread-count
option. On a propane PBE/def2-SVP grid with 59,832 points, qc-gbasis took
0.785 s to evaluate the density. Integrating those values took 34 µs with
the stock qc-grid call and 290 µs when split into four blocks on a reused
four-thread pool. Both integrals agreed to floating-point precision.

For grids of this size, keep the stock integration call and focus
parallelization work on density evaluation.

## Visibility of EXPORT_ENVO

`qcp_dens_exe.py EXPORT_ENVO` is a developer command for maintaining Conda
recipes. Keep it listed in the general CLI help for now. A future release could
hide it from that listing while keeping it callable by name.

### KLD memory use and spherical averaging

For positive quadratic Gaussian fits on matching atom-centered grids, the
OpenMP kernel computes stockholder fractions at each point and immediately
accumulates the global KLD and each site's local contribution. It writes the
owning atom's assigned density into a single atomic-grid buffer. After all
tiles on that grid finish, qc-grid takes the spherical average and the evaluator
integrates the radial KLD before advancing to the next atom. Other supported
partition representations use the general tiled evaluator.

On the 3,261,600-point C24H12 grid (300 radial × 302 angular points per atom),
two in-memory runs took 4.92 and 4.94 s with one tile worker, four OpenMP threads
and 8,192-point tiles. The previous implementation took 12.45 and 12.29 s on
the same inputs. The radial step took about 0.05 s. Timings exclude grid
construction and evaluation of the molecular density. In a subsequent layout
comparison at the same four-thread budget and 8,192-point tile size, one tile
worker took 2.83–2.92 s, two took 3.52 s, and four took 3.54–3.73 s. Use one
worker and four OpenMP threads for this fixture. The 4,096-point tiles were
close to 8,192; smaller tiles showed greater timing variability.

Checkpoint validation still rebuilds the full molecular grid and loads the
archived grid arrays together. Streaming validation atom by atom could reduce
that peak independently of the averaging routine. Reducing the averaging
workspace below one atom is more involved because qc-grid's
`AtomGrid.integrate_angular_coordinates` takes values for the entire atomic grid.
A streaming replacement would need to accumulate the Lebedev-weighted AIM
density per shell across tile boundaries, normalize by 4π, and finish the
spherical average before applying the KLD logarithm. Validate the shell averages
and radial KLDs against qc-grid before adopting such a replacement.
