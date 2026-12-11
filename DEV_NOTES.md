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
