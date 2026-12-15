# density_operations
Operations based on density evaluations. 

* Compute iso-density surfaces.
  `IsoDensSurf` evaluates the electron density on a regular 3D grid using the
  orbital basis and SCF density matrix from a formatted checkpoint (`.fchk`) file.
  It then uses `skimage.measure.marching_cubes` to interpolate where the density
  crosses the chosen threshold (default 0.001 electrons/bohr³) and returns the
  surface as vertices and triangular faces.
* Evaluates ESP for a given surface
* Evaluate multipolar ESP for a given surface.

Using the qc-grid[^1] and qc-basis[^2] packages for density evaluations.

## Command line

Run `qcp_dens_exe.py --help` for the command list or `qcp_dens_exe.py ISODENS --help`
for the surface options. These four commands execute immediately.

```bash
qcp_dens_exe.py ISODENS water.fchk --iso_dens 0.001 --grid_spacing 0.2 -o surface.json
qcp_dens_exe.py ESP --dens water.fchk --surf surface.json -o esp.json
qcp_dens_exe.py MUL_ESP --mom water.mom --grid surface.json -o multipole-map.json
qcp_dens_exe.py EXPORT_ENVO --in-place -f install/qcp_dens_env.yml
```

### Automatic density evaluation settings

`DensityEvaluator(molecule).evaluate(points)` selects a batch size and BLAS
thread count from the number of points, AO basis size, and available threads.
Pass `max_threads` or `batch_size` when constructing the evaluator to limit
threads or set an explicit batch size. The ESP driver reuses a prepared
evaluator across density calls. The calibration data, timing matrix, and
reproduction commands are in the [density evaluation investigation](investigations/density_evaluation/README.md).

Density-evaluation wall time depends on the number of evaluation points, the
number of atomic-orbital (AO) basis functions, the points per batch, and the
thread count. With a process pool, record the worker count and the BLAS threads
per worker separately. The throughput benchmarks report seconds per 100,000
points, measured from dispatch of the first batch through assembly of the
density array with the workers ready.

For a large grid with many full batches, total evaluation time grows roughly
in proportion to the point count. On a fixed machine with a similar point
distribution, the **time per point** approaches a rate governed by basis size,
batch size, and parallelism. For these grids, select the batch size and thread
count as a function of AO basis size within the available CPU budget. For
small grids, also use the actual point count when choosing settings because a
partial batch or idle workers can dominate the timing.

For a single process, `choose_large_grid_settings(n_basis, max_threads)` in
`qcp_density_operations.density_eval` returns the recommended batch size and
BLAS thread count. It uses the nearest measured basis size on a logarithmic
scale and prefers fewer threads within 5% of the best estimated time per
point. The evaluator uses this steady-state rule when the grid contains at
least 20 of the largest candidate batches. The timing profile can be rebuilt
from new benchmark data without changing the selection rule.

For a process pool with one BLAS thread per worker, use
`choose_worker_batch_size(n_basis, workers, n_points=...)` from the same
module. It scales the measured 1,380-AO reference batch by `1380 / n_basis`
and rounds down to whole points. This keeps the number of AO values per
worker batch approximately constant. Passing the grid size also limits the
batch so that a short grid can be distributed across the workers.

## KLD jobs

Set the molecular quadrature under `grid` in the job YAML. For example:

```yaml
grid:
  radial: {scheme: becke, points: 35, scale: 1.5, rmin: 0, quadrature: gauss-legendre}
  angular: {scheme: pruned, preset: coarse}
  rotate: 37
```

Omitting `grid` uses the density quadrature for wavefunction jobs and the stored
quadrature for checkpoint replay.

This command writes the wave function, stockholder solution, and grid settings to `KLD.yaml`.

```bash
qcp_dens_exe.py KLD --wfn water.fchk --part solution.json
```

Running `qcp_dens_exe.py kld` on its own writes the controller defaults to
`KLD.yaml`. You can inspect them with `KLD_controller.default_kwargs()`.
The `wave_function` placeholder is `<fchk_file>` for a Gaussian formatted checkpoint.
The `stockholder_weights` placeholder is `<stockholder_weight_file>` for the
stockholder solution JSON. Quote placeholders passed on the command line, as in
`--wfn '<fchk_file>'`. Supply the stockholder solution and either the FCHK or a density checkpoint before executing.
Job keywords and command-line options accept either case.

Use `-c` or `--config` to load the saved job directly. Add `--exc` to run it.

```bash
qcp_dens_exe.py -c KLD.yaml --exc
```

`--exc` runs the job once. Set `execute: true` in the YAML to run it whenever the
configuration is loaded. You can also add `--exc` to the first command to create
and run the job together. Relative paths in the YAML resolve from its directory,
including the default result file `RESULTS_KLD.yaml`.


For HORTON checkpoint replay, use `--density-file samples.npz --part solution.json`.
The FCHK is optional for replay. KLD accepts hardware and kernel settings in the job YAML.

```yaml
hardware_setup:
  num_threads: 4
  memory_limit: 8G
kernel_settings:
  workers: 2
  tile_size: 8192
  density_block_size: null
```

The example runs two concurrent tile workers with up to two OpenMP threads per
worker. With workers omitted, KLD assigns one worker per available thread and
tile. Set workers to one to give OpenMP the entire budget. The default thread
budget comes from `OMP_NUM_THREADS`, falling back to one. The optional memory
limit applies to the calculation and its workers through the qcp_global_utils
systemd user scope. Omit it to run uncapped. CLI overrides include `--threads`,
`--workers`, `--tile-size`, `--density-block-size` and `--memory-limit`.

# Installations

```bash
conda env create -f install/qcp_dens_env.yml
conda activate qcp_dens
```

Run the create command from the repository root. The recipe installs this checkout
and fetches the pinned QCP dependencies using GitHub SSH access. The build uses
`gfortran` to compile the ESP library.

Refresh the dependency pins from the active environment and review the change with

```bash
qcp_dens_exe.py EXPORT_ENVO --in-place -f install/qcp_dens_env.yml
git diff -- install/qcp_dens_env.yml
```

Run the copy export from `install/` to keep the generated recipe alongside the
source recipe, where its relative checkout path resolves correctly.

```bash
(cd install && qcp_dens_exe.py EXPORT_ENVO -f qcp_dens_env.yml)
```

The Fortran build currently targets Linux. To compile the library manually, run
```bash
cd lib/
bash compile.sh
```
This generates an dynamic library (file with '.so' extension).

# Tests
Run
```bash
    pytest
```

There will be a warning from the `qc-grid` package in `atomgrid` about negative weights, but this has not caused a
problem yet. As I remember this occurs for large angular grids.


# TODO
- [x] Compile and install the fortran library independently. (Just ask AI how to do that)
- [ ] Make this run on Windows, MacOS!

[^1]: Tehrani, A.; Yang, X. D.; Martínez-González, M.; Pujal, L.; Hernández-Esparza, R.; Chan, M.; Vöhringer-Martinez, E.; Verstraelen, T.; Ayers, P. W.; Heidar-Zadeh, F. Grid: A Python library for molecular integration, interpolation, differentiation, and more. *The Journal of Chemical Physics* **2024**, 160 (17). https://doi.org/10.1063/5.0202240.
See github project: https://github.com/theochem/grid/

[^2]: Kim, T. D.; Pujal, L.; Richer, M.; Van Zyl, M.; Martínez-González, M.; Tehrani, A.; Chuiko, V.; Sánchez-Díaz, G.; Sanchez, W.; Adams, W.; Huang, X.; Kelly, B. D.; Vöhringer-Martinez, E.; Verstraelen, T.; Heidar-Zadeh, F.; Ayers, P. W. GBasis: A Python library for evaluating functions, functionals, and integrals expressed with Gaussian basis functions. *The Journal of Chemical Physics* **2024**, 161 (4). https://doi.org/10.1063/5.0216776.
See github project: https://github.com/theochem/gbasis

