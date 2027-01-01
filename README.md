# density_operations

## Surface and potential output

Use the `output` section for `ISODENS_SURF`, `ESP` and `MUL_ESP`.
Choose JSON or YAML (plain, XZ or gzip) for portable files and NPZ for scratch.
The default format is `json.xz`. The two switches below apply to ESP jobs only.

```yaml
output:
  filename: potential    # Omit for automatic naming on multiple ESP surfaces.
  format: json.xz        # Use --output-format to override this per run.
  store_map: false       # Skip the values file when only statistics are needed.
  store_statistics: true # Write the statistical indicators in results_supp.
```

Use `--[no-]store-map` and `--[no-]store-statistics` to override the switches.
At least one product must be enabled. Existing `output_file` settings and
`-o` paths still select the format by suffix. Standalone explicit outputs
remain on disk. A calling workflow owns any temporary files it requests.

Choose `-o mesh.npz` for `ISODENS_SURF` or `-o potential.npz` for `ESP` and
`MUL_ESP` to write uncompressed arrays directly. The mesh contains ordered
vertices, triangular faces, normalized vertex weights and metadata. This mode
skips the final per-vertex density samples. Choose JSON/XZ if you need those
samples. A potential contains its values and the metadata needed to match it to
one mesh. A mesh can be reused across multiple potentials.

Convert existing files without changing or overwriting them. Conversion keeps
any density samples already present in an existing contour.

```bash
qcp_dens fast_access_file mesh.json.xz
qcp_dens fast_access_file potential.json.xz
qcp_dens fast_access_file potential.npz -o copy.json.xz
```

## Operations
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

Use `qcp_dens` after installation or `python -m qcp_density_operations` with the
package on your Python path. Run a job keyword by itself to write its YAML
template, or use `JOB --help` to see its argparse options. `--execute` runs the
job once. You can also set `execute: true` in the YAML. Paths in a saved job
resolve from the directory containing the YAML file.

```bash
qcp_dens ISODENS_SURF
qcp_dens -c ISODENS_SURF.yml --wfn water.fchk -o surface.json --execute
qcp_dens ESP --wfn water.fchk --surf surface.json -o esp.json --execute
qcp_dens MUL_ESP --mom water.mom --grid surface.json -o multipole-map.json --execute
qcp_dens ESP_DIFF --grid surface.json --ref esp.json --trial multipole-map.json --execute
qcp_dens KLD --wfn water.fchk --part solution.json --execute
qcp_dens DMP --wfn water.fchk --part solution.json --max-rank 5 --execute
qcp_dens EXPORT --in-place -f install/qcp_dens_env.yml
```

`MUL_ESP` defaults to the tiled Fortran evaluator for multipole ranks 0–5.
Existing commands and YAML inputs use it automatically after rebuilding the
package. Set `job_execution.engine: qcp_objects` or pass `--engine qcp_objects`
to use the original evaluator. Fortran tiles contain up to 8,192 vertices by
default. Use `--tile-size` to set the number of vertices, `--threads` to set
the OpenMP thread budget, and `--memory-limit` to cap the job's process tree.
The YAML equivalents are `job_execution.tile_size`, `hardware.threads`, and
`hardware.memory_limit`.

To share the mesh and evaluate cumulative cutoffs together, run
`qcp_dens -c series.yml --execute` with the following settings. Each item
includes ranks zero through `max_rank`. The Fortran worker evaluates all selected
ranks in one traversal per source and expansion center. It shares distances
and Cartesian powers and allocates one vector per requested cutoff. It numbers the outputs in input
order, starting at zero. Use `--no-store-map` for statistics alone.

```yaml
job: MUL_ESP
job_targets:
  grid: mesh.npz
  batch:
    - {multipoles: water.mom, max_rank: 0}
    - {multipoles: water.mom, max_rank: 2}
    - {multipoles: water.mom, max_rank: 5}
output: {filename: trial, format: npz}
```

`ESP_DIFF` reads one mesh and reference per call. It verifies the ordered
vertices, faces, weights and energy units before subtracting the reference
from each trial. The default `results.yml` contains per-trial statistics,
timings and any individual errors in input order. Use `--store-map` for
standalone difference files.

```bash
qcp_dens ESP_DIFF --grid mesh.npz --ref density.npz --trial trial-0.npz trial-1.npz trial-2.npz --execute
```

For a single-centre molecular ESP, pass `--expansion-center X Y Z` to `MUL_ESP`
with coordinates in bohr. For example, `--expansion-center 0 0 0 --ranks max2`
evaluates the molecular expansion about the origin through quadrupole order.

KLD, DMP, ESP and MUL_ESP all accept `--engine fortran` (default) and `--engine python`,
or the same values under `job_execution.engine` in YAML. Python KLD uses NumPy
for the pointwise terms and the global, atomic and radial integrals. Its tiles
and worker count follow the same settings as Fortran KLD. For a wavefunction
job, `density_evaluation.engine` independently selects how density is sampled.
For example, `qcp_dens -c KLD.yml --engine python --execute` selects Python KLD.

Generated job configurations and reports use `.yml`. Explicit `.yaml` paths are also supported.
Job YAML files share `hardware`, with optional `threads` and `memory_limit`.
KLD, DMP and ESP can read previously evaluated molecular-grid densities with
`density_evaluation.density_file` or retain a newly computed density with
`density_evaluation.save_density`. Both take a file path and default to null.
The corresponding CLI options are `--density-file` and `--save-density`.
KLD and DMP use the HORTON density checkpoint format, and ESP uses its own grid archive.
The memory cap uses a systemd user scope when set. Jobs that evaluate electron
density share `density_evaluation`, with `wave_function`, `engine`, and
`tile_size`. Use `--density-engine` and `--density-tile-size` to override them.
Older YAML files may still use `backend: native` for Fortran and `batch_size` for the point count.
Each job specifies the desired result and how to compute it under
its own `job_targets` and, where applicable, `job_execution`. Job runs write a YAML result report
and any mesh or map files. During execution, the same process-tree monitor used
by qcp_run_horton samples the job and its children. After success or a calculation
error it writes elapsed time, CPU load and sampled resident memory to
`results_supp/<config-stem>_resources.yml` beside the job configuration.

The CLI records `import_timings` in seconds for each job. `job_imports` measures
loading the selected controller and its dependencies. `worker_imports` measures
loading that controller again in a separate interpreter when hardware limits
require one. KLD, DMP and surface stage timings also include these fields.
The numerical tracker's `total` excludes both phases. The process monitor
starts after controller loading and includes the child interpreter's startup.
Imports deferred to individual calculation steps count toward those steps.

### Isodensity surfaces

```yaml
job: ISODENS_SURF
job_targets:
  expected_bodies: 1  # Expect one connected surface.
  expected_genus: null  # Accept any total genus.
  iso_density: 0.001
  grid_spacing: 0.2
  refinement_tol_perc: 0.01
job_execution:
  cube_subdivision_levels: 2
  max_coarse_spacing: 0.8
  max_box_expansions: 16
density_evaluation:
  wave_function: water.fchk
  engine: auto
  tile_size: null
output:
  filename: surface
  format: json.xz
execute: false
hardware:
  threads: 4
```

The job writes XZ-compressed JSON by default. An explicit `.json` output selects plain JSON.
Both formats store measured vertex densities in `values` with `density_units: e/bohr^3`, normalized
vertex weights in `_weights`, and SHA-256 hashes of the vertices, triangle indices and weights.
The `ESP` and `MUL_ESP` jobs write values-only maps in JSON or XZ-compressed JSON, with
`energy_units: kJ/mol` and all three hashes. Read the map with `interaction_map.from_values_file(map_path, surface_path)`.

A positive `refinement_tol_perc` bounds the absolute density error at each vertex to
`iso_density * refinement_tol_perc / 100`. The default is 0.01%. Use `null` or the CLI flag `--no-refinement` to skip edge refinement.
The starting spacing doubles the final spacing as many times as fit under
`max_coarse_spacing` and strictly below the shortest padded box dimension.
Set `cube_subdivision_levels: 0` for a uniform grid.
The job keeps starting lattice densities and refinement samples in memory.
When the surface crosses a face at the edge of the refined region, the worker
samples the adjacent block at the same spacing. This follows narrow features
that pass between the coarse sample points without changing the target density.
Before writing a mesh, the job verifies edge closure, triangle orientation and
the number of connected surfaces. By default the worker expects one surface.
A torus counts as one closed surface of genus 1. The worker checks the number
of surfaces and their total genus independently. Each target accepts a single
integer, a list of allowed values, or `null` to skip that restriction.

```yaml
job_targets:
  expected_bodies: [1, 2]  # Allow one or two closed surfaces.
  expected_genus: [0, 3]  # Allow total genus zero or three.
```

The same options work in Python with lists, tuples or `None`. On the CLI use
`--expected-bodies 1,2 --expected-genus 0,3` or `any` for an unrestricted target.
Older templates with `bodies` and the CLI option `--bodies` still work.
A mismatch emits a warning and the worker saves the measured topology.
A nonzero genus by itself is quiet. Open or inconsistently oriented meshes
still fail validation.
 Each entry in `results.yml` under
`surfaces` and each mesh's JSON `meta` contains `num_vertices`, `num_faces`,
`num_bodies` and `genus`. The genus is the sum over all surfaces, including zero
for a collection of spheres. Tracker timings are in `wall_seconds`.

Python calls to `IsoDensSurf` return a `SurfaceResult` named tuple for the last mesh.

```python
vertices, faces, num_bodies, genus = IsoDensSurf("water.fchk")
```

The lower-level `iso_core` returns the mesh with `meta.num_bodies` and `meta.genus`.
For multiple levels, read the individual entries in the report (`results.json`
by default in Python).

Fortran ESP processes 32 surface vertices per tile by default. Generated ESP
configs use `job_execution.tile_size: auto` to select this default for Fortran.
NumPy has no tile size. Set an integer in the YAML or pass `--tile-size N` to
choose a different Fortran tile size. Use `hardware.threads` or `--threads` to
control parallel tiles.

For an untiled baseline, set `job_execution.tile_size: null` with range separation
disabled, or pass `ESPKernelSettings(tile_size=None, range_separation=None)` in Python. Existing YAML
files with an explicit null retain that behavior. Range separation always uses
the tiled Fortran kernel when running with Fortran.

### ESP settings

`ESPKernelSettings` holds the engine, tile size and an optional
`RangeSeparationSettings` model. Both are available from
`qcp_density_operations.calc_esp`. The example below shows all of the Becke switch parameters.

```yaml
job: ESP
job_targets:
  surfaces: [surface.json]
  range_separation:
    switch: becke
    onset_bohr: 0.0
    radius_bohr: 0.2
    iterations: 3
    density_order: 0
job_execution:
  engine: fortran
  tile_size: 128
density_evaluation:
  wave_function: water.fchk
```

Save the YAML as `ESP.yml`, supply the input paths, and run
`qcp_dens -c ESP.yml --execute`. Explicit CLI options override individual YAML fields. In Python, pass
the model as `settings=` to `calc_esp` or `esp_rho_calc`.
The ESP report records the effective options
under `kernel_settings`.

### Save a density grid and reuse it

```sh
qcp_dens ESP -c initial.yml --wfn water.fchk --surf surface.json --write-grid water-grid.npz -o initial.json --execute
qcp_dens ESP -c switched.yml --wfn water.fchk --surf surface.json --read-grid water-grid.npz --switch-radius 0.2 -o switched.json --execute
```

The archive holds integration coordinates in bohr, quadrature weights in bohr³,
density in electrons/bohr³, a format version and the SHA-256 digest of the input
wavefunction file. Reopening it checks the file identity, array shapes, finite
values and integrated electron count. Switched evaluations still sample the FCHK
density at the requested targets. To reuse the same prepared grid in memory:

```python
from qcp_density_operations.calc_esp import ESP_driver, ESPKernelSettings, RangeSeparationSettings

driver = ESP_driver("water.fchk", read_grid="water-grid.npz",
                    eval_kernel=ESPKernelSettings(
                        tile_size=128, range_separation=RangeSeparationSettings(radius_bohr=0.2, iterations=1)))
potential_au = driver.evaluate(points_bohr)
```

### Automatic density evaluation settings

KLD and ESP jobs default to the native Fortran density backend with 8,192 points
per batch. Each batch is processed in tiles of up to 256 points. Set
`density_evaluation.engine` and `density_evaluation.tile_size` in the job YAML
to select the evaluator and the number of points per batch.

`DensityEvaluator(molecule).evaluate(points)` uses the native Fortran kernel
when available. It contracts the supplied AO density matrix on 256-point tiles,
using up to four OpenMP workers and 8,192 points per batch by default. Set
`max_threads` and `batch_size` to override these defaults. The native build
requires gfortran with OpenMP and an LP64 BLAS library linkable with `-lblas`.

Select `backend="gbasis"` for reference calculations or `backend="native"` to
require the compiled kernel. The default `"auto"` falls back to GBasis when
the library cannot be loaded. The native kernel evaluates every shell on each tile.
GBasis uses its standard basis-screening tolerance. Density Laplacians use GBasis. Pass
`use_occupied_orbitals=True` to reconstruct a restricted orbital density
explicitly. The checkpoint CLI accepts `--backend` and
`--use-occupied-orbitals`; its default density source is the stored post-SCF
matrix when available, followed by the stored SCF matrix.

The GBasis backend selects a batch size and BLAS thread count from the
number of points, AO basis size, and available threads. The ESP driver reuses a prepared
evaluator across density calls. The calibration data, timing matrix, and
reproduction commands are on the local `benchmarks` branch in `investigations/density_evaluation/README.md`.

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
point. The GBasis backend uses this steady-state rule when the grid contains at
least 20 of the largest candidate batches. The timing profile can be rebuilt
from new benchmark data without changing the selection rule.

For a process pool with one BLAS thread per worker, use
`choose_worker_batch_size(n_basis, workers, n_points=...)` from the same
module. It scales the measured 1,380-AO reference batch by `1380 / n_basis`
and rounds down to whole points. This keeps the number of AO values per
worker batch approximately constant. Passing the grid size also limits the
batch so that a short grid can be distributed across the workers.

### Compare densities against a Psi4 fixture

```sh
python tests/density_grid/compare_fixture.py tests/density_grid/fixtures/water.fchk tests/density_grid/fixtures/water-density.json
```

The fixture stores total electron density at 132 Cartesian points, reference
wall times, Psi4 version, thread count and FCHK digest. The comparison reports
RMS and maximum absolute errors in electrons/bohr³ and median evaluator times.
Timings cover density evaluation on prescribed points with the wavefunction
already loaded. They depend on the machine and have no pass/fail cutoff.
To regenerate the pair, run `tests/density_grid/generate_psi4_fixture.py` in
a Psi4 environment with writable scratch and one BLAS thread.

## Distributed multipoles

`qcp_dens DMP` writes a `DMP.yml` template. Supply the FCHK with `--wfn` and
the stockholder solution with `--part`. Set `job_targets.grid` to a molecular
grid recipe or leave it null for the KLD density defaults. Use `--max-rank`
to select ranks from zero through the requested maximum (default 4, limit 5).
Run a prepared file with `qcp_dens DMP -c DMP.yml --execute`.

New DMP jobs default to `job_execution.engine: fortran`. Rebuild the worker
to use the shared KLD and DMP Gaussian evaluator. It supports signed BS-ISA
coefficients as long as each site's resulting shape is nonnegative. It
accumulates all requested Cartesian moments in one pass over each tile.
For tabulated ISA fits, the worker constructs each cubic spline once on its
original radial grid and evaluates it in the threaded moment integration.
Choose the thread count with `--threads` or `hardware.threads`. Other fits
outside the native kernels use Python.
To select the reference implementation explicitly, set
`job_execution.engine: python` or pass `--engine python`.

The worker integrates the partitioned electron density and adds each nuclear
charge to its site's monopole. `RESULTS_DMP.json` reports the sum as `charge`
and its signed difference from the FCHK molecular charge as `charge_error`,
both in elementary charge units. It also contains stage timings in
seconds and a `distribution` with full symmetric Cartesian Stone moments in
atomic units, including traces. `--tile-size` bounds the number of grid points
assigned to all sites at once. The density evaluator has its own
`--density-engine` and `--density-tile-size` options.

Use `--save-density density.npz` to share samples with KLD. To reuse a
checkpoint, supply `--density-file density.npz` and the original FCHK for
verification and nuclear charges. An explicit grid must match the checkpoint.

## KLD jobs

The default Fortran kernel evaluates signed BS-ISA Gaussian expansions directly.
It accumulates the promolecular density, stockholder fractions and local KLDs
in the same pass. Negative coefficients are kept. Each summed atomic shape must
be nonnegative, and the total must be positive wherever the reference is positive.

Equal exponents on the same site are combined first. When a sum nearly cancels,
the kernel rechecks it in extended precision. In the far tail a common scale
keeps the signed terms representable and cancels in the stockholder fractions.
The radial calculation uses the same signed expansion. Signed fits with
nonquadratic exponents keep the general evaluator. No job input changes are needed.

Set the molecular quadrature under `job_targets.grid` in the job YAML. For example:

```yaml
job_targets:
  grid:
    radial: {scheme: becke, points: 35, scale: 1.5, rmin: 0, quadrature: gauss-legendre}
    angular: {scheme: pruned, preset: coarse}
    rotate: 37
```

Omitting `job_targets.grid` uses the density quadrature for wavefunction jobs and the stored
quadrature for checkpoint replay.

This command writes the wave function, stockholder solution, and grid settings to `KLD.yml`.

```bash
qcp_dens KLD --wfn water.fchk --part solution.json
```

Running `qcp_dens kld` on its own writes the controller defaults to
`KLD.yml`. You can inspect them with `KLD_controller.default_kwargs()`.
The `wave_function` placeholder is `<fchk_file>` for a Gaussian formatted checkpoint.
The `stockholder_weights` placeholder is `<stockholder_weight_file>` for the
stockholder solution JSON. Quote placeholders passed on the command line, as in
`--wfn '<fchk_file>'`. Supply the stockholder solution and either the FCHK or a density checkpoint before executing.
Job keywords and command-line options accept either case.

Use `-c` or `--config` to load the saved job directly. Add `--execute` to run it.

```bash
qcp_dens -c KLD.yml --execute
```

`--execute` runs the job once. Set `execute: true` in the YAML to run it whenever the
configuration is loaded. You can also add `--execute` to the first command to create
and run the job together. Relative paths in the YAML resolve from its directory,
including the default result file `RESULTS_KLD.yml`.


For HORTON checkpoint replay, use `--density-file samples.npz --part solution.json`.
The FCHK is optional for replay. KLD accepts hardware and kernel settings in the job YAML.

KLD and DMP reuse the Becke fractions from the density checkpoint. Replay
checks the grid and configuration digests, regenerates the atomic quadratures
and compares point ordering, shell boundaries and final weights. It checks the
Becke rule at one point per atom near its partition boundary instead of
recomputing every fraction. Supply the original FCHK to verify its digest too.

Different NumPy versions can round rotated grid points slightly differently.
Replay compares regenerated floating-point arrays with `rtol=1e-13` and
`atol=1e-14`. Array shapes, integer indices, and the digests of the stored
arrays and grid configuration must match exactly.

```yaml
job_execution:
  workers: 2
  tile_size: 8192
density_evaluation:
  engine: fortran
  tile_size: 8192
hardware:
  threads: 4
  memory_limit: 8G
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
and fetches the pinned QCP dependencies using GitHub SSH access. The recipe
installs OpenBLAS before pip builds the native libraries. The build requires
`gfortran` with OpenMP on `PATH` and uses BLAS from the active Conda environment
when available.

Refresh the dependency pins from the active environment and review the change with

```bash
qcp_dens EXPORT --in-place -f install/qcp_dens_env.yml
git diff -- install/qcp_dens_env.yml
```

Run the copy export from `install/` to keep the generated recipe alongside the
source recipe, where its relative checkout path resolves correctly.

```bash
(cd install && qcp_dens EXPORT -f qcp_dens_env.yml)
```

The Fortran build currently targets Linux. To compile the library manually, run
```bash
cd lib/
bash compile.sh
```
This generates an dynamic library (file with '.so' extension).

## Local Git hooks

Enable the repository's hooks for this checkout after installing the Conda
recipe.

```bash
git config --local core.hooksPath .githooks
```

Pre-commit checks staged whitespace and imports the checkout's Python modules
in the `qcp_dens` Conda environment. It stages refreshed recipe pins in the
current commit or amend. If an installed QCP dependency is dirty or lacks a
recorded Git revision, the hook blocks the commit until you reinstall a clean Git
build. Stage any changes to the recipe before committing.

Pre-push removes any existing `test_qcp_dens` environment and recreates it from
the committed Conda recipe for each distinct commit being pushed. It installs
the project from that commit and runs `python -m pytest tests`. A failed
installation or test blocks the push. Conda leaves the last test environment
available for inspection. Run `.githooks/pre-push` without arguments to test
the current commit.

# Tests
Run
```bash
    pytest
```

There will be a warning from the `qc-grid` package in `atomgrid` about negative weights, but this has not caused a
problem yet. As I remember this occurs for large angular grids.

## Range-separated ESP integral

Density ESP uses the Becke switch by default with **0.20 bohr and three iterations**.
Set `job_targets.range_separation: null` in YAML or pass `ESPKernelSettings(range_separation=None)`
in Python for the unswitched integral. Earlier benchmarks compared radii and iteration counts across target surfaces. The local `benchmarks` branch contains the results in
`investigations/grid_acc_and_perform/surface_accuracy.md`.

Override the outer radius with `--switch-radius 0.05`. In Python, pass
`settings=ESPKernelSettings(range_separation=RangeSeparationSettings(radius_bohr=0.2))` to `calc_esp`. The low-level `esp_rho_calc` also takes
`target_density`, the electron density at each target in electrons/bohr³.

For a target $r_0$, let $d_j=|r_j-r_0|$ and $R$ be the switch radius.
The positive electronic Coulomb integral is approximated by

$$
4\pi\rho(r_0)\int_0^R B(r)\,r\,dr
+ \sum_j [1-B(d_j)]\,\frac{\rho(r_j)w_j}{d_j}.
$$

The long-range fraction $1-B(r)$ is obtained by applying $s(u)=u^2(3-2u)$
a configurable number of times. With an inner onset $a$ and outer radius $R$,
$u=\mathrm{clip}((r-a)/(R-a),0,1)$. The default onset is zero.
For a transition from 0.05 to 0.15 bohr, use
`--switch-onset 0.05 --switch-radius 0.15 --switch-iterations 1`
or `RangeSeparationSettings(onset_bohr=0.05, radius_bohr=0.15, iterations=1)`.
The analytic short-range correction includes the entire interval below the onset. Use
`--switch-iterations N` or `RangeSeparationSettings(iterations=N)` (1–5, default 1). Fewer
iterations give a gentler transition. All profiles cross 50% at $(a+R)/2$
and reach 100% at $R$. The analytic short-range moment follows the profile.
The switched grid kernel has limiting value
zero at coincidence and equals $1/r$ for $r\ge R$. The short-range term uses
the FCHK density at the target and the exact radial moment of the switch.
The total ESP is the nuclear potential minus this electronic integral.

With range separation enabled, the default `density_order: 0` uses the
constant-density approximation. Set `density_order: 2` to include curvature.
The wavefunction-backed driver then computes the analytic GBasis density
Laplacian at each target. When calling `esp_rho_calc` with precomputed arrays,
pass `target_laplacian` in electrons/bohr⁵. Spherical integration cancels the
linear gradient term and averages the quadratic Taylor term to
$r^2 \nabla^2\rho(r_0)/6$. The additional term in the positive electronic integral is

$$
\frac{2\pi}{3}\nabla^2\rho(r_0)\int_0^R r^3 B(r)\,dr.
$$

We validated the expansion at the largest-error DF-HF/aug-cc-pVTZ helium target
on the 10⁻² surface using the 300-shell Treutler–Ahlrichs grid with uncapped
`insane` pruning. The test evaluates the actual density on the sphere at half
the cutoff (0.10 bohr) and directly integrates it throughout the 0.20-bohr
short-range sphere. For the one-iteration switch, the absolute short-range
error fell from 0.01844 to 0.0000649 kJ/mol with the Laplacian. The total ESP
error fell from 1.321 to 1.303 kJ/mol at this target. The same test checks the
fourth-order coefficient against an anisotropic quartic polynomial.
The local `benchmarks` branch contains the validation script at
`investigations/check_grids/validate_short_range_expansion.py` and the timing
comparison in `DEV_NOTES.md`.

# TODO
- [x] Compile and install the fortran library independently. (Just ask AI how to do that)
- [ ] Make this run on Windows, MacOS!

[^1]: Tehrani, A.; Yang, X. D.; Martínez-González, M.; Pujal, L.; Hernández-Esparza, R.; Chan, M.; Vöhringer-Martinez, E.; Verstraelen, T.; Ayers, P. W.; Heidar-Zadeh, F. Grid: A Python library for molecular integration, interpolation, differentiation, and more. *The Journal of Chemical Physics* **2024**, 160 (17). https://doi.org/10.1063/5.0202240.
See github project: https://github.com/theochem/grid/

[^2]: Kim, T. D.; Pujal, L.; Richer, M.; Van Zyl, M.; Martínez-González, M.; Tehrani, A.; Chuiko, V.; Sánchez-Díaz, G.; Sanchez, W.; Adams, W.; Huang, X.; Kelly, B. D.; Vöhringer-Martinez, E.; Verstraelen, T.; Heidar-Zadeh, F.; Ayers, P. W. GBasis: A Python library for evaluating functions, functionals, and integrals expressed with Gaussian basis functions. *The Journal of Chemical Physics* **2024**, 161 (4). https://doi.org/10.1063/5.0216776.
See github project: https://github.com/theochem/gbasis
