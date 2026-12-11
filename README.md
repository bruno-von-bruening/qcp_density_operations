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

## KLD jobs

This command writes the wave function, stockholder solution, and grid settings to `KLD.yaml`.

```bash
qcp_dens_exe.py KLD --wfn water.fchk --part solution.json
```

Running `qcp_dens_exe.py kld` on its own writes the controller defaults to
`KLD.yaml`. You can inspect them with `KLD_controller.default_kwargs()`.
The `wave_function` placeholder is `<fchk_file>` for a Gaussian formatted checkpoint.
The `stockholder_weights` placeholder is `<stockholder_weight_file>` for the
stockholder solution JSON. Quote placeholders passed on the command line, as in
`--wfn '<fchk_file>'`. Fill in both file paths before executing.
Job keywords and command-line options accept either case.

Use `-c` or `--config` to load the saved job directly. Add `--exc` to run it.

```bash
qcp_dens_exe.py -c KLD.yaml --exc
```

`--exc` runs the job once. Set `execute: true` in the YAML to run it whenever the
configuration is loaded. You can also add `--exc` to the first command to create
and run the job together. Relative paths in the YAML resolve from its directory,
including the default result file `RESULTS_KLD.yaml`.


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

