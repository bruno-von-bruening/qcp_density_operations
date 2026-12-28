
# Closed isodensity surfaces at 1e-9

In the December 2026 benchmark, 9 of 347 surfaces at 1e-9 e/bohr³ failed
the old validation check. All nine wave functions passed at the seven higher
isovalues, including 1e-8. The failed surface IDs were 2144, 2152, 2170,
2205, 2262, 2311, 2317, 2332 and 2349. Both 2205 and 2311 are fluoromethane.
The original error combined several checks, so the cause is confirmed only
for the reproduction of 2205.

## Fluoromethane (CH₃F), surface 2205

We regenerated the PBE0-GRAC/aug-cc-pVTZ checkpoint from the stored geometry.
The energy agreed within 2 × 10⁻¹⁰ hartree. We used marching cubes with
0.1 bohr spacing and 0.01% relative density tolerance. The 1e-8 vertex
and triangle counts matched the database exactly.

| Density (e/bohr³) | Vertices | Triangles | Connected components | Genus |
|---|---:|---:|---:|---:|
| 1e-8 | 179,250 | 358,496 | 1 | 0 |
| 1e-9 | 322,648 | 645,304 | 1 | 3 |

Both meshes are closed. Every edge occurs in exactly two triangles with
opposite orientations. The 1e-9 surface has three tunnels. Its Euler
characteristic is −4, so the old genus-zero test `F = 2V − 4` rejected it.
Keep edge, orientation and component checks when allowing higher genus.

Along three directions separated by 120° around the C–F axis, the density
falls below the threshold and rises above it again before decaying. On one
ray from the coordinate origin (polar angle 63°, azimuth 14.76°), the native
and GBasis evaluators both found crossings near 10.78, 11.46 and 13.94 bohr.
This confirms the lobes in the calculated density.

### Reproduce case 2205 without the database

The [reproduction scripts](visual_check/fluoromethane_2205/) contain the five
Cartesian coordinates in bohr. Keep their order, origin and orientation. The
original checkpoint was unavailable, so these steps reconstruct it. They need
no files from the benchmark or a previous run.

Use a Psi4 environment and a separate qcp_dens environment. The reference
run used Python 3.11.18 with Psi4 1.11, then Python 3.10.22 with NumPy 2.2.5,
SciPy 1.15.3, scikit-image 0.25.2, qc-iodata 1.0.1 and qc-gbasis 1.0.0.
Use the qcp_dens checkout containing the topology checks and the qcp_objects
revision pinned in `install/qcp_dens_env.yml`. The original qcp_dens 0.5.0 environment
still pins the old validator. The density evaluator needs its native kernel
for the comparison with GBasis.

From the qcp_dens repository root, run the following in Bash. Change the
environment names if needed. A fresh directory keeps Psi4 scratch data and
the large meshes out of the source tree. Run the Psi4 jobs sequentially.

```bash
example="$PWD/visual_check/fluoromethane_2205"
work=$(mktemp -d)
cd "$work"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PSI_SCRATCH="$PWD"
conda run -n run_psi4 python "$example/checkpoint.py"
conda run -n qcp_dens python "$example/surfaces.py"
conda run -n qcp_dens python "$example/profile_ray.py"
```

The checkpoint script uses density-fitted PBE0, a 75 × 302 Treutler–Lebedev
grid and 1e-6 energy and density convergence thresholds. It computes the
vertical ionization energy from an RKS singlet and a UKS doublet. Adding the
neutral HOMO energy gives a GRAC shift of about 0.11342581 hartree. The final
neutral energy was −139.650583715509 hartree (database −139.650583715319).
Small numerical differences may shift the last digits or the mesh counts.

The surface script starts at 0.8 bohr with three subdivisions and requests
one connected surface with `expected_genus=3` at 1e-9 and `expected_genus=0`
at 1e-8. The Python tolerance `1e-4` corresponds to CLI option
`--refinement-tol-perc 0.01`. Both calculations should meet the expected
counts without a topology warning and write a mesh
(`.json.xz`) and a report (`.yml`) per level. The script reopens each mesh,
checks closure and the component count, and compares the returned genus
with `surfaces[0].genus` in the report and the Euler characteristic. The
standalone mesh also stores `meta.genus` and `meta.num_bodies`. For one closed oriented
triangulated surface, `E = 3F/2`, `χ = V − F/2` and `g = 1 − χ/2`.

### Why the density crosses the level three times

The ray script samples 6–16 bohr in steps of 0.02 bohr. With aug-cc-pVTZ,
the native and GBasis evaluators bracketed the crossings in 10.78–10.80,
11.46–11.48 and 13.94–13.96 bohr. At 11.06 bohr the diffuse C p and H s
amplitudes have opposing signs and nearly cancel in the highest occupied
pair. Farther out they decay at different rates. Squaring the orbital
amplitudes keeps the density positive as it rises again.

| Radius (bohr) | Highest occupied pair (e/bohr³) | Total density (e/bohr³) |
|---:|---:|---:|
| 11.06 | 8.69e-12 | 5.63e-10 |
| 12.46 | 1.54e-9 | 1.86e-9 |

To check basis sensitivity, repeat the neutral and cation calculations for
each basis and recompute the shift. Continue in the same working directory.

```bash
conda run -n run_psi4 python "$example/checkpoint.py" --basis cc-pvtz
conda run -n run_psi4 python "$example/checkpoint.py" --basis d-aug-cc-pvtz
conda run -n qcp_dens python "$example/profile_ray.py" CH3F_*.fchk
```

On this ray cc-pVTZ crossed once at 10.66–10.68 bohr and d-aug-cc-pVTZ
crossed once at 12.08–12.10 bohr. The extra crossings are basis-sensitive.
A single ray cannot establish the genus with either alternative basis.
The physical significance of the tunnels remains uncertain.

### Inspect the surfaces in Mayavi

The optional conversion colours vertices by distance from carbon in bohr.
The cutaway deliberately removes triangles to expose a lobe. Use the full
meshes for closure tests. Substitute `CH3F_1e-8_radius.json` or
`CH3F_1e-9_cutaway.json` to compare the other views.

```bash
conda run -n qcp_dens python "$example/viewer_files.py"
conda run --no-capture-output -n alston_run_horton_mayavi qcp_MolView_exe.py \
    --geom CH3F_aug-cc-pvtz.fchk --map CH3F_1e-9_radius.json --config "$example/view.yaml"
```

# Install fortran lib
**Reason for fortran code:**
I have type-bound fortran code since its much faster (maybe 10 times) than python numpy for my integral evaluation (but
maybe I am also using numpy suboptimal).

**How it is installed:**
In setup.py I call a compile script in bash (this will be a problem in windows.)
This furthermore drops it automatically into the pip install location (for both editable and standard install)
It is then loaded in `src/qcp_density_operations/calc_esp/driver.py:get_fortran_lib()`
*Note: setup.py code is based on AI solution.*

**TODO: Possible Fallback**
Automatically fallback to numpy integration. Maybe could make a class with fort_lib_there bool property.

Previously I solved that with environment variable, but again that might be a problem in windows...

# KLD evalutiona
Takes a form of density (e.g. fchk file) and a partitioning.
Computes the total and local KLDs (according to stockholder partitioning).
THen we can either compute spherical or anisotropic component as:
KLD_local = KLD_radial + KLD_sph
The radial one should be faster to compute! (guess both equally numerically well behaved, but did not look into that more.)
