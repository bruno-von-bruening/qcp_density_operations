set -eu

blas_flags=()
if [[ -n ${CONDA_PREFIX:-} && -f "$CONDA_PREFIX/lib/libblas.so" ]]; then
    # From site-packages/qcp_density_operations, ../../.. is the environment's lib/.
    blas_flags+=("-L$CONDA_PREFIX/lib" '-Wl,-rpath,$ORIGIN/../../..')
fi

gfortran -o libcalcesp.so -shared -fPIC -O3 -ffp-contract=off -fopenmp support_calc_esp.f90 stockholder.f90 kld.f90 dmp.f90
gfortran -o libdensity.so -shared -fPIC -O3 -ffp-contract=off -fopenmp fused_density.f90 "${blas_flags[@]}" -lblas
