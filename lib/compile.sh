set -eu
gfortran -o libcalcesp.so -shared -fPIC -O3 -ffp-contract=off -fopenmp support_calc_esp.f90 kld.f90
gfortran -o libdensity.so -shared -fPIC -O3 -ffp-contract=off -fopenmp fused_density.f90 -lblas
