gfortran -o libcalcesp.so -shared -fPIC -O3 -ffp-contract=off -fopenmp support_calc_esp.f90 kld.f90
