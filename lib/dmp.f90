! Contract a single Stone multipole rank over its contributing sites.
subroutine dmp_rank(n, points, nsites, centers, rank, nterms, powers, coeffs, tile_size, values) bind(C)
    use iso_c_binding
    implicit none
    integer(c_int64_t), value :: n
    integer(c_int), value :: nsites, rank, nterms, tile_size
    real(c_double), intent(in) :: points(3,n), centers(3,nsites), coeffs(nterms,nsites)
    integer(c_int), intent(in) :: powers(3,nterms)
    real(c_double), intent(inout) :: values(n)
    integer(c_int64_t) :: first, i
    integer :: site, degree, term
    real(c_double) :: delta(3), axis_power(3,0:5), radius, angular

    !$omp parallel do schedule(static) if(n > tile_size) private(i,site,degree,term,delta,axis_power,radius,angular)
    do first = 1, n, int(tile_size,c_int64_t)
        do site = 1, nsites
            do i = first, min(first + tile_size - 1, n)
                delta = points(:,i) - centers(:,site)
                radius = norm2(delta)
                axis_power(:,0) = 1
                if (rank > 0) axis_power(:,1) = delta / radius
                do degree = 2, rank
                    axis_power(:,degree) = axis_power(:,degree-1) * axis_power(:,1)
                end do
                angular = 0
                do term = 1, nterms
                    angular = angular + coeffs(term,site) * axis_power(1,powers(1,term)) &
                        * axis_power(2,powers(2,term)) * axis_power(3,powers(3,term))
                end do
                values(i) = values(i) + angular / radius**(rank+1)
            end do
        end do
    end do
    !$omp end parallel do
end subroutine dmp_rank

! Accumulate electronic moments directly, without allocating a point-by-site matrix.
function dmp_gaussian_tile(n, ns, nt, threads, points, centers, offsets, scales, amplitudes, &
                          log_amplitudes, rho, weights, rank, nc, powers, moments) result(status) bind(C)
    use iso_c_binding, only: c_int, c_double
    use stockholder, only: gaussian_fractions
    implicit none
    integer(c_int), value :: n, ns, nt, threads, rank, nc
    integer(c_int), intent(in) :: offsets(ns+1), powers(3,nc)
    real(c_double), intent(in) :: points(3,n), centers(3,ns), scales(nt), amplitudes(nt), log_amplitudes(nt)
    real(c_double), intent(in) :: rho(n), weights(n)
    real(c_double), intent(out) :: moments(nc,ns)
    integer(c_int) :: status, point_status
    integer :: i, site, degree, term
    logical :: signed_fit
    real(c_double) :: fractions(ns), total, charge, delta(3), axis_power(3,0:rank)

    ! Each thread owns its moments until the tile reduction.
    status = 0
    moments = 0
    signed_fit = any(amplitudes < 0)
    !$omp parallel do schedule(static) num_threads(threads) if(threads > 1) &
    !$omp private(site,degree,term,fractions,total,point_status,charge,delta,axis_power) &
    !$omp reduction(+:moments) reduction(max:status)
    do i = 1, n
        if (rho(i) == 0) cycle
        call gaussian_fractions(ns, nt, points(:,i), centers, offsets, scales, amplitudes, log_amplitudes, &
                                signed_fit, .true., fractions, total, point_status)
        if (point_status /= 0) then
            status = max(status, point_status)
            cycle
        end if

        ! The caller supplies component order and adds nuclear charges and Stone factors.
        do site = 1, ns
            if (fractions(site) == 0) cycle
            charge = weights(i) * (rho(i) * fractions(site))
            delta = points(:,i) - centers(:,site)
            axis_power(:,0) = 1
            do degree = 1, rank
                axis_power(:,degree) = axis_power(:,degree-1) * delta
            end do
            do term = 1, nc
                moments(term,site) = moments(term,site) + charge * axis_power(1,powers(1,term)) &
                    * axis_power(2,powers(2,term)) * axis_power(3,powers(3,term))
            end do
        end do
    end do
    !$omp end parallel do
end function
