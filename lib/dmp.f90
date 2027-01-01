! Evaluate selected ranks in one traversal of the vertex-site pairs.
subroutine dmp_ranks(n, points, ns, centers, highest, nt, offsets, powers, coeffs, active, &
                     tile_size, nout, cutoffs, values) bind(C)
    use iso_c_binding
    implicit none
    integer(c_int64_t), value :: n
    integer(c_int), value :: ns, highest, nt, tile_size, nout
    real(c_double), intent(in) :: points(3,n), centers(3,ns), coeffs(nt,ns)
    integer(c_int), intent(in) :: offsets(0:highest+1), powers(3,nt), active(0:highest,ns), cutoffs(nout)
    real(c_double), intent(out) :: values(n,nout)
    integer(c_int64_t) :: first, i
    integer :: site, rank, term, output
    real(c_double) :: delta(3), axis(3,0:5), radius, angular, sums(0:5)

    ! Each thread owns complete vertices. Reuse geometry and powers across ranks.
    !$omp parallel do schedule(static) if(n > tile_size) private(i,site,rank,term,output,delta,axis,radius,angular,sums)
    do first = 1, n, int(tile_size,c_int64_t)
        do i = first, min(first + tile_size - 1, n)
            sums = 0
            axis(:,0) = 1
            do site = 1, ns
                delta = points(:,i) - centers(:,site)
                radius = norm2(delta)
                if (highest > 0) axis(:,1) = delta / radius
                do rank = 2, highest
                    axis(:,rank) = axis(:,rank-1) * axis(:,1)
                end do

                ! Different atoms can supply different sets of ranks.
                do rank = 0, highest
                    if (active(rank,site) == 0) cycle
                    angular = 0
                    do term = offsets(rank)+1, offsets(rank+1)
                        angular = angular + coeffs(term,site) * axis(1,powers(1,term)) &
                            * axis(2,powers(2,term)) * axis(3,powers(3,term))
                    end do
                    sums(rank) = sums(rank) + angular / radius**(rank+1)
                end do
            end do

            ! Only materialize the cumulative maps requested by the caller.
            do rank = 1, highest
                sums(rank) = sums(rank) + sums(rank-1)
            end do
            do output = 1, nout
                values(i,output) = sums(cutoffs(output))
            end do
        end do
    end do
    !$omp end parallel do
end subroutine dmp_ranks

module dmp_moments
    use iso_c_binding, only: c_int, c_double
    implicit none
contains
    pure subroutine accumulate(ns, rank, nc, powers, point, centers, fractions, density, weight, moments)
        integer(c_int), intent(in) :: ns, rank, nc, powers(3,nc)
        real(c_double), intent(in) :: point(3), centers(3,ns), fractions(ns), density, weight
        real(c_double), intent(inout) :: moments(nc,ns)
        real(c_double) :: charge, delta(3), axis_power(3,0:5)
        integer :: site, degree, term

        ! The caller supplies component order and adds nuclear charges and Stone factors.
        do site = 1, ns
            if (fractions(site) == 0) cycle
            charge = weight * (density * fractions(site))
            delta = point - centers(:,site)
            axis_power(:,0) = 1
            do degree = 1, rank
                axis_power(:,degree) = axis_power(:,degree-1) * delta
            end do
            do term = 1, nc
                moments(term,site) = moments(term,site) + charge * axis_power(1,powers(1,term)) &
                    * axis_power(2,powers(2,term)) * axis_power(3,powers(3,term))
            end do
        end do
    end subroutine

    pure function radial_value(radius, knots, coeff) result(value)
        real(c_double), intent(in) :: radius, knots(:), coeff(:,:)
        real(c_double) :: value, dx, power
        integer :: lo, hi, mid, j

        ! Match RadialDensity.evaluate outside the fitted mesh.
        hi = size(knots)
        value = 1e-100_c_double
        if (radius > knots(hi)) return
        lo = 1
        do while (hi-lo > 1)
            mid = (hi+lo)/2
            if (radius < knots(mid)) then
                hi = mid
            else
                lo = mid
            end if
        end do

        ! SciPy stores the coefficients of each interval in descending order.
        dx = max(0.0_c_double, radius-knots(lo))
        value = coeff(4,lo)
        power = dx
        do j = 3, 1, -1
            value = value + coeff(j,lo) * power
            power = power * dx
        end do
        value = max(value, 0.0_c_double) + 1e-100_c_double
    end function
end module

! Normalize the fitted site values per point without materializing a grid-by-site matrix.
subroutine dmp_radial_tile(n, ns, nt, threads, points, centers, offsets, knots, coeff, rho, weights, &
                           rank, nc, powers, moments) bind(C)
    use dmp_moments
    implicit none
    integer(c_int), value :: n, ns, nt, threads, rank, nc
    integer(c_int), intent(in) :: offsets(ns+1), powers(3,nc)
    real(c_double), intent(in) :: points(3,n), centers(3,ns), knots(nt), coeff(4,nt-ns), rho(n), weights(n)
    real(c_double), intent(out) :: moments(nc,ns)
    real(c_double) :: fractions(ns), delta(3), radius
    integer :: i, site, first, last

    ! Each preceding site has one fewer cubic interval than knots.
    moments = 0
    !$omp parallel do schedule(static) num_threads(threads) if(threads > 1) &
    !$omp private(site,first,last,fractions,delta,radius) reduction(+:moments)
    do i = 1, n
        if (rho(i) == 0) cycle
        do site = 1, ns
            first = offsets(site) + 1
            last = offsets(site+1)
            delta = points(:,i) - centers(:,site)
            radius = sqrt(sum(delta*delta))
            fractions(site) = radial_value(radius, knots(first:last), coeff(:,first-site+1:last-site))
        end do
        fractions = fractions / sum(fractions)
        call accumulate(ns, rank, nc, powers, points(:,i), centers, fractions, rho(i), weights(i), moments)
    end do
    !$omp end parallel do
end subroutine

! Accumulate electronic moments directly, without allocating a point-by-site matrix.
function dmp_gaussian_tile(n, ns, nt, threads, points, centers, offsets, scales, amplitudes, &
                          log_amplitudes, rho, weights, rank, nc, powers, moments) result(status) bind(C)
    use iso_c_binding, only: c_int, c_double
    use stockholder, only: gaussian_fractions
    use dmp_moments, only: accumulate
    implicit none
    integer(c_int), value :: n, ns, nt, threads, rank, nc
    integer(c_int), intent(in) :: offsets(ns+1), powers(3,nc)
    real(c_double), intent(in) :: points(3,n), centers(3,ns), scales(nt), amplitudes(nt), log_amplitudes(nt)
    real(c_double), intent(in) :: rho(n), weights(n)
    real(c_double), intent(out) :: moments(nc,ns)
    integer(c_int) :: status, point_status
    integer :: i
    logical :: signed_fit
    real(c_double) :: fractions(ns), total

    ! Each thread owns its moments until the tile reduction.
    status = 0
    moments = 0
    signed_fit = any(amplitudes < 0)
    !$omp parallel do schedule(static) num_threads(threads) if(threads > 1) &
    !$omp private(fractions,total,point_status) &
    !$omp reduction(+:moments) reduction(max:status)
    do i = 1, n
        if (rho(i) == 0) cycle
        call gaussian_fractions(ns, nt, points(:,i), centers, offsets, scales, amplitudes, log_amplitudes, &
                                signed_fit, .true., fractions, total, point_status)
        if (point_status /= 0) then
            status = max(status, point_status)
            cycle
        end if

        call accumulate(ns, rank, nc, powers, points(:,i), centers, fractions, rho(i), weights(i), moments)
    end do
    !$omp end parallel do
end function
