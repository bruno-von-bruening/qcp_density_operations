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
