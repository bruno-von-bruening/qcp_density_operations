module tiled_density
    use omp_lib, only: omp_get_max_threads
    use iso_c_binding
    implicit none

    type, bind(C) :: gaussian_shell
        integer(c_int) :: nprim, ncart, nout, degree, first
        real(c_double) :: center(3)
        type(c_ptr) :: exponents, radial_weights, angular_weights, powers
    end type

contains
    subroutine evaluate_shell(sh, xyz, n, ao)
        type(gaussian_shell), intent(in) :: sh
        integer, intent(in) :: n
        real(c_double), intent(in) :: xyz(3,n)
        real(c_double), intent(inout) :: ao(:,:)
        real(c_double), pointer, contiguous :: exps(:), weights(:), transform(:,:)
        integer(c_int), pointer, contiguous :: powers(:,:)
        real(c_double) :: coord(n,0:max(1,sh%degree),3), r2(n), radial(n), cart(n,sh%ncart)
        integer :: a, d, k, c, j

        ! Recover the same normalization and real spherical ordering as the FCHK basis.
        call c_f_pointer(sh%exponents, exps, [sh%nprim])
        call c_f_pointer(sh%radial_weights, weights, [sh%nprim])
        call c_f_pointer(sh%angular_weights, transform, [sh%ncart, sh%nout])
        call c_f_pointer(sh%powers, powers, [3, sh%ncart])

        ! Share radial exponentials and coordinate powers across all components of this shell.
        r2 = 0
        do a = 1,3
            coord(:,0,a) = 1
            coord(:,1,a) = xyz(a,:) - sh%center(a)
            r2 = r2 + coord(:,1,a)**2
            do d = 2,sh%degree
                coord(:,d,a) = coord(:,d-1,a)*coord(:,1,a)
            enddo
        enddo
        radial = 0
        do k = 1,sh%nprim
            radial = radial + weights(k)*exp(-exps(k)*r2)
        enddo

        ! Store only this tile's orbitals, with grid points contiguous for BLAS.
        do c = 1,sh%ncart
            cart(:,c) = coord(:,powers(1,c),1)*coord(:,powers(2,c),2)*coord(:,powers(3,c),3)
        enddo
        do j = 1,sh%nout
            a = sh%first + j
            ao(:n,a) = 0
            do c = 1,sh%ncart
                if (transform(c,j) /= 0) ao(:n,a) = ao(:n,a) + transform(c,j)*cart(:,c)
            enddo
            ao(:n,a) = ao(:n,a)*radial
        enddo
    end subroutine

    subroutine evaluate_density_tiles(ng,xyz,ns,shells,nao,coeff,nocc,tile,workers,rho) bind(C)
        integer(c_int), value :: ng, ns, nao, nocc, tile, workers
        type(gaussian_shell), intent(in) :: shells(ns)
        real(c_double), intent(in) :: xyz(3,ng), coeff(nao,*)
        real(c_double), intent(out) :: rho(ng)
        integer, parameter :: stripe=64
        real(c_double), allocatable :: ao(:,:), product(:,:)
        integer :: start, n, s, first, width, j

        ! One tile of orbitals and a narrow stripe of products per OpenMP worker.
        !$omp parallel num_threads(min(workers, omp_get_max_threads())) private(start,n,s,first,width,j,ao,product)
        allocate(ao(tile,nao), product(tile,max(nocc,min(stripe,nao))))
        !$omp do schedule(static)
        do start = 1,ng,tile
            n = min(tile,ng-start+1)
            do s = 1,ns
                call evaluate_shell(shells(s), xyz(:,start:start+n-1), n, ao)
            enddo

            ! The packed weights contain both off-diagonal contributions and each diagonal once.
            rho(start:start+n-1) = 0
            if (nocc > 0) then
                ! The occupied factors include sqrt(occupation); square each MO on this tile.
                call dgemm('N','N',n,nocc,nao,1d0,ao,tile,coeff,nao,0d0,product,tile)
                do j = 1,nocc
                    rho(start:start+n-1) = rho(start:start+n-1) + product(:n,j)**2
                enddo
                cycle
            endif
            do first = 1,nao,stripe
                width = min(stripe,nao-first+1)
                call dgemm('N','N',n,width,first+width-1,1d0,ao,tile,coeff(1,first),nao,0d0,product,tile)
                do j = 1,width
                    rho(start:start+n-1) = rho(start:start+n-1) + ao(:n,first+j-1)*product(:n,j)
                enddo
            enddo
        enddo
        !$omp end do
        deallocate(ao,product)
        !$omp end parallel
    end subroutine
end module
