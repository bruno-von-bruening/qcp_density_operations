! Evaluate quadrature-weighted KLD terms and their integral for one point tile.
function kld_terms_omp(n, threads, reference, trial, weights, terms, integral) result(status) bind(C)
    use iso_c_binding, only: c_size_t, c_int, c_double
    implicit none
    integer(c_int), value :: threads
    integer(c_size_t), value :: n
    real(c_double), intent(in) :: reference(n), trial(n), weights(n)
    real(c_double), intent(out) :: terms(n), integral
    integer(c_int) :: status
    integer(c_size_t) :: i
    status = 0
    integral = 0
    !$omp parallel do schedule(static) num_threads(threads) if(threads > 1) reduction(+:integral) reduction(max:status)
    do i = 1, n
        if (reference(i) < 0 .or. trial(i) < 0) then
            status = max(status, 1_c_int)
            cycle
        end if
        terms(i) = 0
        if (reference(i) /= 0) then
            if (trial(i) == 0) then
                status = 2
                cycle
            end if
            terms(i) = weights(i) * (reference(i) * (log(reference(i)) - log(trial(i))))
        end if
        integral = integral + terms(i)
    end do
    !$omp end parallel do
end function

! The analytic fitted density may be smaller than the smallest positive double.
subroutine kld_log_terms_omp(n, threads, reference, log_trial, weights, terms, integral) bind(C)
    use iso_c_binding, only: c_size_t, c_int, c_double
    implicit none
    integer(c_int), value :: threads
    integer(c_size_t), value :: n
    real(c_double), intent(in) :: reference(n), log_trial(n), weights(n)
    real(c_double), intent(out) :: terms(n), integral
    integer(c_size_t) :: i
    integral = 0
    !$omp parallel do schedule(static) num_threads(threads) if(threads > 1) reduction(+:integral)
    do i = 1,n
        terms(i) = 0
        if (reference(i) > 0) terms(i) = weights(i) * (reference(i) * (log(reference(i)) - log_trial(i)))
        integral = integral + terms(i)
    end do
    !$omp end parallel do
end subroutine

! Each site's assigned and trial densities share the same stockholder fraction.
! Their log ratio therefore equals the molecular log ratio for nonzero fractions.
function kld_sites_omp(n, sites, threads, terms, fractions, totals) result(status) bind(C)
    use iso_c_binding, only: c_size_t, c_int, c_double
    implicit none
    integer(c_int), value :: threads
    integer(c_size_t), value :: n, sites
    real(c_double), intent(in) :: terms(n), fractions(sites,n)
    real(c_double), intent(out) :: totals(sites)
    integer(c_int) :: status
    integer(c_size_t) :: i, j
    totals = 0
    status = 0
    !$omp parallel do schedule(static) num_threads(threads) if(threads > 1) reduction(+:totals) reduction(max:status)
    do i = 1, n
        do j = 1, sites
            if (fractions(j,i) < 0) then
                status = 1
                cycle
            end if
            totals(j) = totals(j) + fractions(j,i) * terms(i)
        end do
    end do
    !$omp end parallel do
end function

! Compute the fitted density once per point and immediately accumulate its KLD.
! Each tile belongs to one atom. Retain its assigned density for spherical averaging.
function kld_gaussian_tile(n, ns, nt, threads, points, centers, offsets, scales, amplitudes, &
                          log_amplitudes, rho, weights, owner, retained, locals, global, trial_integral) &
                          result(status) bind(C)
    use iso_c_binding, only: c_int, c_double
    use stockholder, only: gaussian_fractions
    implicit none
    integer(c_int), value :: n, ns, nt, threads
    real(c_double), intent(in) :: points(3,n), centers(3,ns), scales(nt), amplitudes(nt), log_amplitudes(nt)
    integer(c_int), intent(in) :: offsets(ns+1)
    integer(c_int), value :: owner
    real(c_double), intent(in) :: rho(n), weights(n)
    real(c_double), intent(out) :: retained(n), locals(ns), global, trial_integral
    integer(c_int) :: status
    integer(c_int) :: point_status
    integer :: i, j
    logical :: signed_fit
    real(c_double) :: shapes(ns), total, log_trial, contribution

    status = 0
    global = 0
    locals = 0
    trial_integral = 0
    signed_fit = any(amplitudes < 0)
    !$omp parallel do schedule(static) num_threads(threads) if(threads > 1) &
    !$omp private(j,shapes,total,log_trial,contribution,point_status) &
    !$omp reduction(+:global,locals,trial_integral) reduction(max:status)
    do i = 1, n
        retained(i) = 0
        if (rho(i) < 0) then
            status = max(status, 1_c_int)
            cycle
        end if
        call gaussian_fractions(ns, nt, points(:,i), centers, offsets, scales, amplitudes, log_amplitudes, &
                                signed_fit, rho(i) /= 0, shapes, total, point_status, log_trial)
        if (point_status /= 0) then
            status = max(status, point_status)
            cycle
        end if
        trial_integral = trial_integral + weights(i) * total
        if (rho(i) == 0) cycle

        contribution = weights(i) * (rho(i) * (log(rho(i)) - log_trial))
        global = global + contribution
        do j = 1, ns
            locals(j) = locals(j) + shapes(j)*contribution
        end do
        if (owner > 0) retained(i) = rho(i) * shapes(owner)
    end do
    !$omp end parallel do
end function
