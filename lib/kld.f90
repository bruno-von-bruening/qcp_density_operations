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
    implicit none
    integer(c_int), value :: n, ns, nt, threads
    real(c_double), intent(in) :: points(3,n), centers(3,ns), scales(nt), amplitudes(nt), log_amplitudes(nt)
    integer(c_int), intent(in) :: offsets(ns+1)
    integer(c_int), value :: owner
    real(c_double), intent(in) :: rho(n), weights(n)
    real(c_double), intent(out) :: retained(n), locals(ns), global, trial_integral
    integer(c_int) :: status
    integer :: i, j, k, squares
    real(c_double) :: largest
    logical :: signed_fit
    real(c_double) :: r2(ns), shapes(ns), factor, value, total, previous_scale
    real(c_double) :: log_trial, shift, contribution, denominator

    status = 0
    global = 0
    locals = 0
    trial_integral = 0
    signed_fit = any(amplitudes < 0)
    !$omp parallel do schedule(static) num_threads(threads) if(threads > 1) &
    !$omp private(j,k,squares,r2,shapes,factor,value,total,previous_scale,largest) &
    !$omp private(log_trial,shift,contribution,denominator) &
    !$omp reduction(+:global,locals,trial_integral) reduction(max:status)
    do i = 1, n
        retained(i) = 0
        if (rho(i) < 0) then
            status = max(status, 1_c_int)
            cycle
        end if
        do j = 1, ns
            r2(j) = sum((points(:,i)-centers(:,j))**2)
            shapes(j) = 0
            largest = 0
            previous_scale = -1
            squares = 0
            factor = 0
            do k = offsets(j)+1, offsets(j+1)
                ! Refresh periodically to bound the roundoff amplified by repeated squaring.
                if (scales(k) == 2 * previous_scale .and. squares < 6) then
                    factor = factor * factor
                    squares = squares + 1
                else
                    factor = exp(-scales(k) * r2(j))
                    squares = 0
                end if
                previous_scale = scales(k)
                value = amplitudes(k) * factor
                if (factor < tiny(factor) .and. log_amplitudes(k) > 0) then
                    value = sign(exp(log_amplitudes(k) - scales(k) * r2(j)), amplitudes(k))
                end if
                shapes(j) = shapes(j) + value
                largest = max(largest, abs(value))
            end do
            ! Check cancellation before interpreting a tiny residual as a negative site.
            if (signed_fit .and. largest > 0 .and. shapes(j) <= sqrt(epsilon(value)) * largest) then
                shapes(j) = precise_shape(j, r2(j), 0.0_c_double)
            end if
        end do
        if (signed_fit .and. any(shapes < 0)) then
            status = max(status, 3_c_int)
            cycle
        end if
        total = sum(shapes)
        trial_integral = trial_integral + weights(i) * total
        if (rho(i) == 0) cycle

        if (total >= tiny(total)) then
            denominator = total
            log_trial = log(total)
        else
            ! Apply a common log-sum-exp shift before forming relative weights.
            shift = -huge(shift)
            do j = 1, ns
                do k = offsets(j)+1, offsets(j+1)
                    shift = max(shift, log_amplitudes(k) - scales(k)*r2(j))
                end do
            end do
            if (shift == -huge(shift)) then
                status = max(status, 2_c_int)
                cycle
            end if
            do j = 1, ns
                if (signed_fit) then
                    shapes(j) = precise_shape(j, r2(j), shift)
                else
                    shapes(j) = 0
                    do k = offsets(j)+1, offsets(j+1)
                        shapes(j) = shapes(j) + exp((log_amplitudes(k) - scales(k)*r2(j)) - shift)
                    end do
                end if
            end do
            denominator = sum(shapes)
            if (any(shapes < 0)) then
                status = max(status, 3_c_int)
                cycle
            else if (denominator <= 0) then
                status = max(status, 2_c_int)
                cycle
            end if
            log_trial = shift + log(denominator)
        end if
        contribution = weights(i) * (rho(i) * (log(rho(i)) - log_trial))
        global = global + contribution
        do j = 1, ns
            locals(j) = locals(j) + (shapes(j)/denominator)*contribution
        end do
        if (owner > 0) retained(i) = rho(i) * (shapes(owner)/denominator)
    end do
    !$omp end parallel do

contains

    ! Re-evaluate only ill-conditioned sums and underflowed tails. A common shift
    ! cancels in the fractions and is restored once in the molecular logarithm.
    pure function precise_shape(site, distance2, common_shift) result(shape)
        integer, parameter :: wide = selected_real_kind(18)
        integer, intent(in) :: site
        real(c_double), intent(in) :: distance2, common_shift
        real(c_double) :: shape
        real(wide) :: subtotal, exponent
        integer :: term

        subtotal = 0
        do term = offsets(site)+1, offsets(site+1)
            exponent = -real(scales(term), wide) * distance2 - common_shift
            subtotal = subtotal + amplitudes(term) * exp(exponent)
        end do
        shape = real(subtotal, c_double)
    end function
end function
