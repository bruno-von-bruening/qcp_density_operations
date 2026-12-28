! Shared point evaluator for stockholder KLD and distributed Cartesian moments.
module stockholder
    use iso_c_binding, only: c_int, c_double
    implicit none
contains

    pure subroutine gaussian_fractions(ns, nt, point, centers, offsets, scales, amplitudes, log_amplitudes, &
                                       signed_fit, active, shapes, total, status, log_trial)
        integer(c_int), intent(in) :: ns, nt, offsets(ns+1)
        real(c_double), intent(in) :: point(3), centers(3,ns), scales(nt), amplitudes(nt), log_amplitudes(nt)
        logical, intent(in) :: signed_fit, active
        real(c_double), intent(out) :: shapes(ns), total
        integer(c_int), intent(out) :: status
        real(c_double), optional, intent(out) :: log_trial
        integer :: j, k, squares
        real(c_double) :: r2(ns), factor, value, previous_scale, largest, shift, denominator

        ! KLD also integrates the promolecule at points where the reference is zero.
        status = 0
        do j = 1, ns
            r2(j) = sum((point-centers(:,j))**2)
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
            status = 3
            return
        end if
        total = sum(shapes)
        if (.not. active) return

        if (total >= tiny(total)) then
            denominator = total
            if (present(log_trial)) log_trial = log(total)
        else
            ! Apply a common log-sum-exp shift before forming relative weights.
            shift = -huge(shift)
            do j = 1, ns
                do k = offsets(j)+1, offsets(j+1)
                    shift = max(shift, log_amplitudes(k) - scales(k)*r2(j))
                end do
            end do
            if (shift == -huge(shift)) then
                status = 2
                return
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
                status = 3
                return
            else if (denominator <= 0) then
                status = 2
                return
            end if
            if (present(log_trial)) log_trial = shift + log(denominator)
        end if
        shapes = shapes / denominator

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
    end subroutine
end module stockholder
