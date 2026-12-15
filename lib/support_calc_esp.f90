! I am not so sure if 
subroutine calculate_esp(length_points, length_dens, eval_points, integration_points, integration_weights, density, esp) bind(C)
    use iso_c_binding
    implicit none

    integer(c_int), intent(in), value :: length_points, length_dens
    real(c_double), intent(in) :: eval_points(length_points*3), integration_points(length_dens*3), &
        integration_weights(length_dens), density(length_dens)
    real(c_double) :: eval_points_3D(3,length_points), integration_points_3D(3,length_dens), &
        distances_3D(3,length_dens), distances(length_dens)
    real(c_double), intent(out) :: esp(length_points)
    real(c_double), allocatable :: weighted_density(:)
    integer :: i,j
    real(c_double), parameter :: thres=1.e-5


    ! do i=1,length_points
    !     eval_points_3D(:,i)=eval_points(i*3-2:i*3)
    ! enddo
    ! do i=1,length_dens
    !     integration_points_3D(:,i)=integration_points(i*3-2:i*3)!, (/3,length_dens /))
    ! enddo
    
    eval_points_3D=reshape(eval_points, (/ 3, length_points/) )
    integration_points_3D=reshape(integration_points, (/ 3, length_dens /) )

    weighted_density = integration_weights * density

    ! Distances
    do i=1,length_points
        do j=1,length_dens
            distances_3D(:,j)=integration_points_3D(:,j)-eval_points_3D(:,i)
        enddo
        distances=sqrt( distances_3D(1,:)**2 + distances_3D(2,:)**2 + distances_3D(3,:)**2 )
        do j=1,length_dens
            if ( abs(distances(j)) < thres ) then
                distances(j)=0._c_double
            else
                distances(j)=1_c_double/distances(j)
            endif
        enddo
        esp(i)=dot_product(distances, weighted_density)

        ! esp(:)=abs(distances)
        !where ( abs(distances) < 1.e-5_c_double )
        !    distances=0.0_c_double
        !elsewhere
        !    distances=1_c_double/distances(j)
        !endwhere
    enddo

    
end subroutine calculate_esp


!  function average(v, count) bind(C)
!      use iso_c_binding
!      implicit none
!  
!      integer(c_int), intent(in), value :: count
!      real(c_double), intent(in) :: v(count)
!      real(c_double) :: average
!      integer(c_int) :: i
!  
!      average = 0.0d0
!      do i = 1 , count
!        average = average + v(i)
!      end do
!  
!      average=v(100)
!      print *, average
!      average = average / count
!  end function average

module tiled_coulomb
    implicit none
contains
subroutine calculate_esp_switched_interval(n, m, targets, sources, weights, density, esp, tile_size, &
                                           switch_radius, iterations, onset) bind(C)
    use iso_c_binding, only: c_int, c_double
    implicit none
    integer(c_int), value :: n, m, tile_size, iterations
    real(c_double), intent(in) :: targets(3,n), sources(3,m), weights(m), density(m)
    real(c_double), intent(out) :: esp(n)
    real(c_double), value :: switch_radius, onset
    real(c_double), parameter :: cutoff = 1.0e-5_c_double
    real(c_double), allocatable :: weighted_density(:)
    integer :: tile_index

    if (n == 0) return
    weighted_density = weights * density
    !$omp parallel do schedule(static) if(n > tile_size)
    do tile_index = 0, (n-1)/tile_size
        block
            integer :: first, last, count, i, j, k
            real(c_double) :: radius, charge, t, closest, boundary
            real(c_double), allocatable :: x(:), y(:), z(:), potential(:)

            first = 1 + tile_index * tile_size
            count = min(tile_size, n-first+1)
            last = first + (count - 1)
            allocate(x(count), y(count), z(count), potential(count))
            x = targets(1,first:last)
            y = targets(2,first:last)
            z = targets(3,first:last)
            potential = 0
            boundary = merge(switch_radius, cutoff, switch_radius > 0)
            do j = 1, m
                charge = weighted_density(j)
                ! Accumulate ordinary Coulomb terms across the tile in SIMD lanes.
                closest = boundary
                !$omp simd private(radius) reduction(min:closest)
                do i = 1, count
                    radius = sqrt((sources(1,j)-x(i))**2 + (sources(2,j)-y(i))**2 + (sources(3,j)-z(i))**2)
                    closest = min(closest, radius)
                    potential(i) = potential(i) + merge(charge, 0.0_c_double, radius >= boundary) / max(radius,boundary)
                end do
                ! Only tiles intersecting the switching sphere need the polynomial.
                if (switch_radius > 0 .and. closest < boundary) then
                    do i = 1, count
                        radius = sqrt((sources(1,j)-x(i))**2 + (sources(2,j)-y(i))**2 + (sources(3,j)-z(i))**2)
                        if (radius > onset .and. radius < switch_radius) then
                            t = (radius - onset) / (switch_radius - onset)
                            do k = 1, iterations
                                t = t*t*(3-2*t)
                            end do
                            potential(i) = potential(i) + charge * t / radius
                        end if
                    end do
                end if
            end do
            esp(first:last) = potential
        end block
    end do
    !$omp end parallel do
end subroutine calculate_esp_switched_interval
end module tiled_coulomb
