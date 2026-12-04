
# I already have a class here.
from qcp_objects.objects.basis import molecular_radial_basis, radial_atomic_basis

molecular_radial_basis(

)

def hydrogen_basis():
    return radial_atomic_basis(
        exponent_scales=[[1.0]],
        exponent_orders=[[2.0]],
        normalizations=[[1.0]],
        coefficients=[1.0],
    )

basis = molecular_radial_basis(
    centers=[(0.0, 0.0, 0.0), (0.0, 0.0, 1.4)],
    atom_types=["H", "H"],
    basis_expansions=[hydrogen_basis(), hydrogen_basis()],
)
