"""Regenerate the fluoromethane checkpoint for surface 2205 in a Psi4 environment."""
import argparse

import psi4


# Preserve the benchmark origin and orientation in bohr, including the small offsets.
GEOMETRY = """
F   0.0000001269   0.0000006357  -1.4118881058
C  -0.0000039088  -0.0000033893   1.1847183667
H  -0.5118876771  -1.8793800347   1.8662270685
H  -1.3716236543   1.3830159711   1.8662317240
H   1.8835336424   0.4963786783   1.8662239599
units bohr
symmetry c1
no_com
no_reorient
"""


def single_point(basis, charge=0, shift=0.0):
    # Use a singlet neutral and a doublet cation at the same nuclear geometry.
    molecule = psi4.geometry(f"{charge} {charge + 1}\n{GEOMETRY}")
    psi4.set_options({
        "basis": basis, "scf_type": "df", "reference": "uks" if charge else "rks",
        "dft_radial_points": 75, "dft_spherical_points": 302, "dft_radial_scheme": "treutler",
        "e_convergence": 1e-6, "d_convergence": 1e-6, "dft_grac_shift": shift,
    })
    return psi4.energy("pbe0", molecule=molecule, return_wfn=True)


def main():
    # Keep outputs for optional basis comparisons separate.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--basis", default="aug-cc-pvtz")
    args = parser.parse_args()
    stem = f"CH3F_{args.basis}"
    psi4.set_memory("3 GB")
    psi4.set_num_threads(4)
    psi4.core.set_output_file(stem + ".out", False)

    # Determine the GRAC shift from the uncorrected vertical IP and HOMO energy.
    neutral, wfn = single_point(args.basis)
    cation, _ = single_point(args.basis, charge=1)
    homo = float(wfn.epsilon_a_subset("AO", "ALL").np[wfn.nalpha() - 1])
    shift = cation - neutral + homo
    print(f"Neutral {neutral:.12f}, cation {cation:.12f}, HOMO {homo:.12f}, shift {shift:.12f} hartree")

    # Export the corrected neutral density.
    energy, corrected = single_point(args.basis, shift=shift)
    print(f"PBE0-GRAC {energy:.12f} hartree")
    psi4.fchk(corrected, stem + ".fchk")


if __name__ == "__main__":
    main()
