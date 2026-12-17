"""Translate distributed or primitive Psi4 moments to one expansion centre in bohr."""

from math import comb

import numpy as np
from qcp_objects.convention.multipolar_ordering import CartesianComponentOrder
from qcp_objects.objects.properties import DistributedMultipoleMoments, read_mom_file


def psi4_sites(source, charge, highest):
    # Psi4 stores symmetric Cartesian components in atomic units and omits the monopole.
    ranks = source["ranks"]
    components = source["multipoles"]
    if source["representation"].lower() != "cartesian" or source["length_units"].upper() != "BOHR":
        raise ValueError("Expected Cartesian Psi4 moments in atomic units")
    if sum(comb(rank + 2, 2) for rank in ranks) != len(components):
        raise ValueError("Mismatch between Psi4 ranks and tensor components")
    if set(range(1, highest + 1)).difference(ranks):
        raise ValueError(f"Psi4 moments are incomplete through rank {highest}")

    # Convert primitive moments to Stone normalization before projection and translation.
    moments = {"mon": [charge]}
    start = 0
    for rank in ranks:
        stop = start + comb(rank + 2, 2)
        scale = comb(2 * rank, rank) / 2**rank
        moments[read_mom_file.tag_to_rank[rank]] = scale * np.asarray(components[start:stop])
        start = stop
    return DistributedMultipoleMoments(atom_types=[1], atom_coordinates=[source["expansion_center"]],
                                       cartesian_moments=[moments], ordering=CartesianComponentOrder.LOWER_TRIANGULAR)


def molecular_expansion(request):
    # Translate all source ranks before selecting the potential contributions.
    ranks, center = request["ranks"], request["center"]
    if "psi4" in request:
        sites = psi4_sites(request["psi4"], request["charge"], max(ranks))
    else:
        sites = DistributedMultipoleMoments(**request["distributed"])
    total = sites.get_total_moments(center, center_units="BOHR", max_rank=max(ranks))
    tags = read_mom_file.tag_to_rank
    blocks = {tags[rank]: total.tensor_elements[start:stop]
              for rank, (start, stop) in zip(total.ranks, total.slices)}
    representation = "cartesian_moments" if total.representation == "C" else "spherical_moments"
    return DistributedMultipoleMoments(atom_types=[1], atom_coordinates=[center], ordering=total.ordering,
                                         **{representation: [blocks]})
