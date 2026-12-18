"""NumPy reductions for tiled stockholder KLD integration."""
import numpy as np


def get_KLD(ref, trial):
    """Evaluate pointwise KLD with zero contribution at zero reference density."""
    ref, trial = np.broadcast_arrays(ref, trial)
    if np.any(ref < 0) or np.any(trial < 0):
        raise ValueError("Reference and trial densities must be non-negative.")
    active = ref != 0
    if np.any(active & (trial == 0)):
        raise ValueError("Trial density must be nonzero where reference density is positive.")
    terms = np.zeros(ref.shape, dtype=float)
    terms[active] = ref[active] * (np.log(ref[active]) - np.log(trial[active]))
    return terms


def weighted_terms(reference, trial, weights, threads=1, *, logarithmic=False):
    reference, trial, weights = (np.asarray(values, dtype=float) for values in (reference, trial, weights))
    if reference.ndim != 1 or trial.shape != reference.shape or weights.shape != reference.shape:
        raise ValueError("Expected one reference, trial and weight per grid point.")
    if logarithmic:
        if np.any(reference < 0):
            raise ValueError("Reference and trial densities must be non-negative.")
        active = reference > 0
        if not np.isfinite(trial[active]).all():
            raise ValueError("Trial density must be nonzero where reference density is positive.")
        terms = np.zeros_like(reference, dtype=float)
        terms[active] = reference[active] * (np.log(reference[active]) - trial[active])
    else:
        terms = get_KLD(reference, trial)
    terms *= weights
    return terms, terms.sum()


def site_integrals(terms, fractions, nsites, threads=1):
    if fractions.shape != (terms.size, nsites):
        raise ValueError("Expected one stockholder fraction per active point and site.")
    if np.any(fractions < 0):
        raise ValueError("Stockholder fractions must be non-negative.")
    return np.einsum("i,ij->j", terms, fractions)
