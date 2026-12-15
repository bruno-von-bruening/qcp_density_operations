"""Evaluate positive stockholder expansions, including their floating-point tails."""
import numpy as np
from qcp_objects.objects.basis import radial_atomic_basis


class GaussianSite:
    def __init__(self, basis):
        # Flatten contractions while retaining the coefficient of each primitive.
        terms = [(np.log(c) + np.log(norm), scale, order)
                 for c, norms, scales, orders in zip(basis.coefficients, basis.normalizations,
                                                       basis.exponent_scales, basis.exponent_orders)
                 for norm, scale, order in zip(norms, scales, orders) if c and norm]
        self.terms = terms

    def values(self, r2, *, logarithmic=False):
        result = np.full_like(r2, -np.inf if logarithmic else 0.0)
        for log_amplitude, scale, order in self.terms:
            power = r2 if order == 2 else np.power(r2, order / 2)
            exponent = log_amplitude - scale * power
            if logarithmic:
                np.logaddexp(result, exponent, out=result)
            else:
                result += np.exp(exponent)
        return result


class GaussianFit:
    def __init__(self, part):
        self.centers = np.ascontiguousarray(part.centers, dtype=np.float64)
        self.sites = [GaussianSite(basis) for basis in part.basis_expansions]

        self.quadratic = None
        if all(order == 2 and abs(log_amp) < 700 for site in self.sites
               for log_amp, _, order in site.terms):
            # Adjacent doubled exponents can share one exponential via squaring.
            terms = [term for site in self.sites for term in sorted(site.terms, key=lambda t: t[1])]
            offsets = np.cumsum([0] + [len(site.terms) for site in self.sites], dtype=np.int32)
            scales = np.array([t[1] for t in terms], dtype=float)
            logs = np.array([t[0] for t in terms], dtype=float)
            self.quadratic = offsets, scales, np.exp(logs), logs

    @classmethod
    def from_partition(cls, part):
        from qcp_objects.objects.isa import Stockholder_Partitioning

        if type(part) is not Stockholder_Partitioning:
            return None
        for basis in part.basis_expansions:
            if (type(basis) is not radial_atomic_basis or basis.coefficients is None
                    or any(c < 0 for c in basis.coefficients)
                    or any(v < 0 for group in (*basis.normalizations, *basis.exponent_scales)
                           for v in group)):
                return None
        return cls(part)

    def samples(self, points, reference):
        # Only the positive-reference rows need fractions and a logarithm.
        shape = np.empty((len(points), len(self.sites)))
        for i, (center, site) in enumerate(zip(self.centers, self.sites)):
            delta = points - center
            shape[:, i] = site.values(np.einsum("ij,ij->i", delta, delta))
        trial = shape.sum(axis=1)
        active = reference != 0
        ordinary = active & (trial >= np.finfo(float).tiny)
        tail = active & ~ordinary
        logs = np.zeros(len(points))
        logs[ordinary] = np.log(trial[ordinary])
        shape[ordinary] /= trial[ordinary, None]
        if tail.any():
            tail_points = points[tail]
            log_shapes = np.empty((len(tail_points), len(self.sites)))
            for i, (center, site) in enumerate(zip(self.centers, self.sites)):
                delta = tail_points - center
                log_shapes[:, i] = site.values(np.einsum("ij,ij->i", delta, delta), logarithmic=True)
            shift = log_shapes.max(axis=1, keepdims=True)
            if not np.isfinite(shift).all():
                raise ValueError("Trial density must be nonzero where reference density is positive.")
            shifted = np.exp(log_shapes - shift)
            sums = shifted.sum(axis=1)
            logs[tail] = shift[:, 0] + np.log(sums)
            shape[tail] = shifted / sums[:, None]
        return trial, logs, shape[active]
