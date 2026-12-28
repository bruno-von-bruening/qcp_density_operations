"""Evaluate stockholder expansions, including signed BS-ISA fits and their tails."""
from collections import defaultdict
from math import fsum

import numpy as np
from qcp_objects.objects.basis import radial_atomic_basis


class GaussianSite:
    def __init__(self, basis):
        # Flatten contractions. Keep the signed amplitude separate from its log magnitude.
        primitives = [(c, norm, scale, order)
                      for c, norms, scales, orders in zip(basis.coefficients, basis.normalizations,
                                                         basis.exponent_scales, basis.exponent_orders)
                      for norm, scale, order in zip(norms, scales, orders) if c and norm]
        self.signed = any(c < 0 for c, *_ in primitives)
        if self.signed:
            # Merge identical exponents before evaluation so exact cancellation cannot hide a slower tail.
            groups = defaultdict(list)
            for c, norm, scale, order in primitives:
                groups[scale, order].append(c * norm)
            primitives = [(fsum(values), 1., scale, order) for (scale, order), values in groups.items()]
        self.terms = [(np.log(abs(c)) + np.log(norm), scale, order, c * norm)
                      for c, norm, scale, order in primitives if c]

    def _signed_values(self, r2, logarithmic):
        # Factor out the slowest decay before adding signed terms. This also covers radial KLD.
        r2 = np.asarray(r2, dtype=np.longdouble)
        slowest = min((scale for _, scale, _, _ in self.terms), default=0.)
        result = np.zeros_like(r2)
        for _, scale, _, amplitude in self.terms:
            result += amplitude * np.exp(-(np.longdouble(scale) - slowest) * r2)
        if np.any(result < 0):
            raise ValueError("Stockholder shape functions must be non-negative.")
        if logarithmic:
            with np.errstate(divide="ignore"):
                return np.asarray(np.log(result) - slowest * r2, dtype=float)
        return np.asarray(result * np.exp(-slowest * r2), dtype=float)

    def values(self, r2, *, logarithmic=False):
        if self.signed:
            return self._signed_values(r2, logarithmic)
        result = np.full_like(r2, -np.inf if logarithmic else 0.0)
        for log_amplitude, scale, order, _ in self.terms:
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
               for log_amp, _, order, _ in site.terms):
            # Adjacent doubled exponents can share one exponential via squaring.
            terms = [term for site in self.sites for term in sorted(site.terms, key=lambda t: t[1])]
            offsets = np.cumsum([0] + [len(site.terms) for site in self.sites], dtype=np.int32)
            scales = np.array([t[1] for t in terms], dtype=float)
            logs = np.array([t[0] for t in terms], dtype=float)
            amplitudes = np.array([t[3] for t in terms], dtype=float)
            self.quadratic = offsets, scales, amplitudes, logs

    @classmethod
    def from_partition(cls, part):
        from qcp_objects.objects.isa import Stockholder_Partitioning

        if type(part) is not Stockholder_Partitioning:
            return None
        for basis in part.basis_expansions:
            if (type(basis) is not radial_atomic_basis or basis.coefficients is None
                    or (any(c < 0 for c in basis.coefficients) and
                        any(order != 2 for group in basis.exponent_orders for order in group))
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
