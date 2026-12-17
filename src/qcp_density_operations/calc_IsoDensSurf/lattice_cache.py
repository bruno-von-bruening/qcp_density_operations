"""A complete Cartesian density lattice and its portable NumPy archive."""

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


class LatticeDensity(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, validate_assignment=True)

    axes: tuple[np.ndarray, np.ndarray, np.ndarray]
    values: np.ndarray
    levels: int = Field(0, ge=0)
    # Raw fine-grid samples keyed by integer indices relative to bounds[0].
    samples: dict[tuple[int, int, int], float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_grid_shape(self):
        if any(axis.ndim != 1 or not axis.size for axis in self.axes):
            raise ValueError("Each lattice axis must be a nonempty one-dimensional array")
        if self.values.shape != tuple(axis.size for axis in self.axes):
            raise ValueError("Density shape must match the three lattice axes")
        return self

    @property
    def bounds(self):
        return np.array([[axis[0] for axis in self.axes], [axis[-1] for axis in self.axes]])

    @staticmethod
    def _cache_path(directory, source_digest, axes):
        key = sha256(source_digest.encode("ascii"))
        key.update(np.asarray([len(a) for a in axes], dtype="<i8").tobytes())
        for axis in axes:
            key.update(np.asarray(axis, dtype="<f8").tobytes())
        return Path(directory) / f"isodens-v2-{key.hexdigest()}.npz"

    @classmethod
    def from_cache(cls, directory, source_digest, axes):
        path = cls._cache_path(directory, source_digest, axes)
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as archive:
            if (archive["source_digest"].item() != source_digest or
                    any(not np.array_equal(archive[name], axis) for name, axis in zip("xyz", axes))):
                raise ValueError(f"Wavefunction or grid coordinates do not match {path}")
            values = archive["density"]
        shape = tuple(len(axis) for axis in axes)
        if values.shape != (np.prod(shape),) or values.dtype.kind != "f" or not np.isfinite(values).all():
            raise ValueError(f"Invalid lattice density in {path}")
        return cls(axes=axes, values=values.reshape(shape))

    def save(self, directory, source_digest):
        path = self._cache_path(directory, source_digest, self.axes)
        path.parent.mkdir(parents=True, exist_ok=True)
        x, y, z = self.axes
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                np.savez(stream, source_digest=source_digest, x=x, y=y, z=z, density=self.values.ravel())
                stream.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)

    @classmethod
    def from_grid(cls, mesh, points, evaluate, directory=None, source_digest=None):
        axes = (mesh[0][:, 0, 0], mesh[1][0, :, 0], mesh[2][0, 0, :])
        if directory is not None:
            saved = cls.from_cache(directory, source_digest, axes)
            if saved is not None:
                return saved
        lattice = cls(axes=axes, values=evaluate(points).reshape(mesh[0].shape))
        if directory is not None:
            lattice.save(directory, source_digest)
        return lattice


def lattice_density(directory, source_digest, mesh, points, evaluate):
    """Return the flat grid values for callers using the array interface."""
    return LatticeDensity.from_grid(mesh, points, evaluate, directory, source_digest).values.ravel()
