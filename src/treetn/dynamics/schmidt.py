import numpy as np

from ..backend import Array, array_module, to_numpy


def _parent_bond_schmidt_coeffs(site_tensor: Array) -> Array:
    """Compute the parent-bond Schmidt spectrum of an orthogonality-center site_tensor."""
    xp = array_module(site_tensor)
    matrix = xp.reshape(site_tensor, (site_tensor.shape[0], int(np.prod(site_tensor.shape[1:]))))
    return xp.linalg.svd(matrix, full_matrices=False, compute_uv=False)


class _SchmidtRecorder:
    """Container for site and time-resolved Schmidt coefficients from an evolution run.

    For convenience these are by site rather than the bond; here the site's coefficients indicate the coefficients along its parent bond.
    """

    def __init__(self) -> None:
        self.coeffs_by_site: dict[str, list[np.ndarray]] = {}
        self.schmidt_times: list[float] = []
        self.last_recorded_time: float | None = None

    def record(self, time: float, site: str, site_tensor: Array) -> None:
        """Compute then record the normalized Schmidt coefficients along the parent-bond axis of 'site_tensor' by 'time'. 'site' is child-side of the bond."""
        if self.last_recorded_time != time:
            self.schmidt_times.append(time)
            self.last_recorded_time = time
        coeffs = to_numpy(_parent_bond_schmidt_coeffs(site_tensor))
        coeffs = coeffs / np.linalg.norm(coeffs)
        self.coeffs_by_site.setdefault(site, []).append(coeffs)

    def hist(self) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Returns a tuple containing: numpy array of the Schmidt record times and a dict mapping Site to a 2D array of evolution step index to Schmidt coefficients."""
        return (np.asarray(self.schmidt_times), {site: _stack_padded(series) for site, series in self.coeffs_by_site.items()})


def _stack_padded(series: list[np.ndarray]) -> np.ndarray:
    """Stack spectra, zero-padding earlier ones recorded before a bond grew."""
    width = max(len(coeffs) for coeffs in series)
    return np.stack([np.pad(coeffs, (0, width - len(coeffs))) for coeffs in series], axis=0)
