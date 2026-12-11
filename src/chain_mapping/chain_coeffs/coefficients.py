from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from ..shared.validation import normalize_bath_blocks, normalize_chain_data, normalize_gauge, validate


@dataclass(frozen=True)
class ChainCoeffs:
    """A bath chain defined by one anchor, with long-range profiles labeled by their corresponding coordinate.

    ose_prof[i] is the on-site energy of bath site i.
    nnc_prof[0] couples the anchor to the first site; nnc_prof[i] connects sites i-1 and i for i >= 1.
    Each long-range profile has one coefficient per site and one coupled coordinate, including profs whose coefficients are all zero.
    adj_poly_overlaps stores optional normalized overlap diagnostics between adjacent chain polynomials.
    temp_K and gauge record the temperature and factor gauge used to generate these coefficients.
    """

    anchor: str
    temp_K: float = field(kw_only=True)
    gauge: str = field(default="cholesky", kw_only=True)
    lrc_coords: tuple[str, ...] = field(default=(), kw_only=True)
    ose_prof: Sequence[float]
    nnc_prof: Sequence[float]
    lrc_profs: tuple[Sequence[float], ...] = ()
    adj_poly_overlaps: Sequence[float] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "temp_K", validate(self.temp_K, ge=0, name="temp_K"))
        # Keep the original mapping label when loading or slicing historical coefficients.
        object.__setattr__(self, "gauge", normalize_gauge(self.gauge, allow_legacy=True))
        lrc_coords, ose_prof, nnc_prof, lrc_profs = normalize_chain_data(self.anchor, self.ose_prof, self.nnc_prof, self.lrc_profs, self.lrc_coords)
        object.__setattr__(self, "lrc_coords", lrc_coords)
        object.__setattr__(self, "ose_prof", ose_prof)
        object.__setattr__(self, "nnc_prof", nnc_prof)
        object.__setattr__(self, "lrc_profs", lrc_profs)

    def truncate(self, n: int) -> "ChainCoeffs":
        """Return the coefficients of the first 'n' sites."""
        if n > len(self.ose_prof):
            raise ValueError(f"Chain {self.anchor} has only {len(self.ose_prof)} coefficients, requested {n}.")
        return replace(
            self, ose_prof=self.ose_prof[:n], nnc_prof=self.nnc_prof[:n],
            lrc_profs=tuple(lrc_prof[:n] for lrc_prof in self.lrc_profs), adj_poly_overlaps=self.adj_poly_overlaps[:n - 1],
        )

    @property
    def n_lrc_profs(self) -> int:
        return len(self.lrc_profs)

    @property
    def sources(self) -> tuple[str, ...]:
        return (self.anchor, *self.lrc_coords)


@dataclass(frozen=True)
class Bath:
    """Chain-mapped bath, with allowed correlations and mapping metadata.

    None or () permits all correlations among the chain sources.
    Explicit blocks declare allowed groups.
    Coordinates are independent of any system operators.
    All chains must share a mapping temperature and factor gauge; an empty bath has neither.
    """

    chains: tuple[ChainCoeffs, ...]
    metadata: dict = field(default_factory=dict)
    correlation_blocks: tuple[tuple[str, ...], ...] | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        chains = tuple(self.chains)
        blocks = normalize_bath_blocks(chains, self.correlation_blocks)
        object.__setattr__(self, "correlation_blocks", blocks)
        object.__setattr__(self, "chains", chains)
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def gauge(self) -> str | None:
        return self.chains[0].gauge if self.chains else None

    @property
    def temp_K(self) -> float | None:
        return self.chains[0].temp_K if self.chains else None
