"""Chemical-feature factory loading, cached per process.

Building a feature factory from an fdef file is expensive relative to scoring a
single molecule, and the resulting object does not survive pickling well, so
worker processes build it once from a path and keep it in this cache.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from rdkit import RDConfig
from rdkit.Chem import ChemicalFeatures

from .schema import InputError

#: The fdef RDKit installs with itself, used when the caller names none.
DEFAULT_FDEF_NAME = "BaseFeatures.fdef"


def default_fdef_path() -> Path:
    """The feature definitions used when ``--fdef`` is not given.

    Shipping definitions of our own as the default would screen against a vocabulary the caller
    cannot look up anywhere; RDKit's travel with the RDKit a run imports, so a result stays
    traceable to a version of them.  They are also what every RDKit install already has, which is
    why there is no need to carry a copy.
    """
    path = Path(RDConfig.RDDataDir) / DEFAULT_FDEF_NAME
    if not path.is_file():
        raise InputError(
            f"RDKit's own feature definitions were not found at {path}; pass --fdef explicitly"
        )
    return path


@lru_cache(maxsize=4)
def _build(path_str: str) -> Any:
    return ChemicalFeatures.BuildFeatureFactory(path_str)


def load_feature_factory(fdef_path: str | Path) -> Any:
    """Return a feature factory for ``fdef_path``, reusing a cached instance."""
    path = Path(fdef_path)
    if not path.is_file():
        raise InputError(f"fdef file not found: {path}")
    try:
        return _build(str(path))
    except InputError:
        raise
    except Exception as exc:  # malformed fdef
        raise InputError(f"failed to read fdef file {path}: {exc}") from exc


def feature_families(fdef_path: str | Path) -> list[str]:
    """List the feature families defined by an fdef file."""
    factory = load_feature_factory(fdef_path)
    return list(factory.GetFeatureFamilies())
