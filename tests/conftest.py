"""Shared fixtures: paths to the small CSV / fdef inputs used by the tests."""

from __future__ import annotations

from pathlib import Path

import pytest

DATA = Path(__file__).parent / "data"


@pytest.fixture
def library() -> Path:
    return DATA / "library.csv"


@pytest.fixture
def query() -> Path:
    return DATA / "query.csv"


@pytest.fixture
def fdef() -> Path:
    return DATA / "test.fdef"


@pytest.fixture
def params() -> Path:
    return DATA / "params.json"


@pytest.fixture
def params_wide() -> Path:
    """Params that can sign the reference ligand against RDKit's own feature definitions.

    RDKit prunes the bin combinations a triangle inequality forbids, and with the richer families
    of ``BaseFeatures.fdef`` the bins in ``params.json`` put the reference ligand itself among
    them.  These hold one bin wide enough to escape that, which is why a test that omits
    ``--fdef`` needs them; they are the bins ``examples/params.json`` documents.
    """
    return DATA / "params_wide.json"


@pytest.fixture
def pharmacophore() -> Path:
    return DATA / "pharmacophore.csv"
