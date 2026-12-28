"""Check both device paths on the default RDKit feature definitions."""

from pathlib import Path

import pytest

from kagiana.backends import cpu2d, gpu2d, probe_gpu
from kagiana.features import default_fdef_path
from kagiana.pool import KillableWorkerPool
from kagiana.query2d import build_sig_factory, fingerprint, load_params
from kagiana.schema import Status

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not probe_gpu().available, reason="requires CUDA, torch and nvMolKit"),
]


@pytest.mark.parametrize("use_popcount", [False, True], ids=["nvmolkit", "gpu-popcount"])
def test_default_fdef_scores_on_each_gpu_path(
    monkeypatch: pytest.MonkeyPatch, params_wide: Path, use_popcount: bool
) -> None:
    def unsupported(*_args: object) -> None:
        raise NotImplementedError("force the GPU popcount path")

    def unexpected_fallback(*_args: object) -> None:
        pytest.fail("The nvMolKit path fell back to popcount")

    if use_popcount:
        monkeypatch.setattr(gpu2d, "_intersections_with_nvmolkit", unsupported)
        # Force multiple slices, including a featureless row.
        monkeypatch.setattr(gpu2d, "_POPCOUNT_WORKSPACE_BYTES", 1024)
    else:
        monkeypatch.setattr(gpu2d, "_intersections_with_popcount", unexpected_fallback)

    fdef = default_fdef_path()
    params = load_params(params_wide)
    factory = build_sig_factory(fdef, params)
    smiles = ["NCCc1ccc(O)cc1", "C", "NCCc1ccc(OC)cc1", "NCCc1ccccc1"]
    reference = fingerprint(smiles[0], factory)
    with KillableWorkerPool(1, gpu2d.init_worker, (str(fdef), params, smiles[0]), start_method="spawn") as pool:
        rows = gpu2d.score_chunk(smiles, reference, pool, quiet=False)
    for smi, row in zip(smiles, rows, strict=True):
        expected = cpu2d.similarity_scores(reference, fingerprint(smi, factory))
        assert row["status"] == Status.OK
        assert (row["tanimoto"], row["dice"], row["simpson"]) == (
            expected.tanimoto, expected.dice, expected.simpson,
        )


def test_popcount_peak_memory_is_bounded_across_multiple_slices() -> None:
    """Measure live tensor bytes above baseline, allowing allocator/reduction overhead."""
    import numpy as np
    import torch

    width = 6396
    n_rows = 4 * gpu2d._popcount_slice_rows(width) + 1
    reference = np.full((1, width), 0x55, dtype=np.uint8)
    library = np.full((n_rows, width), 0xF0, dtype=np.uint8)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    counts = gpu2d._intersections_with_popcount(reference, library)
    peak = torch.cuda.max_memory_allocated() - baseline
    print(f"GPU popcount peak allocated bytes above baseline: {peak}")
    assert peak < 2 * gpu2d._POPCOUNT_WORKSPACE_BYTES
    assert np.all(counts == 2 * width)
