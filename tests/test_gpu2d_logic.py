"""Exercise the GPU 2D data layout and fallback policy without CUDA."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kagiana.backends import gpu2d
from kagiana.features import default_fdef_path
from kagiana.pool import KillableWorkerPool
from kagiana.query2d import build_sig_factory, fingerprint, load_params


@pytest.mark.parametrize("n_bits", [1, 8, 31, 32, 33, 51_156])
def test_word_padding_preserves_the_last_bit_and_adds_only_zeros(n_bits: int) -> None:
    packed = gpu2d.pack_uint8([(n_bits - 1,), ()], n_bits)
    assert packed.shape == (2, ((n_bits + 31) // 32) * 4)
    assert packed.dtype == np.uint8
    assert packed[0, (n_bits - 1) // 8] == 1 << ((n_bits - 1) % 8)
    assert np.unpackbits(packed).sum() == 1


def test_default_fdef_reaches_the_kernel_with_packed_words(
    monkeypatch: pytest.MonkeyPatch, params_wide: Path
) -> None:
    factory = build_sig_factory(default_fdef_path(), load_params(params_wide))
    reference = fingerprint("NCCc1ccc(O)cc1", factory)
    n_bits = reference.GetNumBits()
    bits = tuple(reference.GetOnBits())
    ref = gpu2d.pack_uint8([bits], n_bits)
    lib = gpu2d.pack_uint8([bits, bits[:1], ()], n_bits)

    def kernel(left: np.ndarray, right: np.ndarray) -> SimpleNamespace:
        for words, packed in ((left, ref), (right, lib)):
            assert words.dtype in (np.int32, np.uint32)
            assert words.flags.c_contiguous
            np.testing.assert_array_equal(words.view(np.uint8), packed)
        # nvMolKit returns an AsyncGpuResult whose numpy() performs the transfer.
        return SimpleNamespace(numpy=lambda: np.array([[1, 1 / len(bits), 0]], dtype=np.float32))

    module = SimpleNamespace(crossTanimotoSimilarity=kernel)
    monkeypatch.setitem(sys.modules, "nvmolkit.similarity", module)
    result = gpu2d._intersections_with_nvmolkit(ref, lib, len(bits), np.array([len(bits), 1, 0]))
    np.testing.assert_array_equal(result, gpu2d.intersections_numpy(ref, lib))


def test_kernel_failure_reports_its_real_cause_before_gpu_popcount(
    monkeypatch: pytest.MonkeyPatch, params_wide: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def unsupported(*_args: object) -> None:
        raise TypeError("packed array input unsupported")

    module = SimpleNamespace(crossTanimotoSimilarity=unsupported)
    monkeypatch.setitem(sys.modules, "nvmolkit.similarity", module)
    monkeypatch.setattr(gpu2d, "_intersections_with_popcount", gpu2d.intersections_numpy)
    smiles = "NCCc1ccc(O)cc1"
    params = load_params(params_wide)
    fdef = str(default_fdef_path())
    reference = fingerprint(smiles, build_sig_factory(fdef, params))
    with KillableWorkerPool(1, gpu2d.init_worker, (fdef, params, smiles), start_method="spawn") as pool:
        rows = gpu2d.score_chunk([smiles], reference, pool, quiet=False)
    message = capsys.readouterr().err
    assert "TypeError: packed array input unsupported" in message
    assert "GPU popcount" in message
    assert rows[0]["tanimoto"] == rows[0]["dice"] == rows[0]["simpson"] == 1.0


def test_device_failures_are_not_misreported_as_unsupported_width(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_args: object) -> None:
        raise RuntimeError("CUDA error: illegal memory access")

    monkeypatch.setitem(sys.modules, "nvmolkit.similarity", SimpleNamespace(crossTanimotoSimilarity=broken))
    packed = gpu2d.pack_uint8([(0,)], 32)
    with pytest.raises(RuntimeError, match="CUDA error"):
        gpu2d._intersections_with_nvmolkit(packed, packed, 1, np.array([1]))


def test_popcount_stays_in_bytes_until_the_row_reduction() -> None:
    values = np.arange(256, dtype=np.uint8)
    counts = gpu2d._byte_popcounts(values)
    assert counts.dtype == np.uint8
    np.testing.assert_array_equal(counts, [i.bit_count() for i in range(256)])


def test_popcount_batch_shrinks_with_packed_width() -> None:
    default_width = 6396
    rows = gpu2d._popcount_slice_rows(default_width)
    assert 1 <= gpu2d._popcount_slice_rows(2 * default_width) < rows < gpu2d._popcount_slice_rows(32)
    assert rows * default_width < gpu2d._POPCOUNT_WORKSPACE_BYTES
    assert gpu2d._popcount_slice_rows(gpu2d._POPCOUNT_WORKSPACE_BYTES) == 1
