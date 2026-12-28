"""2D screening with the similarity matrix computed on the GPU.

Only part of this work can move to the GPU.  Building a 2D pharmacophore
fingerprint is RDKit graph work on the CPU, so it stays on the worker
processes; what the GPU takes over is the all-against-one bit-vector
comparison.  That means the speed-up here is bounded by fingerprint
generation, and matters most for large libraries.

The intersection count the three scores need comes from nvMolKit's Tanimoto
kernel. If the installed API cannot take the packed fingerprints, a byte-wise
GPU popcount computes the same counts.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ..pool import KillableWorkerPool
from ..progress import note, progress_bar
from ..query2d import Params2D, build_sig_factory, fingerprint, reference_fingerprint
from ..schema import Status

NAN = float("nan")


def init_worker(
    fdef_path: str, params: Params2D, reference_smiles: str
) -> Callable[[str], tuple[tuple[int, ...], int] | None]:
    """Worker task returning the on-bit indices of a molecule's fingerprint."""
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    sig_factory = build_sig_factory(fdef_path, params)

    def task(smiles: str) -> tuple[tuple[int, ...], int] | None:
        query_fp = fingerprint(smiles, sig_factory)
        if query_fp is None:
            return None
        return tuple(query_fp.GetOnBits()), query_fp.GetNumBits()

    return task


def pack_uint8(on_bits: list[tuple[int, ...]], n_bits: int) -> np.ndarray:
    """Pad each row with zero bits so nvMolKit can read full 32-bit words."""
    n_bytes = ((n_bits + 31) // 32) * 4
    packed = np.zeros((len(on_bits), n_bytes), dtype=np.uint8)
    for row, bits in enumerate(on_bits):
        for bit in bits:
            packed[row, bit >> 3] |= np.uint8(1 << (bit & 7))
    return packed


def _intersections_with_nvmolkit(
    reference: np.ndarray, library: np.ndarray, reference_count: int, counts: np.ndarray
) -> np.ndarray:
    """Recover the common bit count from nvMolKit's Tanimoto similarity.

    With the two on-bit counts known, the intersection follows from
    ``i = t (a + b) / (1 + t)``. Round only after converting to double precision.
    """
    from nvmolkit.similarity import crossTanimotoSimilarity

    if not reference_count or not len(library):
        return np.zeros(len(library), dtype=np.int64)

    # nvMolKit accepts packed NumPy words directly. AsyncGpuResult.numpy()
    # synchronizes the kernel and transfers the result to the host.
    similarity = crossTanimotoSimilarity(
        np.ascontiguousarray(reference).view(np.int32),
        np.ascontiguousarray(library).view(np.int32),
    )
    tanimoto = np.asarray(similarity.numpy(), dtype=np.float64).reshape(-1)
    if tanimoto.shape != counts.shape or not np.all((tanimoto >= 0) & (tanimoto <= 1)):
        raise RuntimeError("nvMolKit returned invalid Tanimoto similarities")
    totals = counts.astype(np.float64) + float(reference_count)
    intersections = tanimoto * totals / (1.0 + tanimoto)
    return np.rint(intersections).astype(np.int64)


def intersections_numpy(reference: np.ndarray, library: np.ndarray) -> np.ndarray:
    """Intersection counts on the CPU, used as the reference implementation."""
    common = np.bitwise_and(library, reference)
    return np.unpackbits(common, axis=1).sum(axis=1).astype(np.int64)


#: Working memory for the packed reference, row blocks and their temporaries.
_POPCOUNT_WORKSPACE_BYTES = 64 * 1024 * 1024


def _popcount_slice_rows(width: int) -> int:
    """Budget by packed byte width, allowing at least one row to make progress."""
    # The reduction may promote all byte counts to int64. Allow for that
    # alongside the intersection bytes, byte counts and one sum per row.
    sum_bytes = np.dtype(np.int64).itemsize
    row_bytes = width * (2 + sum_bytes) + sum_bytes
    return max(1, (_POPCOUNT_WORKSPACE_BYTES - width) // row_bytes)


def _byte_popcounts(values: Any) -> Any:
    """Count bits in parallel within each byte, avoiding an int64 lookup index."""
    pairs = values - ((values >> 1) & 0x55)
    nibbles = (pairs & 0x33) + ((pairs >> 2) & 0x33)
    return (nibbles + (nibbles >> 4)) & 0x0F


def _intersections_with_popcount(
    reference: np.ndarray, library: np.ndarray
) -> np.ndarray:
    """Intersection counts from a byte-wise popcount on the GPU."""
    import torch

    device = torch.device("cuda")
    reference_t = torch.from_numpy(reference).to(device)
    slice_rows = _popcount_slice_rows(library.shape[1])
    results = np.empty(len(library), dtype=np.int64)
    for start in range(0, len(library), slice_rows):
        stop = start + slice_rows
        common = torch.from_numpy(library[start:stop]).to(device) & reference_t
        results[start:stop] = _byte_popcounts(common).sum(dim=1, dtype=torch.int64).cpu().numpy()
    return results


def score_chunk(
    smiles: list[str],
    fdef_path: str,
    params: Params2D,
    reference_smiles: str,
    jobs: int,
    quiet: bool,
) -> list[dict[str, Any]]:
    """Fingerprint a chunk on the CPU, then score it against the GPU."""
    sig_factory = build_sig_factory(fdef_path, params)
    reference_fp = reference_fingerprint(reference_smiles, sig_factory)
    reference_count = reference_fp.GetNumOnBits()
    n_bits = reference_fp.GetNumBits()

    rows: list[dict[str, Any]] = [{} for _ in smiles]
    on_bits: list[tuple[int, ...]] = []
    scored_positions: list[int] = []

    with progress_bar(len(smiles), "pharm2d fingerprints", quiet) as bar, KillableWorkerPool(
        n_workers=min(jobs, max(1, len(smiles))),
        initializer=init_worker,
        initargs=(fdef_path, params, reference_smiles),
        timeout=None,
    ) as pool:
        for result in pool.map_ordered(smiles):
            position = result.index
            if result.status != Status.OK or result.value is None:
                status = (
                    Status.PARSE_ERROR
                    if result.status == Status.OK
                    else result.status
                )
                detail = (
                    "RDKit could not parse the SMILES string"
                    if result.status == Status.OK
                    else result.detail
                )
                rows[position] = {
                    "tanimoto": NAN,
                    "dice": NAN,
                    "simpson": NAN,
                    "status": status,
                    "elapsed_s": result.elapsed_s,
                    "_detail": detail,
                }
            else:
                bits, _width = result.value
                on_bits.append(bits)
                scored_positions.append(position)
                rows[position] = {"elapsed_s": result.elapsed_s}
            bar.update(1)

    if not scored_positions:
        return rows

    reference_packed = pack_uint8([tuple(reference_fp.GetOnBits())], n_bits)
    library_packed = pack_uint8(on_bits, n_bits)
    counts = np.array([len(bits) for bits in on_bits], dtype=np.int64)

    try:
        intersections = _intersections_with_nvmolkit(
            reference_packed, library_packed, reference_count, counts
        )
    except (ImportError, TypeError, ValueError, NotImplementedError) as exc:
        # Incompatible APIs can use the other GPU implementation. Device
        # errors, including CUDA out-of-memory, must reach the caller.
        note(
            f"gpu 2D: using GPU popcount after nvMolKit failed ({type(exc).__name__}: {exc})",
            quiet,
        )
        intersections = _intersections_with_popcount(reference_packed, library_packed)

    for offset, position in enumerate(scored_positions):
        a = reference_count
        b = int(counts[offset])
        i = int(intersections[offset])
        union = a + b - i
        total = a + b
        smaller = min(a, b)
        rows[position].update(
            {
                "tanimoto": i / union if union else 0.0,
                "dice": 2 * i / total if total else 0.0,
                "simpson": i / smaller if smaller else 0.0,
                "status": Status.OK,
                "_detail": "",
            }
        )
    return rows


def expected_scores_match_cpu(a: int, b: int, i: int) -> tuple[float, float, float]:
    """The same score formulas as the CPU backend, exposed for tests."""
    union = a + b - i
    total = a + b
    smaller = min(a, b)
    return (
        i / union if union else 0.0,
        2 * i / total if total else 0.0,
        i / smaller if smaller else 0.0,
    )
