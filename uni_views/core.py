"""Verify the provenance and feature rows of a precomputed UNI v1 cache."""
import hashlib
import json

import h5py
import numpy as np


FEATURE_DIM = 1024
SCHEMA = "uni-full-patch-views-v1"
INDEPENDENT_D4 = "independent_uniform_v1"
DISTINCT_D4 = "uniform_distinct_v1"


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def view_codes(seed, slide_id, row, distinct_views=False):
    """Deterministic D4 draws; optionally condition the second code on B != A."""
    if type(distinct_views) is not bool:
        raise ValueError("distinct_views must be boolean")
    digest = hashlib.sha256(json.dumps([int(seed), slide_id, int(row)]).encode()).digest()
    a, b = digest[0] % 8, digest[1] % 8
    if not distinct_views or a != b:
        return a, b
    # Rejection keeps the second code uniform among the other seven. Each
    # digest byte has exactly 32 representatives for each of the eight codes.
    candidates = digest[2:]
    while True:
        for byte in candidates:
            b = byte % 8
            if b != a:
                return a, b
        digest = hashlib.sha256(digest).digest()
        candidates = digest


def verify_output(path, expected=None, require_reference=False, allow_pilot=False):
    """Check completion, row identity and feature checksums in bounded chunks."""
    with h5py.File(path, "r") as handle:
        meta = json.loads(handle.attrs["metadata_json"])
        if handle.attrs.get("complete", 0) != 1 or meta.get("schema") != SCHEMA:
            raise ValueError(f"Incomplete or unsupported feature file: {path}")
        if meta["pilot"] and not allow_pilot:
            raise ValueError("Pilot subsets cannot be used as full patient bags")
        if expected is not None:
            for key in ("run_sha256", "patient_id", "slide_id", "rows", "coords_sha256"):
                if meta[key] != expected[key]:
                    raise ValueError(f"Resume/source mismatch: {key}")
        n = meta["rows"]
        if (type(n) is not int or n < 1 or meta["source_rows"] < n or
                meta["pilot"] != (n != meta["source_rows"])):
            raise ValueError("Invalid feature row provenance")
        if require_reference and not meta["include_reference"]:
            raise ValueError("An unaugmented reference is required for training integration")
        coords = handle["coords"]
        if coords.shape != (n, 2):
            raise ValueError("Coordinate identity was changed")
        coordinate_hash = hashlib.sha256()
        for start in range(0, n, 2048):
            coordinate_hash.update(np.asarray(coords[start:start + 2048], dtype="<i8").tobytes(order="C"))
        if coordinate_hash.hexdigest() != meta["output_coords_sha256"]:
            raise ValueError("Coordinate identity was changed")
        if not meta["pilot"] and meta["output_coords_sha256"] != meta["coords_sha256"]:
            raise ValueError("Full bag coordinates differ from the source")
        row_index = handle["row_index"]
        if row_index.shape != (n,):
            raise ValueError("Feature rows were reordered or omitted")
        for start in range(0, n, 2048):
            stop = min(start + 2048, n)
            if not np.array_equal(row_index[start:stop], np.arange(start, stop, dtype=np.int64)):
                raise ValueError("Feature rows were reordered or omitted")
        policy = meta.get("d4_sampling_policy", INDEPENDENT_D4)
        if policy not in (INDEPENDENT_D4, DISTINCT_D4):
            raise ValueError("Unknown D4 sampling policy in feature file")
        if expected is not None and expected.get("d4_sampling_policy", policy) != policy:
            raise ValueError("Resume/source mismatch: d4_sampling_policy")
        codes_a, codes_b = handle["transform_a"], handle["transform_b"]
        if codes_a.shape != (n,) or codes_b.shape != (n,):
            raise ValueError("Transform record does not match the deterministic view recipe")
        equal_pairs = 0
        for start in range(0, n, 2048):
            stop = min(start + 2048, n)
            expected_codes = np.array(
                [view_codes(meta["seed"], meta["slide_id"], i, policy == DISTINCT_D4)
                 for i in range(start, stop)], dtype=np.uint8)
            a, b = codes_a[start:stop], codes_b[start:stop]
            if not np.array_equal(a, expected_codes[:, 0]) or not np.array_equal(b, expected_codes[:, 1]):
                raise ValueError("Transform record does not match the deterministic view recipe")
            equal_pairs += int(np.count_nonzero(a == b))
        if meta.get("identical_transform_pairs", equal_pairs) != equal_pairs:
            raise ValueError("Incorrect identical transform pair count")
        names = ["features_a", "features_b"]
        if require_reference or meta["include_reference"]:
            names.append("features_reference")
        for name in names:
            ds = handle[name]
            if ds.shape != (n, FEATURE_DIM) or ds.dtype != np.dtype("float32"):
                raise ValueError(f"Invalid UNI v1 features: {name}")
            checksum = hashlib.sha256()
            for start in range(0, n, 2048):
                block = ds[start:start + 2048]
                if not np.isfinite(block).all():
                    raise ValueError(f"Nonfinite features: {name}")
                checksum.update(block.tobytes(order="C"))
            if ds.attrs.get("sha256") != checksum.hexdigest():
                raise ValueError(f"Feature checksum mismatch: {name}")
    return meta
