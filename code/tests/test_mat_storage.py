"""Native MATLAB storage contract used by every stage, including new stages."""
import os
import sys
import tempfile
import numpy as np
from scipy.io import loadmat

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import safi_store as store
import safi_config as cfg
import safi_data_viewer

with tempfile.TemporaryDirectory() as folder:
    arrays = {"events": np.zeros((0, 22)), "single": np.ones((1, 3)),
              "text": np.array(["Cy5", "AR", "中文路径"]),
              "flag": np.array(True), "scalar": np.array(3),
              "enrichment": np.array({"ok": False, "reason": "no events"}, dtype=object)}
    for step in ("step1", "step3a", "step3", "step4", "step5", "step6", "step6b", "step7", "step8", "step9"):
        path = store.save(step, "synthetic", arrays, out=folder,
                          extra_upstream={"particle_master": "synthetic-master"})
        assert path.endswith(".mat")
        native = loadmat(path)
        assert native["events"].shape == (0, 22)
        assert native["enrichment"].dtype.names == ("ok", "reason")
        catalogue = safi_data_viewer.inspect_data(path)
        assert any(item["key"] == "events" for item in catalogue)
        result, meta = store.load(step, "synthetic", out=folder,
                                 extra_upstream={"particle_master": "synthetic-master"})
        with result:
            for key, expected in arrays.items():
                assert result[key].shape == expected.shape, (step, key)
                assert np.array_equal(result[key], expected), (step, key)
        assert meta["artifact_type"] == step
    first = dict(cfg.DEFAULTS)
    second = dict(first, sigma_max=123)
    assert cfg.fingerprint("step3a", cfg=first) == cfg.fingerprint("step3a", cfg=second)
    assert cfg.fingerprint("step3", cfg=first) != cfg.fingerprint("step3", cfg=second)
    print("All 10 current stage MAT contracts, exact shapes/strings/structs and 3A filter independence passed")

# Uncompressed since 2026-10-22, every numeric array with its CRC-32 and the
# layout with its own: a damaged byte is refused, not read as a number
import json  # noqa: E402
import struct  # noqa: E402
import zlib  # noqa: E402
from scipy.io import savemat  # noqa: E402
import safi_mat  # noqa: E402

with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "checked.mat")
    events = np.array([[1.5, 2.25, 12345.678]])
    safi_mat.save(path, events=events, text=np.array("Cy5"), flag=np.array(True))
    raw = open(path, "rb").read()
    offset, kinds = 128, set()
    while offset + 8 <= len(raw):
        kind, size = struct.unpack_from("<II", raw, offset)
        kinds.add(kind)
        offset += 8 + (size if kind == 15 else ((size + 7) // 8) * 8)
    assert kinds == {14}, f"expected only uncompressed miMATRIX elements, got {kinds}"
    with safi_mat.load(path) as data:
        assert data.layout["events"]["crc32"] == zlib.crc32(events.tobytes())
        assert "crc32" not in data.layout["text"]          # held by the layout

    def damaged(position):
        payload = bytearray(raw)
        payload[position] ^= 1
        with open(path, "wb") as stream:
            stream.write(payload)

    damaged(raw.find(np.float64(12345.678).tobytes()))
    with safi_mat.load(path) as data:
        assert str(data["text"]) == "Cy5" and bool(data["flag"])
        try:
            data["events"]
        except ValueError as exc:
            assert "CRC-32" in str(exc), exc
        else:
            raise AssertionError("a damaged array was read as numbers")
    # "1" -> "0" in a shape: the layout still parses, and is still refused
    damaged(raw.find(b'"shape": [1, 3]') + len(b'"shape": ['))
    try:
        safi_mat.load(path)
    except ValueError as exc:
        assert "布局校验失败" in str(exc), exc
    else:
        raise AssertionError("a damaged layout was read")

    old = os.path.join(folder, "old.mat")
    savemat(old, {"events": events, "SAFI_layout_json": json.dumps(
        {"events": {"name": "events", "shape": [1, 3], "dtype": "<f8"}})},
        do_compression=True)
    with safi_mat.load(old) as data:
        assert np.array_equal(data["events"], events)
    print("Uncompressed MAT with CRC-32: damaged arrays and layouts refused, "
          "older compressed files still read")

# 2026-10-29 (D-038): 10-28's pd-rz50 fitted 14.05 M candidates, 2.36 GB of
# events_fitted, and 2a refused to save it after 3 h 50 min -- no MAT v5
# variable may reach 2 GB. Such an array now goes in by rows, in parts below
# the limit. Checked with a 4 kB limit, so this needs kilobytes, not gigabytes.
from scipy.io import whosmat  # noqa: E402

with tempfile.TemporaryDirectory() as folder:
    limit, safi_mat.PART_BYTES = safi_mat.PART_BYTES, 4096
    try:
        path = os.path.join(folder, "parts.mat")
        big = np.arange(1000 * 21, dtype=float).reshape(1000, 21) + 0.5     # 168 kB
        flags = np.arange(10000) % 3 == 0                                     # 1-D, 10 kB
        small = np.ones((2, 3))
        safi_mat.save(path, events_fitted=big, filter_pass=flags, small=small)
        stored = {name: shape for name, shape, _kind in whosmat(path)}
        with safi_mat.load(path) as data:
            parts = data.layout["events_fitted"]["parts"]
            assert data.files == ["events_fitted", "filter_pass", "small"], data.files
            assert len(parts) > 1 and all(p in stored for p in parts)
            assert "events_fitted" not in stored and "filter_pass" not in stored
            assert all(np.prod(stored[p]) * 8 < 4096 for p in parts)
            restored = data["events_fitted"]
            assert restored.dtype == big.dtype and np.array_equal(restored, big)
            assert data["filter_pass"].shape == (10000,)
            assert np.array_equal(data["filter_pass"], flags)
            assert np.array_equal(data["small"], small)
        catalogue = {item["key"]: item for item in safi_data_viewer.inspect_data(path)}
        assert catalogue["events_fitted"]["shape"] == (1000, 21), catalogue["events_fitted"]

        raw = open(path, "rb").read()
        payload = bytearray(raw)
        payload[raw.find(np.float64(big[500, 3]).tobytes())] ^= 1
        open(path, "wb").write(payload)
        with safi_mat.load(path) as data:
            try:
                data["events_fitted"]
            except ValueError as exc:
                assert "CRC-32" in str(exc), exc
            else:
                raise AssertionError("a damaged part was read as numbers")

        try:
            safi_mat.save(path, labels=np.array(["x" * 2000] * 3))
        except ValueError as exc:
            assert "不能按行分块" in str(exc), exc
        else:
            raise AssertionError("an oversized text array was written")
    finally:
        safi_mat.PART_BYTES = limit
    print("Arrays over the MAT v5 limit stored in row parts: read back exactly, "
          "a damaged part refused, the viewer shows the whole array")
