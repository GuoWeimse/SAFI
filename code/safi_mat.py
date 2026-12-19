"""MATLAB v5 storage with exact NumPy shapes recorded for Python consumers.

Arrays are native MATLAB variables; no pickle or disguised NPZ is used.
The layout describes scalar/vector/dtype distinctions MATLAB does not retain.

Written uncompressed since 2026-10-22 (operator's request): zlib took 80 s of
each 2c MATLAB folder on rz50 for files 30% smaller. Compression also
checked every variable as it was read -- Step 6B relies on that to refuse a
damaged product -- so each numeric array now carries its CRC-32 in the
layout, and the layout, which also holds the text members, carries its own.
Files written before then are compressed, without checksums, and read as
they always were.

MAT v5 keeps each variable's byte count in 32 bits and MATLAB reads it as
signed, so no variable may reach 2 GB. Since 2026-10-29 (D-038) an array
that would is stored by rows in parts of less than that -- ``<name>_SAFIpart0``,
``_SAFIpart1``, ... -- and the layout lists them; reading puts it back
together and checks the CRC-32 of the whole. Before, such a product was
refused when it was about to be written: 2a on 10-28's pd-rz50 (14.05 M
fits, 2.36 GB of events_fitted) stopped after 3 h 50 min with nothing saved.
``load_matlab`` reads a MAT file MATLAB or the MATLAB export wrote, v5 or the
HDF5-based v7.3 (``safi_mat73``) the export now uses for a variable that big.
"""
from __future__ import annotations

import json
import zlib

import numpy as np


# scipy.io is imported when a MAT file is first read or written, not with
# this module: it is half a second of the panel's start, which reads none
# (D-071). The functions are scipy's own, called the same way.
def loadmat(*args, **kwargs):
    from scipy.io import loadmat as _loadmat
    return _loadmat(*args, **kwargs)


def savemat(*args, **kwargs):
    from scipy.io import savemat as _savemat
    return _savemat(*args, **kwargs)


def whosmat(*args, **kwargs):
    from scipy.io import whosmat as _whosmat
    return _whosmat(*args, **kwargs)

#: shared with safi_matlab_export, so every MAT file SAFI writes agrees
COMPRESS = False
_RESERVED = ("SAFI_layout_json", "SAFI_layout_crc32")
#: a v5 variable must stay below this; bigger arrays go in by rows in parts
PART_BYTES = 2**31 - 65536


def _parts(array, limit):
    """Row slices of ``array``, each below ``limit`` bytes; None when a row alone is not."""
    row_bytes = array[:1].nbytes if len(array) else array.itemsize
    if array.ndim == 0 or row_bytes >= limit:
        return None
    step = max(1, (limit - 1) // row_bytes)
    return [array[i:i + step] for i in range(0, len(array), step)]


def _crc32(array):
    """CRC-32 of an array's bytes in C order: what was saved, as it reads back."""
    return zlib.crc32(np.ascontiguousarray(array).view(np.uint8))


def save(file, **arrays):
    payload, layout = {}, {}
    for key, value in arrays.items():
        array = np.asarray(value)
        name = "SAFI" + key if key.startswith("_") else key
        if name in payload or name in _RESERVED:
            raise ValueError(f"MAT 变量名冲突：{key}")
        layout[key] = {"name": name, "shape": array.shape, "dtype": array.dtype.str}
        if array.nbytes >= PART_BYTES:
            parts = (None if array.dtype.hasobject or array.dtype.kind in "US"
                     else _parts(array, PART_BYTES))
            if parts is None:
                raise ValueError(f"MAT v5 单变量接近或超过 2 GB，且不能按行分块：{key}")
            names = [f"{name}_SAFIpart{i}" for i in range(len(parts))]
            for part_name, part in zip(names, parts):
                if part_name in payload or part_name in arrays or len(part_name) > 63:
                    raise ValueError(f"MAT 变量名冲突或过长：{part_name}")
                payload[part_name] = part
            layout[key]["parts"] = names
            layout[key]["crc32"] = _crc32(array)
            continue
        payload[name] = array
        if not array.dtype.hasobject and array.dtype.kind not in "US":
            layout[key]["crc32"] = _crc32(array)
        if array.dtype.hasobject:
            if array.shape != () or not isinstance(array.item(), dict):
                raise ValueError(f"不支持的 MAT object 数组：{key}")
            encoded = json.dumps(array.item(), ensure_ascii=True,
                                 default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item())
            payload[name] = array.item()  # native MATLAB struct
            layout[key]["object_json"] = encoded
        if array.dtype.kind in "US":
            layout[key]["text"] = array.tolist()
    text = json.dumps(layout, ensure_ascii=True)
    payload["SAFI_layout_json"] = text
    payload["SAFI_layout_crc32"] = np.uint32(zlib.crc32(text.encode("utf-8")))
    savemat(file, payload, appendmat=False, do_compression=COMPRESS,
            oned_as="row")


class Archive:
    def __init__(self, path):
        self.path = path
        self.layout = {}
        header = loadmat(path, variable_names=list(_RESERVED))
        if "SAFI_layout_json" in header:
            text = str(header["SAFI_layout_json"].reshape(-1)[0])
            if "SAFI_layout_crc32" in header:
                expected = int(np.asarray(header["SAFI_layout_crc32"]).reshape(-1)[0])
                if zlib.crc32(text.encode("utf-8")) != expected:
                    raise ValueError(f"MAT 文件布局校验失败（CRC-32 不符），文件已损坏或被改动：{path}")
            self.layout = json.loads(text)
            self.files = list(self.layout)
        else:
            self.files = [name for name, _shape, _kind in whosmat(path)]

    def __contains__(self, key):
        return key in self.files

    def __iter__(self):
        return iter(self.files)

    def __getitem__(self, key):
        if key not in self.files:
            raise KeyError(key)
        spec = self.layout.get(key)
        name = spec["name"] if spec else key
        if spec and "object_json" in spec:
            return np.array(json.loads(spec["object_json"]), dtype=object)
        if spec and "text" in spec:
            return np.asarray(spec["text"], dtype=np.dtype(spec["dtype"])).reshape(spec["shape"])
        if spec and "parts" in spec:
            # filled in place: the whole array plus one part, not twice the whole
            value = np.empty(spec["shape"], dtype=np.dtype(spec["dtype"]))
            row = 0
            for part in spec["parts"]:
                piece = loadmat(self.path, variable_names=[part])[part]
                piece = np.asarray(piece, dtype=value.dtype).reshape((-1,) + value.shape[1:])
                value[row:row + len(piece)] = piece
                row += len(piece)
            if row != len(value) or _crc32(value) != spec["crc32"]:
                raise ValueError(f"MAT 变量 {key} 校验失败（CRC-32 不符），文件已损坏或被改动：{self.path}")
            return value
        value = loadmat(self.path, variable_names=[name])[name]
        if spec:
            value = np.asarray(value, dtype=np.dtype(spec["dtype"])).reshape(spec["shape"])
            if "crc32" in spec and _crc32(value) != spec["crc32"]:
                raise ValueError(f"MAT 变量 {key} 校验失败（CRC-32 不符），文件已损坏或被改动：{self.path}")
        return value

    def get(self, key, default=None):
        return self[key] if key in self else default

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()


def load(path, **_kwargs):
    if str(path).lower().endswith(".npz"):
        return np.load(path, allow_pickle=False)
    from scipy.io.matlab import MatReadError
    try:
        return Archive(path)
    except (MatReadError, EOFError, IndexError) as exc:
        raise ValueError(f"MAT 文件损坏或不完整：{path}") from exc


def is_v73(path):
    """True for a MATLAB v7.3 (HDF5) MAT file, by its header."""
    try:
        with open(path, "rb") as stream:
            return stream.read(19) == b"MATLAB 7.3 MAT-file"
    except OSError:
        return False


def load_matlab(path, variable_names=None, **kwargs):
    """``scipy.io.loadmat`` for a MAT file MATLAB or the MATLAB export wrote,
    v5 or v7.3: the same dict of 2-D arrays and object (cell) arrays."""
    if is_v73(path):
        import safi_mat73
        return safi_mat73.read(path, variable_names)
    return loadmat(path, variable_names=variable_names, **kwargs)
