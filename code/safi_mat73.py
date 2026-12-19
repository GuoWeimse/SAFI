"""MATLAB v7.3 (HDF5) MAT files, laid out the way MATLAB R2022b writes them (D-038).

MAT v5 cannot hold a variable of 2 GB or more. When the MATLAB export has one
-- XYZ_all_combo for 10-28's pd-rz50 is about 2.5 GB -- it writes that file
as v7.3, which MATLAB's ``load`` reads like any other, so s1 / s3 need no
change to read it. Read back by ``read``, which returns what
``scipy.io.loadmat`` would for the same v5 file: 2-D arrays in MATLAB's
orientation and object arrays for cells.

The layout was taken from a file MATLAB R2022b saved with ``-v7.3``:

* a 512-byte user block: "MATLAB 7.3 MAT-file, ... HDF5 schema 1.00 ."
  padded to 116 bytes, 8 zero bytes, version 0x0200 and "IM";
* a matrix is a dataset with its dimensions reversed (the transpose, in C
  order) and a ``MATLAB_class`` attribute -- a fixed-length ASCII string
  exactly as long as the class name;
* an empty matrix stores its MATLAB size as uint64 with ``MATLAB_empty`` = 1;
* a cell is a dataset of object references, dimensions reversed, to datasets
  in ``/#refs#``, which also holds a "canonical empty" called ``a``;
* char is uint16 with ``MATLAB_int_decode`` = 2, logical uint8 with 1.

Covers what the export writes: numeric and logical arrays, cells of them
(nested too), and char. A struct is refused rather than written wrong.
"""
from __future__ import annotations

import time

import numpy as np

_CLASS = {np.dtype(t): name for t, name in (
    ("float64", "double"), ("float32", "single"), ("int8", "int8"),
    ("uint8", "uint8"), ("int16", "int16"), ("uint16", "uint16"),
    ("int32", "int32"), ("uint32", "uint32"), ("int64", "int64"),
    ("uint64", "uint64"))}
_DTYPE = {name: dtype for dtype, name in _CLASS.items()}
#: rows transposed per write, so a big matrix is not copied whole
_BLOCK_ROWS = 1 << 20


def _string_attr(obj, name, text):
    """A fixed-length, null-terminated ASCII attribute, as MATLAB writes MATLAB_class."""
    import h5py
    tid = h5py.h5t.C_S1.copy()
    tid.set_size(len(text))
    tid.set_strpad(h5py.h5t.STR_NULLTERM)
    space = h5py.h5s.create(h5py.h5s.SCALAR)
    attr = h5py.h5a.create(obj.id, name.encode("ascii"), tid, space)
    # written in its own type: converting from numpy's null-padded string to a
    # null-terminated one of the same length would drop the last letter
    attr.write(np.array(text.encode("ascii"), dtype=f"S{len(text)}"), mtype=tid)


def _ref_name(index):
    """b, c, ..., z, ba, bb, ...: the canonical empty keeps "a"."""
    letters = "abcdefghijklmnopqrstuvwxyz"
    index += 1
    out = ""
    while True:
        out = letters[index % 26] + out
        index //= 26
        if not index:
            return out


class _Writer:
    def __init__(self, f):
        self.f = f
        self.refs = None
        self.count = 0

    def ref_group(self):
        if self.refs is None:
            self.refs = self.f.create_group("#refs#")
            empty = self.refs.create_dataset("a", data=np.zeros(2, np.uint64))
            _string_attr(empty, "MATLAB_class", "canonical empty")
            empty.attrs.create("MATLAB_empty", np.uint8(1))
        return self.refs

    def value(self, parent, name, value, in_refs=False):
        if isinstance(value, dict):
            raise TypeError(f"MAT v7.3 写出不支持 struct：{name}")
        if isinstance(value, str):
            codes = np.array([[ord(ch) for ch in value]], np.uint16).reshape(1, -1)
            return self._array(parent, name, codes, "char", in_refs, decode=2)
        array = np.asarray(value)
        if array.dtype.hasobject:
            return self._cell(parent, name, array, in_refs)
        if array.dtype == np.bool_:
            return self._array(parent, name, array.astype(np.uint8), "logical", in_refs,
                               decode=1)
        if array.dtype not in _CLASS:
            raise TypeError(f"MAT v7.3 写出不支持 {array.dtype}：{name}")
        return self._array(parent, name, array, _CLASS[array.dtype], in_refs)

    def _array(self, parent, name, array, cls, in_refs, decode=None):
        matlab = array.reshape(1, -1) if array.ndim < 2 else array    # oned_as="row"
        if matlab.size == 0:
            dset = parent.create_dataset(name, data=np.array(matlab.shape, np.uint64))
            dset.attrs.create("MATLAB_empty", np.uint8(1))
        elif matlab.ndim == 2:
            dset = parent.create_dataset(name, shape=matlab.shape[::-1], dtype=matlab.dtype)
            for lo in range(0, matlab.shape[0], _BLOCK_ROWS):
                dset[:, lo:lo + _BLOCK_ROWS] = matlab[lo:lo + _BLOCK_ROWS].T
        else:
            dset = parent.create_dataset(name, data=np.ascontiguousarray(matlab.T))
        if in_refs:
            _string_attr(dset, "H5PATH", dset.name)
        _string_attr(dset, "MATLAB_class", cls)
        if decode is not None:
            dset.attrs.create("MATLAB_int_decode", np.int32(decode))
        return dset

    def _cell(self, parent, name, array, in_refs):
        import h5py
        matlab = array.reshape(1, -1) if array.ndim < 2 else array
        refs = self.ref_group()
        if matlab.size == 0:
            dset = parent.create_dataset(name, data=np.array(matlab.shape, np.uint64))
            dset.attrs.create("MATLAB_empty", np.uint8(1))
            _string_attr(dset, "MATLAB_class", "cell")
            return dset
        pointers = np.empty(matlab.shape[::-1], dtype=h5py.ref_dtype)
        for index in np.ndindex(matlab.shape):
            label = _ref_name(self.count)       # taken before a nested cell takes more
            self.count += 1
            element = self.value(refs, label, matlab[index], in_refs=True)
            pointers[index[::-1]] = element.ref
        dset = parent.create_dataset(name, data=pointers)
        if in_refs:
            _string_attr(dset, "H5PATH", dset.name)
        _string_attr(dset, "MATLAB_class", "cell")
        return dset


def write(path, mapping):
    """Write ``{name: value}`` to ``path`` as a MATLAB v7.3 MAT file."""
    import h5py
    with h5py.File(path, "w", userblock_size=512, libver="earliest") as f:
        writer = _Writer(f)
        for name, value in mapping.items():
            writer.value(f, name, value)
    text = ("MATLAB 7.3 MAT-file, Platform: PCWIN64, Created on: "
            + time.strftime("%a %b %d %H:%M:%S %Y") + " HDF5 schema 1.00 .")
    header = text.encode("ascii")[:116].ljust(116, b" ") + bytes(8) + b"\x00\x02IM"
    with open(path, "r+b") as stream:
        stream.write(header.ljust(512, b"\x00"))
    return path


def _attr_text(obj, name):
    value = obj.attrs.get(name)
    if value is None:
        return ""
    return value.decode("ascii") if isinstance(value, bytes) else str(value)


def _read(f, obj):
    import h5py
    if isinstance(obj, h5py.Group):
        raise NotImplementedError(f"MAT v7.3 读入暂不支持 struct：{obj.name}")
    cls = _attr_text(obj, "MATLAB_class")
    if int(obj.attrs.get("MATLAB_empty", 0)):
        dims = tuple(int(d) for d in np.ravel(obj[()]))
        if cls == "cell":
            return np.empty(dims, dtype=object)
        if cls == "char":
            return np.array([""])
        # logical comes back uint8, as scipy's loadmat returns it from v5
        return np.zeros(dims, dtype=np.uint8 if cls == "logical" else _DTYPE.get(cls, np.float64))
    data = obj[()]
    if cls == "cell":
        out = np.empty(data.shape[::-1], dtype=object)
        for index in np.ndindex(data.shape):
            out[index[::-1]] = _read(f, f[data[index]])
        return out
    matlab = data.T                     # back to MATLAB's dimensions
    if cls == "char":
        rows = ["".join(chr(c) for c in row) for row in np.atleast_2d(matlab)]
        return np.array(rows)
    return matlab


def read(path, variable_names=None):
    """``{name: value}`` for a v7.3 MAT file, as ``scipy.io.loadmat`` returns v5."""
    import h5py
    wanted = None if variable_names is None else set(variable_names)
    out = {}
    with h5py.File(path, "r") as f:
        for name in f:
            if name.startswith("#") or (wanted is not None and name not in wanted):
                continue
            out[name] = _read(f, f[name])
    return out
