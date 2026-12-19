"""MAT result browser, with read-only support for historical MAT / 历史 NPZ files."""
from __future__ import annotations

import csv
import json
import os
import queue
import tempfile
import threading
import tkinter as tk
import zipfile
from tkinter import filedialog, messagebox, ttk

import numpy as np
import safi_mat
from openpyxl import Workbook


PREVIEW_ROWS = 200
PREVIEW_COLS = 50
IMAGE_LIMIT = 64 << 20
XLSX_LIMIT = 128 << 20
_COLUMN_KEYS = {
    "events": "columns",
    "events_fitted": "columns",
    "per_particle": "per_particle_columns",
}


def _read_header(stream):
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version == (2, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ValueError(f"不支持的 NPY 版本：{version}")
    return tuple(shape), bool(fortran), np.dtype(dtype)


def inspect_data(path: str) -> list[dict]:
    """List array headers without loading any array payload."""
    if str(path).lower().endswith(".mat"):
        from scipy.io import whosmat
        kinds = {"double": "float64", "single": "float32", "logical": "bool", "char": "U1"}
        with safi_mat.load(path) as data:
            headers = {name: (shape, kind) for name, shape, kind in whosmat(path)}
            result = []
            for key in data.files:
                spec = data.layout.get(key)
                # an array stored in row parts (D-038): its first part has the kind
                stored = (spec["parts"][0] if "parts" in spec else spec["name"]) if spec else key
                shape, kind = headers[stored]
                shape = tuple(spec["shape"]) if spec else shape
                dtype = np.dtype(spec["dtype"] if spec else kinds.get(kind, kind if kind.startswith(("int", "uint")) else "O"))
                size = int(np.prod(shape)) * dtype.itemsize
                result.append(dict(key=key, shape=shape, dtype=dtype, fortran_order=True,
                                   size=size, compressed_size=size))
            return result
    try:
        with zipfile.ZipFile(path) as archive:
            result = []
            for member in archive.infolist():
                if not member.filename.endswith(".npy"):
                    continue
                with archive.open(member) as stream:
                    shape, fortran, dtype = _read_header(stream)
                result.append({
                    "key": member.filename[:-4],
                    "shape": shape,
                    "dtype": dtype,
                    "fortran_order": fortran,
                    "compressed_size": member.compress_size,
                    "size": member.file_size,
                })
            return result
    except (OSError, zipfile.BadZipFile, EOFError, ValueError) as exc:
        raise ValueError(f"不是有效的 MAT / 历史 NPZ 文件：{exc}") from exc


def _info(path, key):
    for item in inspect_data(path):
        if item["key"] == key:
            return item
    raise KeyError(f"MAT / 历史 NPZ 中没有数组：{key}")


def column_names(path: str, key: str, width: int) -> list[str]:
    companion = _COLUMN_KEYS.get(key)
    if companion:
        try:
            with safi_mat.load(path) as data:
                names = np.asarray(data[companion]).ravel()
            if len(names) == width:
                return [str(value) for value in names]
        except (KeyError, OSError, ValueError):
            pass
    return [f"列{i}" for i in range(width)]


def _discard(stream, count):
    while count:
        block = stream.read(min(count, 1 << 20))
        if not block:
            raise EOFError("数组正文提前结束")
        count -= len(block)


def _read_exact(stream, count):
    chunks = []
    left = count
    while left:
        block = stream.read(left)
        if not block:
            raise EOFError("数组正文提前结束")
        chunks.append(block)
        left -= len(block)
    return b"".join(chunks)


def _bounded_c_array(path, key, shape, dtype, rows, cols):
    """Read leading rows/columns while discarding wide row tails in chunks."""
    member = key + ".npy"
    row_width = int(np.prod(shape[1:], dtype=np.int64)) if len(shape) > 1 else 1
    take_rows = min(rows, shape[0])
    take_cols = min(cols, row_width)
    kept = np.empty((take_rows, take_cols), dtype=dtype)
    with zipfile.ZipFile(path) as archive, archive.open(member) as stream:
        got_shape, fortran, got_dtype = _read_header(stream)
        if got_shape != shape or fortran or got_dtype != dtype:
            raise ValueError("MAT / 历史 NPZ 数组头在读取期间发生变化")
        keep_bytes = take_cols * dtype.itemsize
        skip_bytes = (row_width - take_cols) * dtype.itemsize
        for row in range(take_rows):
            raw = _read_exact(stream, keep_bytes)
            kept[row] = np.frombuffer(raw, dtype=dtype, count=take_cols)
            _discard(stream, skip_bytes)
    return kept


def preview_array(path: str, key: str, max_rows: int = PREVIEW_ROWS,
                  max_cols: int = PREVIEW_COLS) -> dict:
    """Return a finite, display-ready preview of one MAT / 历史 NPZ member."""
    item = _info(path, key)
    shape, dtype = item["shape"], item["dtype"]
    base = {"kind": "table", "values": np.empty((0, 0)), "columns": [],
            "truncated_rows": False, "truncated_cols": False, "message": ""}
    if dtype.hasobject:
        base.update(kind="blocked", message="对象数组需明确完整载入；普通预览不会启用 pickle。")
        return base

    if shape == ():
        with safi_mat.load(path) as data:
            value = np.asarray(data[key])
        if key == "_meta_json":
            raw = str(value.item())
            try:
                raw = json.dumps(json.loads(raw), ensure_ascii=False, indent=2)
            except json.JSONDecodeError:
                raw += "\n（JSON 格式无效，以上为原始文本）"
            base.update(kind="text", values=value, message=raw)
        else:
            base.update(kind="scalar", values=value, columns=[key])
        return base

    if item["fortran_order"]:
        if item["size"] > IMAGE_LIMIT:
            base.update(kind="blocked", message="大型 Fortran 顺序数组不能安全有限预览。")
            return base
        with safi_mat.load(path) as data:
            values = np.asarray(data[key])
        flat = values.reshape(values.shape[0], -1)
        limited = flat[:max_rows, :max_cols].copy()
    else:
        limited = _bounded_c_array(path, key, shape, dtype, max_rows, max_cols)

    width = int(np.prod(shape[1:], dtype=np.int64)) if len(shape) > 1 else 1
    if len(shape) == 1:
        columns = ["值"]
    else:
        columns = column_names(path, key, shape[1])[:limited.shape[1]] \
            if len(shape) == 2 else [f"列{i}" for i in range(limited.shape[1])]
    base.update(values=limited, columns=columns,
                truncated_rows=shape[0] > limited.shape[0],
                truncated_cols=width > limited.shape[1],
                message=("高维数组按首维行、其余维度展平预览。"
                         if len(shape) > 2 else ""))
    return base


def export_format(shape: tuple[int, ...], size: int) -> str:
    rows = shape[0] if shape else 1
    cols = int(np.prod(shape[1:], dtype=np.int64)) if len(shape) > 1 else 1
    return ("csv" if rows > 1_048_576 or cols > 16_384
            or size > XLSX_LIMIT else "xlsx")


def _rows(path, key, item):
    shape, dtype = item["shape"], item["dtype"]
    if dtype.hasobject:
        raise ValueError("对象数组不能安全导出；未启用 pickle。")
    if shape == () or item["fortran_order"]:
        if item["size"] > XLSX_LIMIT:
            raise ValueError("大型 Fortran 顺序数组不能流式导出。")
        with safi_mat.load(path) as data:
            values = np.asarray(data[key])
        values = values.reshape(1, 1) if shape == () else values.reshape(shape[0], -1)
        yield from values
        return

    width = int(np.prod(shape[1:], dtype=np.int64)) if len(shape) > 1 else 1
    row_bytes = width * dtype.itemsize
    per_chunk = max(1, min(4096, (16 << 20) // max(1, row_bytes)))
    with zipfile.ZipFile(path) as archive, archive.open(key + ".npy") as stream:
        got_shape, fortran, got_dtype = _read_header(stream)
        if got_shape != shape or fortran or got_dtype != dtype:
            raise ValueError("MAT / 历史 NPZ 数组头在导出期间发生变化")
        for start in range(0, shape[0], per_chunk):
            count = min(per_chunk, shape[0] - start)
            raw = _read_exact(stream, count * row_bytes)
            block = np.frombuffer(raw, dtype=dtype).reshape(count, width)
            yield from block


def _plain(value):
    value = value.item() if isinstance(value, np.generic) else value
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def export_array(path: str, key: str, target: str) -> str:
    """Export one array without changing the source MAT / 历史 NPZ."""
    item = _info(path, key)
    shape = item["shape"]
    width = int(np.prod(shape[1:], dtype=np.int64)) if len(shape) > 1 else 1
    headers = column_names(path, key, width)
    requested = os.path.splitext(target)[1].lower()
    kind = "csv" if requested == ".csv" else export_format(shape, item["size"])
    target = os.path.abspath(os.path.splitext(target)[0] + "." + kind)
    folder = os.path.dirname(target)
    os.makedirs(folder, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".mat_export_", suffix=".tmp", dir=folder)
    os.close(fd)
    try:
        if kind == "csv":
            with open(temporary, "w", newline="", encoding="utf-8-sig") as fh:
                writer = csv.writer(fh)
                writer.writerow(headers)
                for row in _rows(path, key, item):
                    writer.writerow([_plain(value) for value in row])
        else:
            book = Workbook(write_only=True)
            sheet = book.create_sheet("Data")
            sheet.append(headers)
            for row in _rows(path, key, item):
                sheet.append([_plain(value) for value in row])
            book.save(temporary)
        os.replace(temporary, target)
        return target
    except Exception:
        if os.path.exists(temporary):
            os.remove(temporary)
        raise


def _size(value):
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.1f} {unit}"
        value /= 1024


class MatViewer(tk.Toplevel):
    """Read-only MAT / 历史 NPZ catalogue with finite table and image previews."""

    def __init__(self, parent, path: str):
        super().__init__(parent)
        self.path = os.path.abspath(path)
        self.title("查看 MAT / 历史 NPZ — " + os.path.basename(path))
        self.geometry("1100x650")
        self.minsize(820, 480)
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.catalogue_ready = False
        self._catalogue = {}
        self._queue = queue.Queue()
        self._request = 0
        self._poll_id = None
        self._canvas = None
        self._figure = None

        ttk.Label(self, text=self.path, anchor="w").pack(fill="x", padx=8, pady=6)
        panes = ttk.Panedwindow(self, orient="horizontal")
        panes.pack(fill="both", expand=True, padx=8)

        left = ttk.Frame(panes)
        right = ttk.Frame(panes)
        panes.add(left, weight=2)
        panes.add(right, weight=5)

        columns = ("shape", "dtype", "compressed", "size")
        self.array_tree = ttk.Treeview(left, columns=columns, show="tree headings")
        self.array_tree.heading("#0", text="数组")
        self.array_tree.column("#0", width=150, stretch=True)
        for name, title, width in (("shape", "形状", 105), ("dtype", "类型", 90),
                                   ("compressed", "压缩", 75), ("size", "原始", 75)):
            self.array_tree.heading(name, text=title)
            self.array_tree.column(name, width=width, stretch=False)
        sy = ttk.Scrollbar(left, orient="vertical", command=self.array_tree.yview)
        self.array_tree.configure(yscrollcommand=sy.set)
        sy.pack(side="right", fill="y")
        self.array_tree.pack(fill="both", expand=True)
        self.array_tree.bind("<<TreeviewSelect>>", self._select)

        tools = ttk.Frame(right)
        tools.pack(fill="x")
        ttk.Label(tools, text="预览方式").pack(side="left")
        self.preview_mode = ttk.Combobox(
            tools, state="readonly", width=8, values=("表格", "图像"))
        self.preview_mode.set("表格")
        self.preview_mode.pack(side="left", padx=6)
        self.preview_mode.bind("<<ComboboxSelected>>", self._select)
        self.preview_status = ttk.Label(tools, text="正在读取目录……", anchor="w")
        self.preview_status.pack(side="left", fill="x", expand=True, padx=6)

        self.preview_frame = ttk.Frame(right)
        self.preview_frame.pack(fill="both", expand=True, pady=(6, 0))
        self.table = ttk.Treeview(self.preview_frame, show="headings")
        ty = ttk.Scrollbar(self.preview_frame, orient="vertical", command=self.table.yview)
        tx = ttk.Scrollbar(self.preview_frame, orient="horizontal", command=self.table.xview)
        self.table_y = ty
        self.table_x = tx
        self.table.configure(yscrollcommand=ty.set, xscrollcommand=tx.set)
        ty.pack(side="right", fill="y")
        tx.pack(side="bottom", fill="x")
        self.table.pack(fill="both", expand=True)
        self.text_view = tk.Text(self.preview_frame, wrap="none", font=("Consolas", 10))

        buttons = ttk.Frame(self)
        buttons.pack(fill="x", padx=8, pady=8)
        self.export_button = ttk.Button(
            buttons, text="导出当前数组…", command=self._export, state="disabled")
        self.export_button.pack(side="left")
        ttk.Button(buttons, text="关闭", command=self._close).pack(side="right")

        self._start("catalogue", inspect_data, self.path)
        self._poll_id = self.after(50, self._poll)

    def _start(self, kind, function, *args):
        self._request += 1
        request = self._request

        def work():
            try:
                result = function(*args)
                self._queue.put((request, kind, result, None))
            except Exception as exc:
                self._queue.put((request, kind, None, exc))

        threading.Thread(target=work, daemon=True).start()

    def _poll(self):
        try:
            while True:
                request, kind, result, error = self._queue.get_nowait()
                if request != self._request:
                    continue
                if error:
                    self.preview_status.configure(text=str(error))
                    messagebox.showerror("MAT / 历史 NPZ 读取失败", str(error), parent=self)
                elif kind == "catalogue":
                    self._show_catalogue(result)
                elif kind == "preview":
                    self._show_preview(result)
                elif kind == "image":
                    self._show_image(result)
                elif kind == "export":
                    self.export_button.configure(state="normal")
                    self.preview_status.configure(text="已导出：" + result)
                    messagebox.showinfo("导出完成", result, parent=self)
        except queue.Empty:
            pass
        if self.winfo_exists():
            self._poll_id = self.after(50, self._poll)

    def _show_catalogue(self, items):
        self._catalogue = {item["key"]: item for item in items}
        for item in items:
            shape = "×".join(map(str, item["shape"])) if item["shape"] else "标量"
            self.array_tree.insert("", "end", iid=item["key"], text=item["key"],
                                   values=(shape, str(item["dtype"]),
                                           _size(item["compressed_size"]),
                                           _size(item["size"])))
        self.catalogue_ready = True
        self.preview_status.configure(text=f"{len(items)} 个数组")
        if items:
            first = items[0]["key"]
            self.array_tree.selection_set(first)
            self.array_tree.focus(first)
            self.export_button.configure(state="normal")
            self._select()

    def _selected_key(self):
        selected = self.array_tree.selection()
        return selected[0] if selected else None

    def _select(self, _event=None):
        key = self._selected_key()
        if not key:
            return
        self.preview_status.configure(text=f"正在读取 {key}……")
        if self.preview_mode.get() == "图像":
            item = self._catalogue[key]
            if len(item["shape"]) != 2 or not np.issubdtype(item["dtype"], np.number):
                self.preview_status.configure(text="图像预览只支持二维数值数组。")
                return
            if item["size"] > IMAGE_LIMIT:
                self.preview_status.configure(text="数组超过 64 MiB，只能使用表格有限预览。")
                return
            self._start("image", self._load_image, key)
        else:
            self._start("preview", preview_array, self.path, key)

    def _load_image(self, key):
        with safi_mat.load(self.path) as data:
            return key, np.asarray(data[key]).copy()

    def _hide_image(self):
        if self._canvas is not None:
            self._canvas.get_tk_widget().pack_forget()
        self.table.master.pack(fill="both", expand=True, pady=(6, 0))
        self.text_view.pack_forget()
        self.table_y.pack(side="right", fill="y")
        self.table_x.pack(side="bottom", fill="x")
        self.table.pack(fill="both", expand=True)

    def _show_preview(self, preview):
        self._hide_image()
        self.table.delete(*self.table.get_children())
        columns = preview["columns"]
        self.table.configure(columns=columns)
        for name in columns:
            self.table.heading(name, text=name)
            self.table.column(name, width=110, stretch=False, anchor="e")
        values = np.asarray(preview["values"])
        if preview["kind"] == "text":
            self.table.pack_forget()
            self.table_y.pack_forget()
            self.table_x.pack_forget()
            self.text_view.configure(state="normal")
            self.text_view.delete("1.0", "end")
            self.text_view.insert("1.0", preview["message"])
            self.text_view.configure(state="disabled")
            self.text_view.pack(fill="both", expand=True)
            self.preview_status.configure(text="文本内容（只读）")
            return
        if preview["kind"] == "blocked":
            self.preview_status.configure(text=preview["message"])
            return
        if values.ndim == 0:
            values = values.reshape(1, 1)
        for row in values:
            self.table.insert("", "end", values=[str(value) for value in np.ravel(row)])
        notes = [preview["message"]] if preview["message"] else []
        if preview["truncated_rows"]:
            notes.append("仅显示前 200 行")
        if preview["truncated_cols"]:
            notes.append("仅显示前 50 列")
        self.preview_status.configure(text="；".join(notes) or "完整预览")

    def _show_image(self, result):
        key, values = result
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        self.table.master.pack_forget()
        if self._canvas is not None:
            self._canvas.get_tk_widget().destroy()
        self._figure = Figure(figsize=(6, 5), dpi=100)
        axis = self._figure.add_subplot(111)
        image = axis.imshow(values, cmap="viridis", origin="upper")
        axis.set_title(key)
        self._figure.colorbar(image, ax=axis)
        self._figure.tight_layout()
        self._canvas = FigureCanvasTkAgg(self._figure, master=self.preview_frame.master)
        self._canvas.draw()
        self._canvas.get_tk_widget().pack(fill="both", expand=True, pady=(6, 0))
        self.preview_status.configure(text=f"图像 {values.shape[0]}×{values.shape[1]}")

    def _export(self):
        key = self._selected_key()
        if not key:
            return
        item = self._catalogue[key]
        kind = export_format(item["shape"], item["size"])
        target = filedialog.asksaveasfilename(
            parent=self, title="导出数组", initialfile=f"{key}.{kind}",
            defaultextension="." + kind,
            filetypes=[("Excel 工作簿", "*.xlsx"), ("CSV", "*.csv")])
        if target:
            self.export_button.configure(state="disabled")
            self.preview_status.configure(text="正在导出……")
            self._start("export", export_array, self.path, key, target)

    def _close(self):
        self._request += 1
        if self._poll_id is not None:
            try:
                self.after_cancel(self._poll_id)
            except tk.TclError:
                pass
        if self._figure is not None:
            self._figure.clear()
        self.destroy()


def open_viewer(parent, path: str) -> MatViewer:
    return MatViewer(parent, path)
