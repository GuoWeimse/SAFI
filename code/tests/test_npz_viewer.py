"""NPZ viewer core: header-only catalogue and bounded previews."""
import json
import os
import sys
import tempfile
import csv
import time
import tkinter as tk

import numpy as np
import openpyxl


CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import safi_data_viewer as viewer


checks = []


def check(name, ok):
    checks.append((name, bool(ok)))


with tempfile.TemporaryDirectory() as td:
    path = os.path.join(td, "sample.npz")
    events = np.arange(500 * 4, dtype=np.float64).reshape(500, 4)
    np.savez_compressed(
        path,
        scalar=np.array(7),
        vector=np.arange(10, dtype=np.int16),
        events=events,
        columns=np.array(["frame", "x_nm", "y_nm", "intensity"]),
        image=np.arange(40 * 30, dtype=np.float32).reshape(40, 30),
        volume=np.arange(3 * 4 * 5, dtype=np.uint8).reshape(3, 4, 5),
        unicode=np.array("荧光"),
        _meta_json=np.array(json.dumps({"step": 3, "dataset": "100nM"})),
        objects=np.array([{"unsafe": True}], dtype=object),
    )

    real_load = np.load
    np.load = lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("catalogue loaded an array body"))
    try:
        items = viewer.inspect_data(path)
    finally:
        np.load = real_load
    by_key = {item["key"]: item for item in items}
    check("header-only catalogue",
          {"events", "image", "objects"}.issubset(by_key))
    check("shape and dtype",
          by_key["events"]["shape"] == (500, 4)
          and by_key["events"]["dtype"] == np.dtype("float64"))

    preview = viewer.preview_array(path, "events", max_rows=200, max_cols=3)
    check("bounded preview", preview["values"].shape == (200, 3)
          and preview["truncated_rows"] and preview["truncated_cols"])
    check("event columns",
          preview["columns"] == ["frame", "x_nm", "y_nm"])
    check("preview values exact",
          np.array_equal(preview["values"], events[:200, :3]))

    scalar = viewer.preview_array(path, "scalar")
    check("scalar preview", scalar["kind"] == "scalar"
          and scalar["values"].item() == 7)
    meta = viewer.preview_array(path, "_meta_json")
    check("JSON preview", meta["kind"] == "text"
          and '"dataset": "100nM"' in meta["message"])
    obj = viewer.preview_array(path, "objects")
    check("object remains blocked", "对象数组" in obj["message"])

    check("Excel row boundary",
          viewer.export_format((1_048_577, 2), 16) == "csv")
    check("Excel column boundary",
          viewer.export_format((2, 16_385), 16) == "csv")
    check("small table", viewer.export_format((20, 4), 640) == "xlsx")

    csv_path = viewer.export_array(
        path, "events", os.path.join(td, "events.csv"))
    with open(csv_path, newline="", encoding="utf-8-sig") as fh:
        csv_rows = list(csv.reader(fh))
    check("CSV headers and rows",
          csv_rows[0][:4] == ["frame", "x_nm", "y_nm", "intensity"]
          and len(csv_rows) == 501)

    xlsx_path = viewer.export_array(
        path, "events", os.path.join(td, "events.xlsx"))
    book = openpyxl.load_workbook(xlsx_path, read_only=True)
    check("XLSX headers",
          [cell.value for cell in next(book.active.rows)][:4]
          == ["frame", "x_nm", "y_nm", "intensity"])
    book.close()

    root = tk.Tk()
    root.withdraw()
    window = viewer.MatViewer(root, path)
    deadline = time.time() + 3
    while not window.catalogue_ready and time.time() < deadline:
        root.update()
        time.sleep(.01)
    check("viewer catalogue shown", window.catalogue_ready
          and len(window.array_tree.get_children()) >= 8)
    check("viewer controls",
          tuple(window.preview_mode["values"]) == ("表格", "图像")
          and str(window.export_button["state"]) == "normal")
    window.array_tree.selection_set("_meta_json")
    window.preview_mode.set("表格")
    window._select()
    deadline = time.time() + 3
    while (getattr(window, "text_view", None) is None
           or '"dataset": "100nM"' not in window.text_view.get("1.0", "end")):
        if time.time() >= deadline:
            break
        root.update()
        time.sleep(.01)
    check("metadata uses readable text view",
          getattr(window, "text_view", None) is not None
          and '"dataset": "100nM"' in window.text_view.get("1.0", "end"))
    window.array_tree.selection_set("image")
    window.preview_mode.set("图像")
    window._select()
    deadline = time.time() + 5
    while window._canvas is None and time.time() < deadline:
        root.update()
        time.sleep(.01)
    check("small 2D array image preview", window._canvas is not None)
    window.destroy()
    root.update()
    root.destroy()

    bad = os.path.join(td, "bad.npz")
    with open(bad, "wb") as fh:
        fh.write(b"not a zip")
    try:
        viewer.inspect_data(bad)
    except ValueError as exc:
        check("corrupt NPZ is readable", "不是有效的 MAT / 历史 NPZ" in str(exc))
    else:
        check("corrupt NPZ is readable", False)


failed = 0
for name, ok in checks:
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    failed += not ok
print(f"\n{len(checks) - failed}/{len(checks)} passed")
raise SystemExit(1 if failed else 0)
