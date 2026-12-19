"""The detector must use the same nested-dataset resolver as every other step."""
import os
import sys

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
os.chdir(CODE)

import safi_run as run  # noqa: E402


seen = []


class ReachedOpen(Exception):
    pass


old_open = run.sio.open_source
try:
    run.store.dataset_path = lambda name: os.path.join("nested", name, "frames")

    def stop_at_open(path):
        seen.append(path)
        raise ReachedOpen

    run.sio.open_source = stop_at_open
    try:
        run.run("100nM", 7, 200, 1200, n_workers=1, quiet=True)
    except ReachedOpen:
        pass
finally:
    run.sio.open_source = old_open

ok = seen == [os.path.join("nested", "100nM", "frames")]
print("  " + ("ok  " if ok else "FAIL")
      + " step3 检测核心服从 dataset_paths 映射"
      + ("" if ok else f"  got {seen}"))
sys.exit(0 if ok else 1)
