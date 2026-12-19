"""Every pipeline figure declares its step and dataset/aggregate scope."""
from __future__ import annotations

import os
import sys

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def source(name):
    with open(os.path.join(CODE, name), encoding="utf-8") as handle:
        return handle.read()


required = {
    "step1_survey.py": [
        'store.figure_dir("step1", OUT, name)',
        'store.figure_dir("step1", OUT)'],
    "step2_threshold.py": ['store.figure_dir("step2", OUT)'],
    "step3_events.py": ['store.figure_dir("step3", OUT, name)',
                         'store.figure_dir("step3b", OUT, ds)'],
    "step4_kinetics.py": ['store.figure_dir("step4", OUT)'],
    "step5_paired.py": ['store.figure_dir("step5", OUT)'],
    "step6_montage.py": ['store.figure_dir("step6", OUT, ds)'],
    "step7_autocorr.py": ['store.figure_dir("step7", OUT)'],
    "step8_concentration.py": ['store.figure_dir("step8", out)'],
    # compare_drift.py is deliberately NOT in this table. It is a diagnostic
    # report written where --output says, not a pipeline product: since stage
    # 1 and 2 products moved into the dataset's image folder, routing it
    # through store.result_dir would send its report there too and ignore the
    # folder the caller named. The rule it must follow is asserted below.
}

checks = []
for filename, needles in required.items():
    text = source(filename)
    for needle in needles:
        checks.append((f"{filename} routes figures through {needle}",
                       needle in text))

for filename in required:
    text = source(filename)
    checks.append((f"{filename} no longer writes figures to bare output root",
                   'os.path.join(OUT, "' not in text
                   and 'os.path.join(out, "langmuir_' not in text))

_drift = source("compare_drift.py")
checks.append(("compare_drift.py 写到 --output 指定的目录，不经 store 改道",
               'result_stem = os.path.join(out, name)' in _drift
               and 'safi_store.result_dir(' not in _drift))

# Stage 1 and 2 resolve to the dataset's image folder; later stages do not,
# because they are not per-dataset (step 5 pairs two, step 8 fits across
# concentrations) and no single image folder could hold them.
sys.path.insert(0, CODE)
import safi_store as _store  # noqa: E402
checks.append(("1/2 阶段走图像文件夹，3 及以后仍在输出根",
               _store.IMAGE_FOLDER_STEPS == {"step1", "step3a", "step3b",
                                             "step3"}))
checks.append(("数据集解析不出实体路径时退回输出根，不写到父目录",
               _store.image_folder("不存在的数据集名") == ""))

bad = sum(not ok for _, ok in checks)
for name, ok in checks:
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
print(f"\n{len(checks)-bad}/{len(checks)} passed")
sys.exit(1 if bad else 0)
