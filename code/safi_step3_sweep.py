"""Expand comma-separated Step 3 GUI values into paired scalar runs."""
import math


STEP3_INT_KEYS = ("mask_sz", "start", "stop", "seg_row", "seg_col")
STEP3_FLOAT_KEYS = (
    "k", "th_abs", "sigma_min", "sigma_max", "err_min", "err_max",
    "int_min", "int_max", "ellip_max", "ring_min", "r2_min",
    "sgmxy_min", "sgmxy_max", "sm_flt", "sgmint_sgm", "sgmint_int",
)


def _about(name, text):
    """``name`` and what is wrong with it: "k 的…", but "「检测 · 阈值 k」（k）的…"."""
    return f"{name} {text}" if name[-1:].isascii() else name + text


def parse_values(key, raw, integer=False, name=None):
    """``name`` is how messages refer to the field (the panel passes
    「页 · 字段」（key））; the rules still go by ``key``."""
    name = name or key
    text = str(raw).replace("，", ",").strip()
    if not text:
        raise ValueError(_about(name, "是空的，请填一个数字"))
    parts = [part.strip() for part in text.split(",")]
    if any(not part for part in parts):
        raise ValueError(_about(name, "的多值格式错误"))
    try:
        values = tuple(float(part) for part in parts)
    except ValueError as exc:
        raise ValueError(_about(name, "的每个值都必须是数字")) from exc
    if key == "k" or key.endswith(" k"):
        if any(not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError(_about(name, "的每个值都必须是大于 0 的有限数"))
    if integer:
        if any(not math.isfinite(value) or not value.is_integer() for value in values):
            raise ValueError(_about(name, "的每个值都必须是整数"))
        return tuple(int(value) for value in values)
    return values


def build_plan(raw_fields, dataset_thresholds, names=None):
    """``names`` maps a key to how messages should name it; default the key."""
    names = names or {}
    parsed = {
        key: parse_values(key, raw, integer=key in STEP3_INT_KEYS,
                          name=names.get(key))
        for key, raw in raw_fields.items()
    }
    dataset_values = {
        name: (() if raw is None or not str(raw).strip()
               else parse_values(f"数据集 {name} k", raw))
        for name, raw in dataset_thresholds.items()
    }
    lengths = {key: len(values) for key, values in parsed.items() if len(values) > 1}
    lengths.update({f"数据集 {name} k": len(values)
                    for name, values in dataset_values.items() if len(values) > 1})
    run_count = max(lengths.values(), default=1)
    conflicting = {key: length for key, length in lengths.items() if length != run_count}
    if conflicting:
        shown = dict(lengths)
        raise ValueError("多值长度不一致：" + "，".join(
            f"{names.get(key, key)}={length}" for key, length in shown.items()))

    def at(values, index):
        return values[0] if len(values) == 1 else values[index]

    return [
        {
            "fields": {key: at(values, index) for key, values in parsed.items()},
            "dataset_thresholds": {
                name: None if not values else at(values, index)
                for name, values in dataset_values.items()
            },
        }
        for index in range(run_count)
    ]
