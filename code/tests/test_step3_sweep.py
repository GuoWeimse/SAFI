"""Paired, never-Cartesian Step 3 numeric sequence checks."""
import os
import sys


CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

from safi_step3_sweep import build_plan, parse_values


def check(label, condition):
    if not condition:
        raise AssertionError(label)
    print("  ok  " + label)


check("English comma floats", parse_values("k", "4, 5") == (4.0, 5.0))
check("Chinese comma floats", parse_values("sigma_min", "100，120") == (100.0, 120.0))
check("infinity keeps filter semantics",
      parse_values("int_max", "inf, 5000") == (float("inf"), 5000.0))
check("integer fields remain integers",
      parse_values("mask_sz", "7,9", integer=True) == (7, 9))

plan = build_plan(
    {"k": "4,5", "sigma_min": "100,120", "ring_min": "0.3"},
    {"A": "4.5,5.5", "B": ""},
)
check("paired fields make two runs", len(plan) == 2)
check("first values pair by position",
      plan[0]["fields"] == {"k": 4.0, "sigma_min": 100.0, "ring_min": 0.3})
check("scalars repeat", plan[1]["fields"]["ring_min"] == 0.3)
check("dataset thresholds pair by position",
      plan[1]["dataset_thresholds"] == {"A": 5.5, "B": None})

for label, args in (
        ("empty list element is rejected", ("k", "4,,5", False)),
        ("fractional integer is rejected", ("mask_sz", "7,8.5", True)),
        ("nonfinite k is rejected", ("k", "4,inf", False))):
    try:
        parse_values(args[0], args[1], integer=args[2])
    except ValueError:
        pass
    else:
        raise AssertionError(label)
    print("  ok  " + label)

try:
    build_plan({"k": "4,5", "sigma_min": "100,120,140"}, {})
except ValueError as exc:
    text = str(exc)
    check("length error names both fields and lengths",
          "k" in text and "2" in text and "sigma_min" in text and "3" in text)
else:
    raise AssertionError("mismatched lengths are rejected")

# the panel passes the name its page shows; the rules still go by key (D-042)
for label, args, kwargs, want in (
        ("an empty box says it is empty", ("k", ""), {},
         "k 是空的，请填一个数字"),
        ("a panel name replaces the key, rules still by key", ("k", "4,0"),
         {"name": "「检测 · 阈值 k」（k）"},
         "「检测 · 阈值 k」（k）的每个值都必须是大于 0 的有限数")):
    try:
        parse_values(*args, **kwargs)
    except ValueError as exc:
        check(label, str(exc) == want)
    else:
        raise AssertionError(label)

try:
    build_plan({"k": "4,5", "sigma_min": "100,120,140"}, {},
               names={"k": "「检测 · 阈值 k」（k）"})
except ValueError as exc:
    check("length error uses the names it is given",
          "「检测 · 阈值 k」（k）=2" in str(exc) and "sigma_min=3" in str(exc))
else:
    raise AssertionError("mismatched lengths are rejected under names too")

print("\n15/15 passed")
