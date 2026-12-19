"""Copy the open-source part of SAFI into a folder, for the public repository (D-076).

    python packaging/export_public.py OUT [--ref COMMIT]

The operator asked (2026-12-19) to open-source SAFI and chose a separate, clean
public repository under GPL-3.0 that leaves out what is not SAFI's own or not
for publication; this private repository stays as it is. This script is that
choice, so the public copy can be made again after each change:

* the files git tracks -- at ``--ref`` (a commit), or as they are in the
  working tree when no ref is given;
* without the group's iQPALM MATLAB programs and their manual (matlab/,
  matlab_fast/), the tutorial video frames and transcripts (notes/), and the
  internal records (STATUS, DECISIONS, PROJECT, ROADMAP, AGENTS, docs/, the
  research idea, verification/ except the quick-start guide);
* without files of this computer: an old panel-settings backup, the
  developer's example config, an early design note, a diagnostic image of
  real data, and every PDF but the usage report;
* README.md replaced by packaging/public/README.md.

OUT must be empty or not exist, or be the public repository's own working
copy (it has a .git folder): then every file but .git is replaced, so a file
SAFI no longer has is removed there too.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

#: left out of the public copy (regular expressions on the tracked path)
EXCLUDE = (
    r"^(matlab|matlab_fast|notes|docs)/",
    r"^verification/(?!v4_0/SAFI_V4\.0_使用说明\.md$)",
    r"^(STATUS|DECISIONS|AGENTS|PROJECT|ROADMAP)\.md$",
    r"^Research-Idea",
    r"^(?!软件使用报告\.pdf$).*\.pdf$",
    r"^code/(tile_std_diagnostic_Rubps\.png|safi_gui_settings\.backup_\d+\.json|Pd\.json"
    r"|VERSION_codex\.md)$",
    r"^packaging/public/",
)
PUBLIC_README = os.path.join(PROJECT, "packaging", "public", "README.md")


def tracked(ref=None):
    """The paths git tracks, at ``ref`` or in the index."""
    cmd = (["git", "-C", PROJECT, "ls-tree", "-r", "-z", "--name-only", ref] if ref
           else ["git", "-C", PROJECT, "ls-files", "-z"])
    out = subprocess.run(cmd, check=True, capture_output=True).stdout
    return [p for p in out.decode("utf-8").split("\0") if p]


def public_paths(paths):
    return [p for p in paths if not any(re.search(rule, p) for rule in EXCLUDE)]


def content(path, ref=None):
    if ref:
        return subprocess.run(["git", "-C", PROJECT, "show", f"{ref}:{path}"],
                              check=True, capture_output=True).stdout
    with open(os.path.join(PROJECT, path), "rb") as fh:
        return fh.read()


def clear(out):
    """Empty OUT, keeping a public repository's .git."""
    if not os.path.isdir(out):
        os.makedirs(out)
        return
    names = os.listdir(out)
    if names and ".git" not in names:
        raise SystemExit(f"{out} 不是空文件夹，也不是公开仓库的副本")
    for name in names:
        if name == ".git":
            continue
        path = os.path.join(out, name)
        if os.path.isdir(path):
            shutil.rmtree(path)
        else:
            os.remove(path)


def export(out, ref=None):
    paths = public_paths(tracked(ref))
    missing = [p for p in paths if not ref and not os.path.isfile(os.path.join(PROJECT, p))]
    if missing:
        raise SystemExit("工作区缺少这些受跟踪的文件：" + "、".join(missing[:5]))
    clear(out)
    for path in paths:
        target = os.path.join(out, *path.split("/"))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        data = (open(PUBLIC_README, "rb").read() if path == "README.md"
                else content(path, ref))
        with open(target, "wb") as fh:
            fh.write(data)
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out")
    parser.add_argument("--ref", default=None, help="导出这个提交（默认：工作区）")
    args = parser.parse_args(argv)
    paths = export(os.path.abspath(args.out), args.ref)
    print(f"{len(paths)} 个文件 → {os.path.abspath(args.out)}")


if __name__ == "__main__":
    sys.exit(main())
