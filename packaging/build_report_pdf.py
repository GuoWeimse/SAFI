"""软件使用报告.md -> 软件使用报告.pdf, the full report the panel opens (D-075).

    python packaging/build_report_pdf.py [--out PATH]

The operator asked (2026-12-19) for the full report as a PDF: a Markdown file
opens as plain text, or not at all, on a colleague's computer. The quick-start
guide's 「打开完整说明」 opens this PDF, and build_windows.ps1 runs this script
and puts the PDF beside SAFI.exe.

Markdown -> HTML with python-markdown (tables, fenced code, a table of
contents), then headless Chrome or Edge prints it to A4. Two adjustments:

* The report nests lists two spaces deep (one per level, as most editors
  show them); python-markdown nests only at four. Each list item's indent is
  doubled before conversion, so sub-points stay sub-points.
* An indented line starting with ">" inside a list is a greater-than sign
  continuing the item, not a block quote; it is escaped.
* The fonts are pinned to families headless Chrome resolves on Windows
  (DengXian / Microsoft YaHei, Consolas): left to itself it falls back to
  NSimSun for everything (notes/build_tutorial.py found the same).
"""
from __future__ import annotations

import argparse
import html
import os
import re
import shutil
import subprocess
import sys
import tempfile

import markdown

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE = os.path.join(PROJECT, "软件使用报告.md")
TARGET = os.path.join(PROJECT, "软件使用报告.pdf")

BROWSERS = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
)

STYLE = """
@page { size: A4; margin: 18mm 16mm 18mm 16mm; }
html { font-family: "DengXian", "Microsoft YaHei", sans-serif; font-size: 10.5pt;
       line-height: 1.55; color: #1d2433; }
body { margin: 0; }
h1 { font-size: 21pt; margin: 0 0 4mm; color: #14213d; }
h2 { font-size: 15pt; margin: 9mm 0 3mm; padding-bottom: 1.5mm;
     border-bottom: 1.5px solid #4472c4; color: #14213d; break-after: avoid; }
h3 { font-size: 12.5pt; margin: 6mm 0 2mm; color: #1f3864; break-after: avoid; }
h4 { font-size: 11pt; margin: 4mm 0 1.5mm; break-after: avoid; }
p { margin: 1.6mm 0; }
ul, ol { margin: 1.2mm 0 1.6mm; padding-left: 6mm; }
li { margin: 0.6mm 0; }
code { font-family: Consolas, "Courier New", monospace; font-size: 9pt;
       background: #f1f3f7; padding: 0 1mm; border-radius: 2px; }
pre { background: #f6f8fa; border: 1px solid #e1e4ea; border-radius: 3px;
      padding: 2.5mm 3mm; font-size: 8.8pt; line-height: 1.4;
      white-space: pre-wrap; break-inside: avoid; }
pre code { background: none; padding: 0; }
table { border-collapse: collapse; width: 100%; margin: 2.5mm 0; font-size: 9.2pt;
        break-inside: auto; }
th, td { border: 1px solid #c9ced8; padding: 1.2mm 1.8mm; vertical-align: top;
         text-align: left; }
th { background: #eaf0fa; }
tr { break-inside: avoid; }
blockquote { margin: 2mm 0; padding: 1mm 3mm; border-left: 3px solid #4472c4;
             color: #3a4458; background: #f7f9fc; }
.cover { margin-bottom: 6mm; }
.cover .meta { color: #5a6478; font-size: 10pt; }
.toc { page-break-after: always; }
.toc ul { list-style: none; padding-left: 5mm; }
.toc > ul { padding-left: 0; }
.toc a { color: #1d2433; text-decoration: none; }
a { color: #2f5597; text-decoration: none; }
"""

_LIST_ITEM = re.compile(r"^( +)([-*+]|\d+[.)]) ")


def nest_lists(text):
    """Double each list item's leading indent (2 -> 4 per level), outside
    fenced code, so python-markdown nests what the editor shows nested."""
    out, fenced = [], False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        if not fenced:
            match = _LIST_ITEM.match(line)
            if match:
                line = " " * (2 * len(match.group(1))) + line[len(match.group(1)):]
            elif re.match(r"^ +> ", line):
                # an indented line that starts with ">" continues a list item
                # ("…的「像元」）> 影片记录\n  > 这里的填写值"): a greater-than,
                # not a quotation
                line = re.sub(r"^( +)> ", r"\1\\> ", line)
        out.append(line)
    return "\n".join(out) + "\n"


def version_line():
    sys.path.insert(0, os.path.join(PROJECT, "code"))
    try:
        import safi_version
        return f"SAFI {safi_version.DISPLAY_VERSION}"
    except Exception:                                   # noqa: BLE001
        return "SAFI"


def to_html(source):
    text = open(source, encoding="utf-8").read()
    title = next((line[2:].strip() for line in text.splitlines()
                  if line.startswith("# ")), "软件使用报告")
    # the title is drawn on the cover; the rest goes through markdown
    body_text = re.sub(r"^# .*\n", "", text, count=1, flags=re.M)
    md = markdown.Markdown(extensions=["tables", "fenced_code", "sane_lists", "toc"],
                           extension_configs={"toc": {"toc_depth": "2-3"}})
    body = md.convert(nest_lists(body_text))
    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>{STYLE}</style></head><body>
<div class="cover"><h1>{html.escape(title)}</h1>
<div class="meta">{html.escape(version_line())}</div></div>
<div class="toc"><h2>目录</h2>{md.toc}</div>
{body}
</body></html>"""


def find_browser():
    for path in BROWSERS:
        if os.path.isfile(path):
            return path
    found = shutil.which("chrome") or shutil.which("msedge")
    if found:
        return found
    raise SystemExit("找不到 Chrome 或 Edge，无法生成 PDF")


def build(source=SOURCE, target=TARGET):
    browser = find_browser()
    work = tempfile.mkdtemp(prefix="safi_report_pdf_")
    try:
        page = os.path.join(work, "report.html")
        with open(page, "w", encoding="utf-8") as fh:
            fh.write(to_html(source))
        pdf = os.path.join(work, "report.pdf")
        # its own profile: never touches the operator's browser profile
        subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        "--no-first-run", f"--user-data-dir={os.path.join(work, 'profile')}",
                        f"--print-to-pdf={pdf}", "file:///" + page.replace("\\", "/")],
                       check=True, capture_output=True, timeout=300)
        if not os.path.isfile(pdf) or os.path.getsize(pdf) < 10_000:
            raise SystemExit("浏览器没有写出 PDF")
        # the temp folder may be on another drive: copy beside the target,
        # then swap it in, so a half-written PDF never takes the old one's place
        partial = target + ".partial"
        shutil.copyfile(pdf, partial)
        os.replace(partial, target)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=TARGET)
    args = parser.parse_args(argv)
    path = build(SOURCE, args.out)
    print(f"{path}  {os.path.getsize(path):,} 字节")


if __name__ == "__main__":
    main()
