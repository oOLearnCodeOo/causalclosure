#!/usr/bin/env python3
"""Remove internal plot titles from the 28 appendix curve figures.

Inputs: the figure PDFs as of paper-repo commit 94ff3af (before camera-ready
editing), read with `git show`. The figures' plotted data are not recomputed.

Each figure's two title lines ("ER=... | MAIN/TOPK ... | dSHD ...",
"mean +- std over m", or the barrier_A variant) are separate 12-pt text objects
in the page content stream. This script:
  1. deletes exactly those text objects (ticks, legend and data labels stay);
  2. trims the now-empty band at the top of the page, keeping a 3-pt margin
     above the highest remaining mark;
  3. converts all text to outlines with ghostscript, so no Type 3 fonts remain.

Usage (from nips2026_final/):  python3 figure_src/detitle_appendix_curves.py
Requires: git, pikepdf, numpy, Pillow, poppler-utils (pdftoppm), ghostscript.
"""
import os
import subprocess
import tempfile

import numpy as np
import pikepdf
from PIL import Image

COMMIT = "94ff3af"
FILES = (
    [f"images/plots_benchmark_{kind}/mean_std/ER{er}_{v}_shd_directed_edgewise_mean_std.pdf"
     for kind in ("linear", "nonlinear") for er in (2, 4, 5, 6, 7, 8) for v in ("main", "topk")]
    + [f"images/linear_order/by_er_across_d_mean_std/ER{er}_barrierA_main_shd_directed_edgewise_across_d.pdf"
       for er in (4, 5, 7, 8)]
)
DPI = 300
MARGIN_PT = 3.0


def is_title(block):
    size, text = None, ""
    for operands, op in block:
        if str(op) == "Tf":
            size = float(operands[1])
        if str(op) in ("TJ", "Tj"):
            for x in (operands[0] if str(op) == "TJ" else operands):
                if isinstance(x, (pikepdf.String, bytes, str)):
                    text += str(x)
    t = text.strip()
    return size is not None and abs(size - 12) < 0.01 and (
        t.startswith("ER=") or t.startswith("MAIN (") or ("mean" in t and "std" in t))


def first_dark_row_pt(pdf_path, tmp):
    out = os.path.join(tmp, "render")
    subprocess.run(["pdftoppm", "-r", str(DPI), "-gray", "-png", "-singlefile", pdf_path, out], check=True)
    g = np.asarray(Image.open(out + ".png").convert("L"))
    return int(np.argmax((g < 230).any(axis=1))) * 72.0 / DPI


def process(rel, tmp):
    src = os.path.join(tmp, "orig.pdf")
    with open(src, "wb") as fh:
        fh.write(subprocess.run(["git", "show", f"{COMMIT}:nips2026_final/{rel}"],
                                capture_output=True, check=True).stdout)
    pdf = pikepdf.open(src)
    page = pdf.pages[0]
    keep, block, in_text, removed = [], [], False, 0
    for operands, op in pikepdf.parse_content_stream(page):
        if str(op) == "BT":
            in_text, block = True, [(operands, op)]
            continue
        if in_text:
            block.append((operands, op))
            if str(op) == "ET":
                in_text = False
                if is_title(block):
                    removed += 1
                else:
                    keep.extend(block)
            continue
        keep.append((operands, op))
    assert 1 <= removed <= 2, (rel, removed)
    page.Contents = pdf.make_stream(pikepdf.unparse_content_stream(keep))
    notitle = os.path.join(tmp, "notitle.pdf")
    pdf.save(notitle)
    crop = max(0.0, first_dark_row_pt(notitle, tmp) - MARGIN_PT)
    with pikepdf.open(notitle) as p2:
        pg = p2.pages[0]
        x0, y0, x1, y1 = [float(v) for v in pg.MediaBox]
        box = pikepdf.Array([x0, y0, x1, y1 - crop])
        pg.MediaBox = box
        pg.CropBox = box
        cropped = os.path.join(tmp, "cropped.pdf")
        p2.save(cropped)
    subprocess.run(["gs", "-q", "-o", rel, "-dNoOutputFonts", "-sDEVICE=pdfwrite", cropped], check=True)
    print(f"{rel}: removed {removed} title line(s), trimmed {crop:.2f}pt")


if __name__ == "__main__":
    for rel in FILES:
        with tempfile.TemporaryDirectory() as tmp:
            process(rel, tmp)
