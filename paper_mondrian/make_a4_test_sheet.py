"""Generate a 2-page print-ready A4 test sheet (6 paintings per page, 80x80 mm each)."""

import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mondrian_codec import encode_message_mondrian

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(OUT_DIR, "a4_sheet_imgs")
os.makedirs(IMG_DIR, exist_ok=True)

TEST_CASES = [
    ("Empty", ""),
    ("Short ASCII", "Math"),
    ("Max ASCII", "Mathematics"),
    ("Repetitive", "AAAAAAAAA"),
    ("UTF-8 (4B)", "Olá!"),
    ("UTF-8 Symbol", "Olá! ★"),
    ("Benchmark 9B", "MathArts!"),
    ("Benchmark 11B", "Mondrian026"),
    ("Dense Std (98L)", "LhOLnd"),
    ("Dense Data (95L)", "M5B!o"),
    ("Random 8B", "7q#K9!z2"),
    ("Random 11B", "xP3@vL8*mQ1"),
]


def latex_escape(s: str) -> str:
    rep = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
        "★": r"$\star$",
    }
    return "".join(rep.get(ch, ch) for ch in s)


def main():
    img_entries = []
    for idx, (label, msg) in enumerate(TEST_CASES, start=1):
        canvas, _ = encode_message_mondrian(
            msg, size=1024, max_slope_deg=4.5, slope_mode="mixed", palette_mode="extended"
        )
        fname = f"case_{idx:02d}.png"
        canvas.save(os.path.join(IMG_DIR, fname))
        disp_msg = '""' if msg == "" else f'"{latex_escape(msg)}"'
        img_entries.append((idx, label, disp_msg, fname))

    tex_lines = [
        r"\documentclass[10pt,a4paper]{article}",
        r"\usepackage[a4paper,margin=12mm]{geometry}",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{graphicx}",
        r"\usepackage{amsmath,amssymb}",
        r"\pagestyle{empty}",
        r"\begin{document}",
        r"\centering",
    ]

    for page_idx in range(2):
        chunk = img_entries[page_idx * 6 : (page_idx + 1) * 6]
        tex_lines.append(
            rf"\textbf{{Mondrian Visual Codec --- A4 Print Test Sheet (Page {page_idx + 1}/2, 8-Color Extended Mixed Mode)}}\\[3mm]"
        )
        for row in range(3):
            pair = chunk[row * 2 : (row + 1) * 2]
            tex_lines.append(r"\begin{minipage}[t]{0.47\textwidth}\centering")
            for col_i, (idx, label, disp_msg, fname) in enumerate(pair):
                if col_i == 1:
                    tex_lines.append(r"\end{minipage}\hfill\begin{minipage}[t]{0.47\textwidth}\centering")
                tex_lines.append(rf"\includegraphics[width=70mm]{{a4_sheet_imgs/{fname}}}\\[1.5mm]")
                tex_lines.append(rf"\small \textbf{{\#{idx} ({label}):}} \texttt{{{disp_msg}}}")
            tex_lines.append(r"\end{minipage}")
            if row < 2:
                tex_lines.append(r"\\[3mm]")
        if page_idx == 0:
            tex_lines.append(r"\newpage")

    # Page 3: all 12 paintings in a 3x4 grid (48mm x 48mm each)
    tex_lines.append(r"\newpage")
    tex_lines.append(
        r"\textbf{Mondrian Visual Codec --- A4 Print Test Sheet (Page 3/3, All 12 Cases, 8-Color Extended Mixed Mode)}\\[3mm]"
    )
    for row in range(4):
        triple = img_entries[row * 3 : (row + 1) * 3]
        tex_lines.append(r"\begin{minipage}[t]{0.31\textwidth}\centering")
        for col_i, (idx, label, disp_msg, fname) in enumerate(triple):
            if col_i > 0:
                tex_lines.append(r"\end{minipage}\hfill\begin{minipage}[t]{0.31\textwidth}\centering")
            tex_lines.append(rf"\includegraphics[width=48mm]{{a4_sheet_imgs/{fname}}}\\[1mm]")
            tex_lines.append(rf"\footnotesize \textbf{{\#{idx}:}} \texttt{{{disp_msg}}}")
        tex_lines.append(r"\end{minipage}")
        if row < 3:
            tex_lines.append(r"\\[3mm]")

    tex_lines.append(r"\end{document}")
    tex_path = os.path.join(OUT_DIR, "a4_test_sheet.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(tex_lines))

    subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "a4_test_sheet.tex"],
        cwd=OUT_DIR,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    print(f"Generated {os.path.join(OUT_DIR, 'a4_test_sheet.pdf')}")


if __name__ == "__main__":
    main()
