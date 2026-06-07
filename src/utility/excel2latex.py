# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script converts an Excel file (or a specific sheet within it) into a 
LaTeX table format.
"""

import argparse
from pathlib import Path
from openpyxl import load_workbook


LATEX_SPECIAL_CHARS = {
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
}


def latex_escape(value):
    """Escape LaTeX special characters."""
    if value is None:
        return ""

    text = str(value)

    return "".join(LATEX_SPECIAL_CHARS.get(ch, ch) for ch in text)


def build_merge_maps(ws):
    """
    Return two mappings:

    1. merge_start_map:
       Records only the top-left cell of each merged range.
       (row, col) -> (rowspan, colspan)

    2. merged_cell_map:
       Records all cells covered by merged ranges.
       (row, col) -> (start_row, start_col, rowspan, colspan)
    """
    merge_start_map = {}
    merged_cell_map = {}

    for merged_range in ws.merged_cells.ranges:
        min_col = merged_range.min_col
        max_col = merged_range.max_col
        min_row = merged_range.min_row
        max_row = merged_range.max_row

        rowspan = max_row - min_row + 1
        colspan = max_col - min_col + 1

        merge_start_map[(min_row, min_col)] = (rowspan, colspan)

        for r in range(min_row, max_row + 1):
            for c in range(min_col, max_col + 1):
                merged_cell_map[(r, c)] = (
                    min_row,
                    min_col,
                    rowspan,
                    colspan,
                )

    return merge_start_map, merged_cell_map


def cell_to_latex(text, rowspan = 1, colspan = 1, align = "c", vertical_lines = True):
    """
    Generate LaTeX cell content based on rowspan and colspan.
    """
    content = text

    if rowspan > 1:
        content = rf"\multirow{{{rowspan}}}{{*}}{{{content}}}"

    if colspan > 1:
        if vertical_lines:
            col_spec = f"|{align}|"
        else:
            col_spec = align

        content = rf"\multicolumn{{{colspan}}}{{{col_spec}}}{{{content}}}"

    return content


def worksheet_to_latex(
    ws,
    align = "c",
    vertical_lines = True,
    add_hline = False,
):
    """
    Convert a worksheet to a LaTeX tabular environment.
    """
    max_row = ws.max_row
    max_col = ws.max_column

    merge_start_map, merged_cell_map = build_merge_maps(ws)

    if vertical_lines:
        col_spec = "|" + "|".join([align] * max_col) + "|"
    else:
        col_spec = "".join([align] * max_col)

    lines = []
    lines.append(r"\begin{tabular}{" + col_spec + "}")

    if add_hline:
        lines.append(r"\hline")

    for r in range(1, max_row + 1):
        row_cells = []
        c = 1

        while c <= max_col:
            coord = (r, c)

            # Case 1: The current cell is the top-left cell of a merged range.
            if coord in merge_start_map:
                rowspan, colspan = merge_start_map[coord]
                raw_value = ws.cell(row = r, column = c).value
                text = latex_escape(raw_value)

                latex_cell = cell_to_latex(
                    text,
                    rowspan = rowspan,
                    colspan = colspan,
                    align = align,
                    vertical_lines = vertical_lines,
                )

                row_cells.append(latex_cell)
                c += colspan
                continue

            # Case 2: The current cell is inside a merged range,
            # but it is not the top-left cell.
            if coord in merged_cell_map:
                start_row, start_col, rowspan, colspan = merged_cell_map[coord]

                # For subsequent rows of a multi-column merged range,
                # insert an empty multicolumn cell.
                # Otherwise, the LaTeX table column count may not match.
                if c == start_col:
                    if colspan > 1:
                        if vertical_lines:
                            col_spec_for_empty = f"|{align}|"
                        else:
                            col_spec_for_empty = align

                        row_cells.append(
                            rf"\multicolumn{{{colspan}}}{{{col_spec_for_empty}}}{{}}"
                        )
                        c += colspan
                    else:
                        row_cells.append("")
                        c += 1
                else:
                    c += 1

                continue

            # Case 3: Normal cell.
            raw_value = ws.cell(row = r, column = c).value
            row_cells.append(latex_escape(raw_value))
            c += 1

        lines.append(" & ".join(row_cells) + r" \\")

        if add_hline:
            lines.append(r"\hline")

    lines.append(r"\end{tabular}")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description = "Convert an Excel worksheet to a LaTeX tabular environment, with support for merged cells."
    )

    parser.add_argument("input", help = "Input Excel file, for example input.xlsx")
    parser.add_argument("-o", "--output", help = "Output TeX file, for example table.tex")
    parser.add_argument("-s", "--sheet", help = "Worksheet name; uses the active worksheet by default")
    parser.add_argument(
        "--align",
        default = "c",
        choices = ["l", "c", "r"],
        help = "Column alignment: l, c, or r; default is c",
    )
    parser.add_argument(
        "--no-vertical-lines",
        action = "store_true",
        help = "Do not use vertical lines",
    )
    parser.add_argument(
        "--hline",
        action = "store_true",
        help = "Add \\hline after each row. Note: this may look bad with vertically merged cells",
    )
    parser.add_argument(
        "--data-only",
        action = "store_true",
        help = "Read cached formula results instead of formulas themselves",
    )

    args = parser.parse_args()

    wb = load_workbook(args.input, data_only = args.data_only)

    if args.sheet:
        if args.sheet not in wb.sheetnames:
            raise ValueError(f"Worksheet not found: {args.sheet}")
        ws = wb[args.sheet]
    else:
        ws = wb.active

    latex = worksheet_to_latex(
        ws,
        align = args.align,
        vertical_lines = not args.no_vertical_lines,
        add_hline = args.hline,
    )

    if args.output:
        Path(args.output).write_text(latex, encoding = "utf-8")
        print(f"Written to: {args.output}")
    else:
        print(latex)


if __name__ == "__main__":
    main()