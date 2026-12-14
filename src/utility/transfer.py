# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script transfers the results from the data directory to the manuscript 
directory for visualization and documentation.
"""

import os
import configparser
import argparse
import shutil
import sqlite3
import pandas as pd

from io import BytesIO
from tqdm import tqdm
from pathlib import Path
from openpyxl import load_workbook
from itertools import zip_longest
from contextlib import closing


# ----------------------------------------------------------------------- #
# refactor the geodata
def refactor_geodata(config, args):

    # set the paths
    fp_cit = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_art = os.path.join(config.get("path", "docs"), "ncomms")
    df_cit = pd.read_csv(fp_cit)
    # set the file navigator
    navigator = [
        ["heatmap.gpkg", "manuscript"],
        ["rayshader.gpkg", "manuscript"],
        ["center.gpkg", "appendix"],
        ["generator.gpkg", "appendix"],
        ["line.gpkg", "appendix"],
    ]

    # copy the geodata files
    with tqdm(total = len(df_cit) * len(navigator), desc = "Geodata",
              unit = "file", dynamic_ncols = True) as progress:
        for city in df_cit["city_ascii"]:
            for fp, target in navigator:
                progress.set_postfix_str(f"{city} / {fp}", refresh = False)
                fp_dir = os.path.join(config.get("path", "data"), city)
                fp_src = os.path.join(fp_dir, "decoration", "geodata", fp)
                fp_dst = os.path.join(
                    fp_art, target, "data", "geodata",
                    fp.split("/")[-1].split(".")[0], f"{city}.gpkg"
                )
                if not os.path.exists(os.path.dirname(fp_dst)):
                    os.makedirs(os.path.dirname(fp_dst))
                if os.path.exists(fp_src) and not same_geodata(fp_src, fp_dst):
                    shutil.copyfile(fp_src, fp_dst)
                progress.update(1)


# ----------------------------------------------------------------------- #
# compare the map layers, including their geometry and attributes
def same_geodata(fp_src, fp_dst):

    if not os.path.isfile(fp_dst):
        return False

    def open_gpkg(fp):
        return closing(sqlite3.connect(Path(fp).resolve().as_uri() + "?mode=ro",
                                       uri = True))

    with open_gpkg(fp_src) as src, open_gpkg(fp_dst) as dst:
        query = ("SELECT g.*, s.* FROM gpkg_geometry_columns AS g "
                 "JOIN gpkg_spatial_ref_sys AS s USING (srs_id) "
                 "ORDER BY g.table_name, g.column_name")
        layers = src.execute(query).fetchall()
        if layers != dst.execute(query).fetchall():
            return False
        for layer in layers:
            name = layer[0]
            query = "SELECT * FROM pragma_table_info(?) ORDER BY cid"
            fields = src.execute(query, (name,)).fetchall()
            if fields != dst.execute(query, (name,)).fetchall():
                return False

            table = name.replace('"', '""')
            key = next(field[1] for field in fields if field[5]).replace('"', '""')
            query = f'SELECT * FROM "{table}" ORDER BY "{key}"'
            if any(a != b for a, b in zip_longest(src.execute(query), dst.execute(query))):
                return False
    return True


# ----------------------------------------------------------------------- #
# refactor the tabular data
def refactor_tabular(config, args):
    
    # set the paths
    fp_cit = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_art = os.path.join(config.get("path", "docs"), "ncomms")
    df_cit = pd.read_csv(fp_cit)
    # set the file navigator
    navigator = [
        ["annotate_backbone.csv", "appendix"],
        ["annotate_clustering.csv", "appendix"],
        ["annotate_confusion_cy.csv", "appendix"],
        ["annotate_confusion_ut.csv", "appendix"],
        ["annotate_log_cy.csv", "appendix"],
        ["annotate_log_es.csv", "appendix"],
        ["annotate_log_ht.csv", "appendix"],
        ["annotate_log_ut.csv", "appendix"],
        ["estimate_climate_factors.csv", "manuscript"],
        ["estimate_flex_gain.csv", "manuscript"],
        ["estimate_flex_in_center.csv", "manuscript"],
        ["estimate_flex_monthly_share.csv", "manuscript"],
        ["estimate_jenks_breaks.csv", "appendix"],
        ["estimate_predicted_flex.csv", "appendix"],
        ["estimate_predicted_load.csv", "appendix"],
        ["estimate_surrogate.csv", "appendix"],
        ["evaluate_ablation.csv", "appendix"],
        ["evaluate_accuracy.csv", "appendix"],
        ["evaluate_attribute.csv", "manuscript"],
        ["evaluate_comfort.csv", "appendix"],
        ["evaluate_envelope.csv", "appendix"],
        ["optimize_emission.csv", "manuscript"],
        ["optimize_flexibility.csv", "appendix"],
        ["optimize_generation.csv", "manuscript"],
        ["optimize_penetration.csv", "manuscript"],
    ]
    written = 0
    with tqdm(navigator, desc = "Tabular", unit = "file", position = 0,
              dynamic_ncols = True) as files:
        for index, (filename, target) in enumerate(files, start = 1):
            fp_dmp = os.path.join(fp_art, target, "data", "tabular")
            fp_out = os.path.join(fp_dmp, os.path.splitext(filename)[0] + ".xlsx")
            sources = []
            for city in df_cit["city_ascii"]:
                fp_src = os.path.join(config.get("path", "data"), city,
                                      "decoration", "tabular", filename)
                if os.path.isfile(fp_src):
                    sources.append((city, fp_src))
            os.makedirs(fp_dmp, exist_ok = True)
            if transfer_workbook(sources, fp_out):
                written += 1
            files.set_postfix(written = written, skipped = index - written,
                              refresh = False)


# ----------------------------------------------------------------------- #
# build and check one workbook
def transfer_workbook(sources, fp_out):

    sheet_count = max(1, len(sources))
    checks = sheet_count if os.path.isfile(fp_out) else 0
    # Include CSV reads, sheet writes, packing, sheet checks and the save decision.
    total = len(sources) + sheet_count + checks + 2
    with tqdm(total = total, desc = os.path.basename(fp_out),
              unit = "step", position = 1, leave = False,
              dynamic_ncols = True) as progress:
        sheets = []
        for city, fp_src in sources:
            progress.set_postfix_str(f"Read {city}")
            sheets.append((city, pd.read_csv(fp_src, index_col = 0)))
            progress.update(1)

        buffer = BytesIO()
        with pd.ExcelWriter(buffer, engine = "openpyxl") as writer:
            writer.book.security = None
            for city, df in sheets:
                progress.set_postfix_str(f"Build {city}")
                df.to_excel(writer, sheet_name = city)
                progress.update(1)
            if not sheets:
                writer.book.create_sheet("Sheet")
                progress.update(1)
            progress.set_postfix_str("Pack workbook")
        progress.update(1)

        changed = not same_tabular(buffer, fp_out, progress)
        # A mismatch ends the comparison before the remaining sheets.
        progress.total = progress.n + 1
        progress.set_postfix_str("Save workbook" if changed else "Unchanged")
        if changed:
            Path(fp_out).write_bytes(buffer.getvalue())
        progress.update(1)
    return changed


# ----------------------------------------------------------------------- #
# compare the sheet order and populated cells
def same_tabular(buffer, fp_out, progress = None):

    if not os.path.isfile(fp_out):
        return False

    def cells(sheet):
        for row in sheet.rows:
            for cell in row:
                if cell.value is not None:
                    yield cell.coordinate, cell.data_type, cell.value

    with (closing(load_workbook(buffer, read_only = True)) as src,
          closing(load_workbook(fp_out, read_only = True)) as dst):
        if src.sheetnames != dst.sheetnames:
            return False
        for name in src.sheetnames:
            if progress is not None:
                progress.set_postfix_str(f"Check {name}")
            rows = zip_longest(cells(src[name]), cells(dst[name]))
            different = any(a != b for a, b in rows)
            if progress is not None:
                progress.update(1)
            if different:
                return False
    return True


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = None,
                        help = "city name")
    
    # parse the arguments and return
    args = parser.parse_args()
    return args


# ----------------------------------------------------------------------- #
# entry point
if __name__ == "__main__":

    # read the configuration file
    config = configparser.ConfigParser()
    config.read("config.ini")
    # parse the command line arguments
    args = parse_option(config)

    # disable the GUI for remote execution
    if "SSH_CONNECTION" in os.environ:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"

    # refactor the results
    refactor_geodata(config, args)
    refactor_tabular(config, args)
