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
import pandas as pd
import openpyxl as px

from tqdm import tqdm


# ----------------------------------------------------------------------- #
# refactor the geopackage
def refactor_geopackage(config, args):

    fp_cit = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_art = os.path.join(config.get("path", "doc"), "natcommun")
    df_cit = pd.read_csv(fp_cit)

    file_paths = [
        ["decoration/geodata/heatmap.gpkg", "manuscript"],
        ["decoration/geodata/generator.gpkg", "appendix"]
    ]

    # copy the geopackage files
    for city in tqdm(df_cit["city_ascii"]):
        for [fp, target] in file_paths:
            fp_dir = os.path.join(config.get("path", "data"), city)
            fp_src = os.path.join(fp_dir, fp)
            fp_dst = os.path.join(
                fp_art, target, "data", "geopackage", 
                fp.split("/")[-1].split(".")[0], f"{city}.gpkg"
            )
            if not os.path.exists(os.path.dirname(fp_dst)):
                os.makedirs(os.path.dirname(fp_dst))
            if os.path.exists(fp_src):
                shutil.copyfile(fp_src, fp_dst)


# ----------------------------------------------------------------------- #
# refactor the image
def refactor_image(config, args):
    
    fp_cit = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_art = os.path.join(config.get("path", "doc"), "natcommun")
    df_cit = pd.read_csv(fp_cit)

    file_paths = [
        ["decoration/imagery/snapshot", "appendix"],
        ["decoration/imagery/rayshader", "manuscript"],
        ["decoration/imagery/morphology", "manuscript"],
        ["decoration/imagery/envelope", "appendix"],
        ["decoration/imagery/technology", "appendix"],
        ["decoration/imagery/occupant", "appendix"],
    ]

    for [fp, target] in tqdm(file_paths):
        fn = fp.split("/")[-1]
        for city in tqdm(df_cit["city_ascii"], leave = False):
            fp_dir = os.path.join(config.get("path", "data"), city)
            fp_src = os.path.join(fp_dir, fp)
            fp_dst = os.path.join(fp_art, target, "data", "imagery", fn)
            if not os.path.exists(fp_dst):
                os.makedirs(fp_dst)
            for f in os.listdir(fp_src):
                if fn == "rayshader":
                    shutil.copyfile(
                        os.path.join(fp_src, f), 
                        os.path.join(fp_dst, f)
                    )
                else:                    
                    shutil.copyfile(
                        os.path.join(fp_src, f), 
                        os.path.join(fp_dst, f.replace(".png", f"_{city}.png"))
                    )


# ----------------------------------------------------------------------- #
# refactor the excel
def refactor_excel(config, args):
    
    fp_cit = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_art = os.path.join(config.get("path", "doc"), "natcommun")
    df_cit = pd.read_csv(fp_cit)
    
    file_paths = [
        ["decoration/tabular/carbon_emission_baseline.csv", "manuscript"],
        ["decoration/tabular/carbon_emission_flexible.csv", "manuscript"],
        ["decoration/tabular/carbon_emission_midpoint.csv", "manuscript"],
        ["decoration/tabular/flexibility_in_energy_end_use.csv", "manuscript"],
        ["decoration/tabular/flexibility_monthly_share.csv", "manuscript"],
        ["decoration/tabular/heatmap_of_city_center.csv", "manuscript"],
        ["decoration/tabular/impact_of_climate.csv", "manuscript"],
        ["decoration/tabular/jenks_heatmap.csv", "appendix"],
        ["decoration/tabular/renewables_penetration.csv", "manuscript"],
        ["decoration/tabular/renewables_utilization.csv", "manuscript"],
        ["decoration/tabular/typical_load_curve.csv", "appendix"],
        ["decoration/tabular/peak_hour_flexibility.csv", "appendix"],
        ["decoration/tabular/training_log_es.csv", "appendix"],
        ["decoration/tabular/training_log_cy.csv", "appendix"],
        ["decoration/tabular/training_log_ut.csv", "appendix"],
        ["decoration/tabular/training_log_ht.csv", "appendix"],
        ["decoration/tabular/prediction_error_grid.csv", "appendix"],
        ["decoration/tabular/prediction_error_fuel.csv", "appendix"],
        ["evaluation/accuracy/comparison_result.csv", "appendix"]
    ]

    for [fp, target] in tqdm(file_paths):
        # set the path
        fn = fp.split("/")[-1].replace(".csv", ".xlsx")
        fp_dst = os.path.join(fp_art, target, "data", "result", fn)
        if not os.path.exists(os.path.dirname(fp_dst)):
            os.makedirs(os.path.dirname(fp_dst))
        if os.path.exists(fp_dst):
            os.remove(fp_dst)
        # create a new workbook
        wb = px.Workbook()
        wb.save(fp_dst)
        # copy the results
        for city in tqdm(df_cit["city_ascii"], leave = False):
            fp_dir = os.path.join(config.get("path", "data"), city)
            fp_src = os.path.join(fp_dir, fp)
            if os.path.exists(fp_src):
                df = pd.read_csv(fp_src, index_col = 0)
                with pd.ExcelWriter(fp_dst, engine = "openpyxl", mode = "a") as w:
                    if "Sheet" in w.book.sheetnames:
                        w.book.remove(w.book["Sheet"])
                    df.to_excel(w, sheet_name = city)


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
    refactor_geopackage(config, args)
    refactor_image(config, args)
    refactor_excel(config, args)