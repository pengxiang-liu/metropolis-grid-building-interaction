# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script evaluates the accuracy of the estimated annual total energy use
results for buildings in London.
"""

import os
import shutil
import configparser
import argparse
import numpy as np
import geopandas as gpd
import pandas as pd
import requests
from bs4 import BeautifulSoup

from tempfile import TemporaryDirectory
from tqdm import tqdm
from qgis.core import *
from util_download import tqdm_downloader
from util_filter import filter_linear_outliers
from util_benchmark import (
    benchmark_intersection, determine_use_type, determine_con_year
)


# ----------------------------------------------------------------------- #
# evaluate the results in London
def evaluate_london(config, args, processing, pqt):
    
    # get the arguments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_pkg = os.path.join(fp_dir, "preparation", "geopackage")
    fp_bld = os.path.join(fp_pkg, "building.gpkg|layername=City_Of_Westminster")
    fp_agg = os.path.join(fp_dir, "estimation", "aggregation", "building")
    fp_atr = os.path.join(fp_agg, "attribute.csv")
    fp_lag = os.path.join(fp_agg, "load_annual_GRID.csv")
    fp_laf = os.path.join(fp_agg, "load_annual_FUEL.csv")
    fp_acc = os.path.join(fp_dir, "evaluation", "accuracy")
    fp_res = os.path.join(fp_acc, "results")
    fp_wsp = os.path.join(fp_acc, "workspace", "Westminster")
    fp_dmp = os.path.join(fp_acc, "download", "Westminster")
    fp_ben = os.path.join(fp_dmp, "London_Benchmark.gpkg")
    fp_out = os.path.join(fp_res, "real_vs_calc.csv")
    if args.overwrite and os.path.isdir(fp_acc):
        shutil.rmtree(fp_acc)
    for f in [fp_dmp, fp_wsp, fp_res]:
        os.makedirs(f, exist_ok = True)

    # retrieve the benchmark data
    retrieve_benchmark_data(fp_ben)

    # intersection
    fields = ["gross_floor_area_m2", "annual_site_energy_mwh",
              "total_floor_area_known", "energy_consumption_known"]
    layer, ut_fields, cy_fields = benchmark_intersection(
        fp_ben, fp_bld, fp_wsp, fields, ["property_use", "building_use"],
        ["construction_age_band"], processing, pqt
    )
    
    # load the estimation results
    df_lag = pd.read_csv(fp_lag, index_col = 0)
    df_laf = pd.read_csv(fp_laf, index_col = 0)
    df_atr = pd.read_csv(fp_atr, index_col = 0)

    # filter
    data = {}
    for f in tqdm(layer.getFeatures(), total = layer.featureCount()):
        if not (f["total_floor_area_known"] and f["energy_consumption_known"]):
            continue
        if f["annual_site_energy_mwh"] == NULL:
            continue
        ref = f["annual_site_energy_mwh"]
        # get the demand estimation
        dmd = 0
        dmd += df_lag.loc[f["uid"], "typical (MWh)"]
        dmd += df_laf.loc[f["uid"], "typical (MWh)"] * 0.4  # conversion
        gfa_bench = f["gross_floor_area_m2"]
        gfa_infer = int(df_atr.loc[f["uid"], "ht"] / 2.5) * float(f["area"])
        # remove outliers
        if dmd <= 1e1 or ref <= 1e1:
            continue
        if dmd >= 1e3 or ref >= 1e3:
            continue
        # match the building by gross floor area
        if np.isclose(gfa_infer, gfa_bench, rtol = 0.25):
            gfa = (gfa_bench + gfa_infer) / 2
            uid = f["uid"]
            if uid in data:
                u1, u2 = data[uid][2:4]
                if abs(ref - dmd) > abs(u1 - u2):
                    continue
            use_type = determine_use_type(*(f[name] for name in ut_fields))
            con_year = determine_con_year(*(f[name] for name in cy_fields))
            data[uid] = [uid, gfa, ref, dmd, use_type, con_year]

    columns = [
        "uid", "gfa", "benchmark (MWh)", "inference (MWh)",
        "use_type", "con_year"
    ]
    df = pd.DataFrame(list(data.values()), columns = columns)
    df = filter_linear_outliers(df, "gfa", "benchmark (MWh)")
    df.to_csv(fp_out, index = False)
    if df.empty:
        print("sMdAPE: N/A (no samples)")
    else:
        bench = df["benchmark (MWh)"].to_numpy()
        infer = df["inference (MWh)"].to_numpy()
        error = np.median(np.abs(bench - infer) / ((bench + infer) / 2))
        print(f"sMdAPE: {error:.2%}")


# ----------------------------------------------------------------------- #
# retrieve the benchmark data for London
def retrieve_benchmark_data(fp_ben):

    if os.path.isfile(fp_ben):
        return fp_ben
    fp_dmp = os.path.dirname(fp_ben)
    fp_csv = os.path.join(fp_dmp, "LBSMv2_Westminster.csv")
    if not os.path.isfile(fp_csv):
        url = "https://data.london.gov.uk/dataset/london-building-stock-model-2-lbsm-2-2k55d"
        response = requests.get(url, timeout = 30)
        response.raise_for_status()
        page = BeautifulSoup(response.content, "html.parser")
        title = "Download London Building Stock Model 2 - Westminster"
        link = page.find("a", attrs = {"aria-label": title})
        if link is None:
            raise ValueError("Westminster CSV missing from London Datastore")
        tqdm_downloader(link["href"], fp_csv)

    # use the LBSM total useful floor area as the gross floor area estimate
    df = pd.read_csv(fp_csv, low_memory = False)
    df = df.loc[df["total_floor_area"].gt(0)].dropna(subset = ["easting", "northing"])
    df["property_use"] = df.get("building_use")
    df["gross_floor_area_m2"] = df["total_floor_area"]
    df["annual_site_energy_mwh"] = df["energy_consumption"] / 1000
    geom = gpd.points_from_xy(df["easting"], df["northing"])
    bld = gpd.GeoDataFrame(df, geometry = geom, crs = 27700).to_crs(4326)
    with TemporaryDirectory(dir = fp_dmp) as tmp:
        fp_tmp = os.path.join(tmp, os.path.basename(fp_ben))
        bld.to_file(fp_tmp, layer = "building_energy", driver = "GPKG", index = False)
        os.replace(fp_tmp, fp_ben)
    return fp_ben


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "London",
                        choices = ["London"], help = "city name")
    
    parser.add_argument("--overwrite", action = "store_true",
                        help = "run from scratch")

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

    # modify system path
    import sys
    sys.path.append(config.get("qgis", "sys_plugins"))
    sys.path.append(config.get("qgis", "usr_plugins"))
    sys.path.append(os.path.join(config.get("path", "src"), "module"))
    from pyqgistool import shutdown_qgis
    
    # set temporary folder to store the intermediate files
    for v in ["TMP", "TEMP", "TMPDIR"]:
        os.environ[v] = config.get("qgis", "temp_dir")

    # set path to qgis install location
    QgsApplication.setPrefixPath(config.get("qgis", "app"), True)
    # create a reference to the QgsApplication without the GUI.
    qgis_app = QgsApplication([], False)
    try:
        # load providers
        qgis_app.initQgis()
        # load processing framework
        import processing
        from processing.core.Processing import Processing
        Processing.initialize()
        # import pyqgistool module
        import pyqgistool as pqt
        # main function
        evaluate_london(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
