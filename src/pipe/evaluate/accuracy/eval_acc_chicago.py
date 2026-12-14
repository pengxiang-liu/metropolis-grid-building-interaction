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
results for buildings in Chicago.
"""

import os
import shutil
import configparser
import argparse
import numpy as np
import geopandas as gpd
import pandas as pd

from tempfile import TemporaryDirectory
from tqdm import tqdm
from qgis.core import *
from util_download import tqdm_downloader
from util_filter import filter_linear_outliers
from util_benchmark import (
    benchmark_intersection, determine_use_type, determine_con_year
)


# ----------------------------------------------------------------------- #
# evaluate the results in Chicago
def evaluate_chicago(config, args, processing, pqt):

    # get the arguments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_pkg = os.path.join(fp_dir, "preparation", "geopackage")
    fp_bld = os.path.join(fp_pkg, "complex.gpkg|layername=building_crs4326")
    fp_agg = os.path.join(fp_dir, "estimation", "aggregation", "building")
    fp_atr = os.path.join(fp_agg, "attribute.csv")
    fp_lag = os.path.join(fp_agg, "load_annual_GRID.csv")
    fp_laf = os.path.join(fp_agg, "load_annual_FUEL.csv")
    fp_acc = os.path.join(fp_dir, "evaluation", "accuracy")
    fp_res = os.path.join(fp_acc, "results")
    fp_wsp = os.path.join(fp_acc, "workspace")
    fp_dmp = os.path.join(fp_acc, "download")
    fp_ben = os.path.join(fp_dmp, "Chicago_Benchmark.gpkg")
    fp_out = os.path.join(fp_res, "real_vs_calc.csv")
    if args.overwrite and os.path.isdir(fp_acc):
        shutil.rmtree(fp_acc)
    for f in [fp_dmp, fp_wsp, fp_res]:
        os.makedirs(f, exist_ok = True)
    
    # retrieve the benchmark data
    retrieve_benchmark_data(fp_ben)

    # intersection
    fields = ["gross_floor_area_m2", "annual_electricity_mwh", "annual_natural_gas_mwh"]
    layer, ut_fields, cy_fields = benchmark_intersection(
        fp_ben, fp_bld, fp_wsp, fields, ["property_use"],
        ["Year Built"], processing, pqt
    )
    
    # load the estimation results
    df_lag = pd.read_csv(fp_lag, index_col = 0)
    df_laf = pd.read_csv(fp_laf, index_col = 0)
    df_atr = pd.read_csv(fp_atr, index_col = 0)

    # filter
    data = {}
    for f in tqdm(layer.getFeatures(), total = layer.featureCount()):
        eps_mwh = f["annual_electricity_mwh"]
        ngs_mwh = f["annual_natural_gas_mwh"]
        if eps_mwh == NULL or ngs_mwh == NULL:
            continue
        ref = eps_mwh + ngs_mwh
        # get the demand estimation
        dmd = 0
        dmd += df_lag.loc[f["uid"], "typical (MWh)"]
        dmd += df_laf.loc[f["uid"], "typical (MWh)"] 
        gfa_bench = f["gross_floor_area_m2"]
        gfa_infer = int(df_atr.loc[f["uid"], "ht"] / 3) * float(f["area"])
        # remove outliers
        if dmd <= 5e2 or ref <= 5e2:
            continue
        if dmd >= 5e3 or ref >= 5e3:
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
# retrieve the benchmark data for Chicago
def retrieve_benchmark_data(fp_ben):

    if os.path.isfile(fp_ben):
        return fp_ben
    fp_dmp = os.path.dirname(fp_ben)
    fp_csv = os.path.join(fp_dmp, "Chicago_Energy_Benchmarking.csv")
    if not os.path.isfile(fp_csv):
        url = "https://data.cityofchicago.org/api/views/xq83-jr8c/rows.csv"
        tqdm_downloader(url, fp_csv)

    # convert the reported floor area and annual energy use
    df = pd.read_csv(fp_csv, thousands = ",", low_memory = False)
    area = df["Gross Floor Area - Buildings (sq ft)"]
    df["property_use"] = df["Primary Property Type"]
    df["gross_floor_area_m2"] = area * 0.09290304
    df["annual_site_energy_mwh"] = area * df["Site EUI (kBtu/sq ft)"] * 0.00029307107
    df["annual_electricity_mwh"] = df["Electricity Use (kBtu)"] * 0.00029307107
    df["annual_natural_gas_mwh"] = df["Natural Gas Use (kBtu)"] * 0.00029307107
    df = df.loc[area.gt(0)].dropna(subset = ["Longitude", "Latitude"])
    geom = gpd.points_from_xy(df["Longitude"], df["Latitude"])
    bld = gpd.GeoDataFrame(df, geometry = geom, crs = 4326)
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
    parser.add_argument("--city", type = str, default = "Chicago",
                        choices = ["Chicago"], help = "city name")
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
        evaluate_chicago(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
