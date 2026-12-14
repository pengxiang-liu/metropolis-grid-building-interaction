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
results for buildings in New York.
"""

import os
import random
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
# evaluate the results in New York
def evaluate_new_york(config, args, processing, pqt):
    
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
    fp_ben = os.path.join(fp_dmp, "New_York_Benchmark.gpkg")
    fp_out = os.path.join(fp_res, "real_vs_calc.csv")
    if args.overwrite and os.path.isdir(fp_acc):
        shutil.rmtree(fp_acc)
    for f in [fp_dmp, fp_wsp, fp_res]:
        os.makedirs(f, exist_ok = True)
    
    # define the distance-area calculator
    qda = QgsDistanceArea()
    qda.setEllipsoid("WGS84")

    # retrieve the benchmark data
    retrieve_benchmark_data(fp_ben)

    # intersection
    fields = ["gross_floor_area_m2", "annual_electricity_mwh", "annual_natural_gas_mwh"]
    layer, ut_fields, cy_fields = benchmark_intersection(
        fp_ben, fp_bld, fp_wsp, fields, ["property_use", "Largest Property Use Type"],
        ["Year Built"], processing, pqt
    )
    
    # load the estimation results
    df_lag = pd.read_csv(fp_lag, index_col = 0)
    df_laf = pd.read_csv(fp_laf, index_col = 0)
    df_atr = pd.read_csv(fp_atr, index_col = 0)

    # retrieve the original property-level energy use and floor area
    data = {}
    for f in tqdm(layer.getFeatures(), total = layer.featureCount()):
        if qda.measureArea(f.geometry()) / float(f["area"]) <= 0.65:
            continue
        eps_mwh = f["annual_electricity_mwh"]
        ngs_mwh = f["annual_natural_gas_mwh"]
        if eps_mwh == NULL or ngs_mwh == NULL:
            continue
        ref = eps_mwh + ngs_mwh
        dmd = 0
        dmd += df_lag.loc[f["uid"], "typical (MWh)"]
        dmd += df_laf.loc[f["uid"], "typical (MWh)"]
        gfa_bench = f["gross_floor_area_m2"]
        gfa_infer = int(df_atr.loc[f["uid"], "ht"] / 2.5) * float(f["area"])
        if np.isclose(gfa_infer, gfa_bench, rtol = 0.25):
            if dmd <= 1e2 or ref <= 1e2:
                continue
            if dmd >= 1e4 or ref >= 1e4:
                continue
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
    records = list(data.values())
    if len(records) > 2000:
        records = random.Random(10).sample(records, 2000)
    df = pd.DataFrame(records, columns = columns)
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
# retrieve the benchmark data for New York
def retrieve_benchmark_data(fp_ben):

    if os.path.isfile(fp_ben):
        return fp_ben
    fp_dmp = os.path.dirname(fp_ben)
    fp_csv = os.path.join(fp_dmp, "NYC_Building_Energy_and_Water_Data.csv")
    fp_geo = os.path.join(fp_dmp, "NYC_Building.geojson")
    domain = "https://data.cityofnewyork.us"
    if not os.path.isfile(fp_csv):
        url = domain + "/api/views/5zyy-y8am/rows.csv?accessType=DOWNLOAD"
        tqdm_downloader(url, fp_csv)
    if not os.path.isfile(fp_geo):
        url = domain + "/api/v3/views/5zhs-2jue/query.geojson?accessType=DOWNLOAD"
        tqdm_downloader(url, fp_geo)

    # convert actual annual use, including grid and onsite renewable electricity
    key = "NYC Building Identification Number (BIN)"
    df = pd.read_csv(fp_csv, dtype = "string")
    df["property_use"] = df.get("Largest Property Use Type")
    fields = {
        "gross_floor_area_m2": (
            "Property GFA - Calculated (Buildings) (ft²)", 0.09290304
        ),
        "annual_site_energy_mwh": (
            "Site Energy Use (kBtu)", 0.00029307107
        ),
        "annual_electricity_mwh": (
            "Electricity Use - "
            "Grid Purchase and Generated from Onsite Renewable Systems (kWh)", 0.001
        ),
        "annual_natural_gas_mwh": (
            "Natural Gas Use (kBtu)", 0.00029307107
        )
    }
    for col, (source, scale) in fields.items():
        values = df[source].str.replace(",", "", regex = False)
        df[col] = pd.to_numeric(values, errors = "coerce") * scale
    df[key] = df[key].str.strip()
    df = df.loc[df[key].str.fullmatch(r"[0-9]{7}") & df["gross_floor_area_m2"].gt(0)]

    # match annual records to a single building footprint by BIN
    bld = gpd.read_file(fp_geo, columns = ["bin"]).to_crs(4326)
    bld[key] = bld.pop("bin").astype("string").str.strip()
    bld = bld.loc[bld[key].isin(df[key])]
    bld = bld.drop_duplicates([key, "geometry"]).drop_duplicates(key, keep = False)
    bld = bld.loc[bld.geometry.is_valid].merge(df, on = key)
    if bld.empty:
        raise ValueError("No energy records matched a unique NYC building footprint")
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
    parser.add_argument("--city", type = str, default = "New_York",
                        choices = ["New_York"], help = "city name")
    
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
        evaluate_new_york(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
