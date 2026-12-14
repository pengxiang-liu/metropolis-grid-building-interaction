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
results for buildings in Singapore.
"""

import os
import shutil
import json
import configparser
import argparse
import requests
import numpy as np
import geopandas as gpd
import pandas as pd

from tqdm import tqdm
from qgis.core import *
from tempfile import TemporaryDirectory
from util_filter import filter_linear_outliers
from util_download import tqdm_downloader
from util_benchmark import (
    benchmark_intersection, determine_use_type, determine_con_year
)


# ----------------------------------------------------------------------- #
# evaluate the results in Singapore
def evaluate_singapore(config, args, processing, pqt):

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
    fp_dmp = os.path.join(fp_acc, "download")
    fp_wsp = os.path.join(fp_acc, "workspace")
    fp_res = os.path.join(fp_acc, "results")
    fp_ben = os.path.join(fp_dmp, "Singapore_Benchmark.gpkg")
    fp_out = os.path.join(fp_res, "real_vs_calc.csv")
    if args.overwrite and os.path.isdir(fp_acc):
        shutil.rmtree(fp_acc)
    for f in [fp_dmp, fp_wsp, fp_res]:
        os.makedirs(f, exist_ok = True)

    # retrieve the benchmark data
    retrieve_benchmark_data(fp_ben)

    # intersection
    fields = ["gross_floor_area_m2", "annual_electricity_mwh"]
    # BCA reports the TOP/CSC year as a proxy for building completion.
    layer, ut_fields, cy_fields = benchmark_intersection(
        fp_ben, fp_bld, fp_wsp, fields, ["property_use", "main_building_function", "mainbuildingfunction"],
        ["yearobtainedtopcsc"], processing, pqt
    )

    # load the estimation results
    df_lag = pd.read_csv(fp_lag, index_col = 0)
    df_laf = pd.read_csv(fp_laf, index_col = 0)
    df_atr = pd.read_csv(fp_atr, index_col = 0)

    # retrieve the original property-level energy use and floor area
    data = {}
    for f in tqdm(layer.getFeatures(), total = layer.featureCount()):
        ref = f["annual_electricity_mwh"]
        if ref == NULL:
            continue
        dmd = 0
        dmd += df_lag.loc[f["uid"], "typical (MWh)"]
        dmd += df_laf.loc[f["uid"], "typical (MWh)"]
        gfa_bench = f["gross_floor_area_m2"]
        gfa_infer = int(df_atr.loc[f["uid"], "ht"] / 2.4) * float(f["area"])
        if np.isclose(gfa_infer, gfa_bench, rtol = 0.25):
            if dmd <= 1e3 or ref <= 1e3:
                continue
            if dmd >= 1e5 or ref >= 1e5:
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
# retrieve the benchmark data for Singapore
def retrieve_benchmark_data(fp_ben):

    if os.path.isfile(fp_ben):
        return fp_ben
    fp_dmp = os.path.dirname(fp_ben)
    fp_tab = os.path.join(fp_dmp, "bca_building_energy_performance_2020.json")
    fp_geo = os.path.join(fp_dmp, "bca_green_mark_buildings.geojson")

    # download the BCA energy records and Green Mark points
    if not os.path.isfile(fp_tab):
        url = ("https://data.gov.sg/api/action/datastore_search?"
               "resource_id=d_e86d8a219d0936dbb321ade068a381da&limit=1000")
        tqdm_downloader(url, fp_tab)
    if not os.path.isfile(fp_geo):
        url = ("https://api-open.data.gov.sg/v1/public/api/datasets/"
               "d_da116ef216e3fb501846e1c9faf7e683/poll-download")
        response = requests.get(url, timeout = 30)
        response.raise_for_status()
        tqdm_downloader(response.json()["data"]["url"], fp_geo)

    # convert the reported electricity intensities to annual electricity use
    area, eui = "gross_floor_area_m2", "electricity_eui_kwh_per_m2"
    fields = {
        "buildingname": "building_name", "buildingaddress": "building_address",
        "buildingtype": "building_type", "mainbuildingfunction": "main_building_function",
        "grossfloorarea": area
    }
    years = ["2017", "2018", "2019", "2020"]
    with open(fp_tab, encoding = "utf-8") as f:
        df = pd.DataFrame(json.load(f)["result"]["records"], dtype = "string")
    if "mainbuildingfunction" not in df:
        df["mainbuildingfunction"] = None
    df = df.join(df[list(fields)].rename(columns = fields))
    df["postal_code"] = df["building_address"].str.extract(r"\b([0-9]{6})\s*$", expand = False)
    annual = df[years].melt(var_name = "program_year", value_name = eui, ignore_index = False)
    df = df.join(annual)
    for col in [area, eui]:
        df[col] = pd.to_numeric(df[col].str.replace(",", "", regex = False), errors = "coerce")
    df = df.loc[df["postal_code"].notna() & df[area].gt(0) & df[eui].ge(0)]
    df = df.drop_duplicates(list(fields.values()) + ["postal_code", "program_year", eui]).copy()
    df["program_year"] = df["program_year"].astype(int)
    df["property_use"] = df["main_building_function"]
    df["annual_electricity_mwh"] = df[area] * df[eui] / 1000

    # match the annual records to unique points by postal code
    bld = gpd.read_file(fp_geo, columns = ["ADDRESSPOSTALCODE"]).to_crs(4326)
    bld = bld.rename(columns = {"ADDRESSPOSTALCODE": "postal_code"})
    bld["postal_code"] = bld["postal_code"].astype("string").str.strip().str.zfill(6)
    bld = bld.dropna(subset = ["geometry"]).drop_duplicates(["postal_code", "geometry"])
    bld = bld.drop_duplicates("postal_code", keep = False)
    bld = bld.merge(df, on = "postal_code").sort_values(["postal_code", "program_year"])
    if bld.empty:
        raise ValueError("No building-year records matched a unique Green Mark point")
    bld["longitude"], bld["latitude"] = bld.geometry.x, bld.geometry.y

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
    parser.add_argument("--city", type = str, default = "Singapore",
                        choices = ["Singapore"], help = "city name")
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
        evaluate_singapore(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
