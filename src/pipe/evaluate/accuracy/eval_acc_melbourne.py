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
results for buildings in Melbourne.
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
# evaluate the results in Melbourne
def evaluate_melbourne(config, args, processing, pqt):
    
    # get the arguments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_pkg = os.path.join(fp_dir, "preparation", "geopackage")
    fp_bld = os.path.join(fp_pkg, "building.gpkg|layername=City_Of_Melbourne")
    fp_agg = os.path.join(fp_dir, "estimation", "aggregation", "building")
    fp_atr = os.path.join(fp_agg, "attribute.csv")
    fp_lag = os.path.join(fp_agg, "load_annual_GRID.csv")
    fp_laf = os.path.join(fp_agg, "load_annual_FUEL.csv")
    fp_acc = os.path.join(fp_dir, "evaluation", "accuracy")
    fp_res = os.path.join(fp_acc, "results")
    fp_wsp = os.path.join(fp_acc, "workspace")
    fp_dmp = os.path.join(fp_acc, "download")
    fp_ben = os.path.join(fp_dmp, "Melbourne_Benchmark.gpkg")
    fp_out = os.path.join(fp_res, "real_vs_calc.csv")
    if args.overwrite and os.path.isdir(fp_acc):
        shutil.rmtree(fp_acc)
    for f in [fp_dmp, fp_wsp, fp_res]:
        os.makedirs(f, exist_ok = True)
    
    # define the distance-area calculator
    qda = QgsDistanceArea()
    qda.setEllipsoid("WGS84")
    
    # load the estimation results
    df_lag = pd.read_csv(fp_lag, index_col = 0)
    df_laf = pd.read_csv(fp_laf, index_col = 0)
    df_atr = pd.read_csv(fp_atr, index_col = 0)
    
    # retrieve the benchmark data
    retrieve_benchmark_data(fp_ben)

    # intersection
    fields = ["gross_floor_area_m2", "property_id", "annual_site_energy_mwh"]
    layer, ut_fields, cy_fields = benchmark_intersection(
        fp_ben, fp_bld, fp_wsp, fields, ["property_use"],
        [], processing, pqt
    )
    
    # retrieve the original property-level energy use and floor area
    property_original = {}
    for f in tqdm(layer.getFeatures(), total = layer.featureCount()):
        gfa_bench = f["gross_floor_area_m2"]
        if gfa_bench <= 50 or f["annual_site_energy_mwh"] == NULL:
            continue
        if qda.measureArea(f.geometry()) / float(f["area"]) <= 0.65:
            continue
        pid = str(int(f["property_id"]))
        # get the demand estimation
        dmd = 0
        dmd += df_lag.loc[f["uid"], "typical (MWh)"]
        dmd += df_laf.loc[f["uid"], "typical (MWh)"] * 0.35  # conversion
        gfa_infer = int(df_atr.loc[f["uid"], "ht"] / 2.8) * float(f["area"])
        if pid not in property_original:
            property_original[pid] = {
                "bench": [f["annual_site_energy_mwh"], gfa_bench],
                "infer": [],
                "use_type": determine_use_type(*(f[name] for name in ut_fields)),
                "con_year": determine_con_year(*(f[name] for name in cy_fields))
            }
        property_original[pid]["infer"].append([dmd, gfa_infer])
    
    # filter the properties
    data = []
    property_filtered = {}
    for pid, info in property_original.items():
        gfa_bench = info["bench"][1]
        gfa_infer = sum([x[1] for x in info["infer"]])
        if np.isclose(gfa_bench, gfa_infer, rtol = 0.25):
            property_filtered[pid] = info
            ref = info["bench"][0]
            dmd = sum([x[0] for x in info["infer"]])
            # remove outliers
            if dmd <= 1e1 or ref <= 1e1:
                continue
            if dmd >= 1e2 or ref >= 1e2:
                continue
            gfa = (gfa_bench + gfa_infer) / 2
            data.append([pid, gfa, ref, dmd, info["use_type"], info["con_year"]])
    columns = [
        "property_id", "gfa", "benchmark (MWh)", "inference (MWh)",
        "use_type", "con_year"
    ]
    df = pd.DataFrame(data, columns = columns)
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
# retrieve the benchmark data for Melbourne
def retrieve_benchmark_data(fp_ben):

    if os.path.isfile(fp_ben):
        return fp_ben
    fp_dmp = os.path.dirname(fp_ben)
    fp_geo = os.path.join(fp_dmp, "property-level-energy-consumption.geojson")
    if not os.path.isfile(fp_geo):
        url = ("https://data.melbourne.vic.gov.au/api/explore/v2.1/catalog/datasets/"
               "property-level-energy-consumption-modelled-on-building-attributes-baseline-2011-"
               "/exports/geojson")
        tqdm_downloader(url, fp_geo)

    bld = gpd.read_file(fp_geo).to_crs(4326)
    bld = bld.loc[bld["floor_area"].gt(0) & bld.geometry.is_valid].copy()
    bld["gross_floor_area_m2"] = bld["floor_area"]
    # The catalogue omits units. Retain the evaluation's MWh assumption for 2026.
    bld["annual_site_energy_mwh"] = bld["total_2026"]
    # Infer use from the residential and commercial components of the same projection.
    bld["property_use"] = None
    if {"p_res_2026", "p_com_2026"}.issubset(bld.columns):
        res, com = bld["p_res_2026"], bld["p_com_2026"]
        bld["property_use"] = np.select(
            [(res > 0) & (com == 0), (res == 0) & (com > 0), (res > 0) & (com > 0)],
            ["residential", "commercial", "mixed use"], default = None
        )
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
    parser.add_argument("--city", type = str, default = "Melbourne",
                        choices = ["Melbourne"], help = "city name")
    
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
        evaluate_melbourne(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
