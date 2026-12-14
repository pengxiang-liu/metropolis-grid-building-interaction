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
results for buildings in Los Angeles.
"""

import os
import shutil
import json
import hashlib
import configparser
import argparse
import requests
import numpy as np
import geopandas as gpd
import pandas as pd

from tqdm import tqdm
from qgis.core import *
from tempfile import TemporaryDirectory
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from util_filter import filter_linear_outliers
from util_download import tqdm_downloader
from util_benchmark import (
    benchmark_intersection, determine_use_type, determine_con_year
)


# ----------------------------------------------------------------------- #
# evaluate the results in Los Angeles
def evaluate_los_angeles(config, args, processing, pqt):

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
    fp_wsp = os.path.join(fp_acc, "workspace")
    fp_dmp = os.path.join(fp_acc, "download")
    fp_res = os.path.join(fp_acc, "results")
    fp_ben = os.path.join(fp_dmp, "Los_Angeles_Benchmark.gpkg")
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
    fields = ["gross_floor_area_m2", "annual_site_energy_mwh"]
    layer, ut_fields, cy_fields = benchmark_intersection(
        fp_ben, fp_bld, fp_wsp, fields, ["property_use", "property_type", "PROPERTY TYPE"],
        ["year_built", "YEAR BUILT"], processing, pqt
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
        ref = f["annual_site_energy_mwh"]
        if ref == NULL:
            continue
        dmd = 0
        dmd += df_lag.loc[f["uid"], "typical (MWh)"]
        gfa_bench = f["gross_floor_area_m2"]
        gfa_infer = int(df_atr.loc[f["uid"], "ht"] / 3) * float(f["area"])
        if np.isclose(gfa_infer, gfa_bench, rtol = 0.25):
            if dmd <= 5e1 or ref <= 5e1:
                continue
            if dmd >= 2e3 or ref >= 2e3:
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
# retrieve the benchmark data for Los Angeles
def retrieve_benchmark_data(fp_ben):

    if os.path.isfile(fp_ben):
        return fp_ben
    fp_dmp = os.path.dirname(fp_ben)
    fp_csv = os.path.join(fp_dmp, "ebewe_benchmarking.csv")
    fp_geo = os.path.join(fp_dmp, "ladbs_building_footprints.geojson")

    # download the annual EBEWE records
    if not os.path.isfile(fp_csv):
        url = "https://data.lacity.org/api/views/9yda-i4ya/rows.csv?accessType=DOWNLOAD"
        tqdm_downloader(url, fp_csv)
    fields = {
        "BUILDING ID": "building_id", "PROGRAM YEAR": "program_year",
        "NUMBER OF BUILDINGS": "number_of_buildings",
        "GROSS BUILDING FLOOR AREA (ft²)": "gross_floor_area_sqft",
        "SITE ENERGY USE INTENSITY (EUI) (kBtu/ft²)": "site_eui_kbtu_per_sqft",
        "BUILDING ADDRESS": "building_address", "POSTAL CODE": "postal_code",
        "PROPERTY TYPE": "property_type", "YEAR BUILT": "year_built"
    }
    df = pd.read_csv(fp_csv, dtype = "string", encoding = "utf-8-sig")
    df.columns = df.columns.str.strip()
    for optional in ["PROPERTY TYPE", "YEAR BUILT"]:
        if optional not in df:
            df[optional] = None
    df = df.join(df[list(fields)].rename(columns = fields))

    # keep one unambiguous single-building record per year
    keys = ["building_id", "program_year"]
    area, eui = "gross_floor_area_sqft", "site_eui_kbtu_per_sqft"
    measures = ["number_of_buildings", area, eui]
    for col in keys:
        df[col] = df[col].str.strip()
    for col in measures:
        values = df[col].str.replace(",", "", regex = False)
        df[col] = pd.to_numeric(values, errors = "coerce")
    df = df.loc[
        df["building_id"].ne("") & 
        df["program_year"].str.fullmatch(r"[0-9]{4}") & 
        df[area].between(0, np.inf, inclusive = "neither") & 
        df[eui].between(0, np.inf, inclusive = "left")
    ]
    df = df.drop_duplicates(keys + measures).drop_duplicates(keys, keep = False)
    df = df.loc[df["number_of_buildings"] == 1].copy()
    df = df.astype({"program_year": int, "number_of_buildings": int})
    df["property_use"] = df["property_type"]
    df["gross_floor_area_m2"] = df[area] * 0.09290304
    df["annual_site_energy_mwh"] = df[area] * df[eui] * 0.00029307107

    # download LADBS footprints by building ID
    if not os.path.isfile(fp_geo):
        url = ("https://lacitydbs.org/arcgiswebad/rest/services/"
               "Map_Viewer_data_ebewe_pro/FeatureServer/0/query")
        ids = df["building_id"].unique()
        features = []
        batch_size = 64  # keep the GET query string short
        fp_batches = os.path.join(fp_dmp, "ladbs_batches")
        os.makedirs(fp_batches, exist_ok = True)
        with requests.Session() as session:
            retries = Retry(total = 6, backoff_factor = 5,
                            status_forcelist = (429, 500, 502, 503, 504))
            session.mount("https://", HTTPAdapter(max_retries = retries))
            for i in tqdm(range(0, len(ids), batch_size), desc = "LADBS footprints"):
                batch = ["'" + uid.replace("'", "''") + "'" for uid in ids[i:i + batch_size]]
                where = f"BLD_ID IN ({','.join(batch)})"
                name = hashlib.sha256(where.encode()).hexdigest()
                fp_batch = os.path.join(fp_batches, name + ".json")
                if os.path.isfile(fp_batch):
                    with open(fp_batch, encoding = "utf-8") as f:
                        features.extend(json.load(f))
                    continue
                params = {"where": where, "f": "geojson",
                          "outFields": "BLD_ID,HEIGHT", "returnGeometry": "true",
                          "outSR": "4326"}
                response = session.get(url, params = params, timeout = (10, 60))
                response.raise_for_status()
                page = response.json()
                if page.get("exceededTransferLimit"):
                    raise ValueError("Incomplete LADBS footprint batch")
                with open(fp_batch + ".part", "w", encoding = "utf-8") as f:
                    json.dump(page["features"], f)
                os.replace(fp_batch + ".part", fp_batch)
                features.extend(page["features"])
        if not features:
            raise ValueError("No matching LADBS footprints")
        with open(fp_geo + ".part", "w", encoding = "utf-8") as f:
            json.dump({"type": "FeatureCollection", "features": features}, f)
        os.replace(fp_geo + ".part", fp_geo)

    # match each annual record to a unique building footprint
    bld = gpd.read_file(fp_geo, columns = ["BLD_ID", "HEIGHT"]).to_crs(4326)
    bld = bld.rename(columns = {"BLD_ID": "building_id", "HEIGHT": "ladbs_height"})
    bld["building_id"] = bld["building_id"].astype("string").str.strip()
    bld = bld.drop_duplicates(["building_id", "geometry"])
    bld = bld.drop_duplicates("building_id", keep = False)
    geom = bld.geometry
    bld = bld.loc[geom.geom_type.isin(["Polygon", "MultiPolygon"])
                  & geom.is_valid & ~geom.is_empty].copy()
    points = bld.geometry.representative_point()
    bld["longitude"], bld["latitude"] = points.x, points.y
    bld["footprint_area_m2"] = bld.to_crs(32611).area
    bld = bld.merge(df, on = "building_id").sort_values(keys)
    if bld.empty:
        raise ValueError("No building-year records matched a unique LADBS footprint")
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
    parser.add_argument("--city", type = str, default = "Los_Angeles",
                        choices = ["Los_Angeles"], help = "city name")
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
        evaluate_los_angeles(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
