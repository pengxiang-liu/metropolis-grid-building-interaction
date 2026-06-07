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
results for buildings in Chicago, London, Melbourne, and New York.
"""

import os
import configparser
import argparse
import tempfile
import random
import numpy as np

from tqdm import tqdm
from qgis.core import *


# ----------------------------------------------------------------------- #
# evaluate the results
def evaluate_building_annually(config, args, processing, pqt):

    # get the arguments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dmp = os.path.join(fp_dir, "evaluation", "accuracy")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # select the city for evaluation
    if city in ["Chicago", "London", "Melbourne", "New_York"]:
        func = eval(f"evaluate_{city.lower()}")
        func(config, args, processing, pqt)
    else:
        print(f"{city} is not supported for evaluation yet.")


# ----------------------------------------------------------------------- #
# evaluate the results in Chicago
def evaluate_chicago(config, args, processing, pqt):

    # get the arguments
    city = args.city
    # cn = next(tempfile._get_candidate_names())
    cn = "eval_chicago"  # for debugging
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_tmp = os.path.join(config.get("path", ".tmp"), "trash", cn)
    fp_src = os.path.join(
        config.get("path", ".tmp"), "download", "dataset", 
        "Chicago_Energy_Benchmarking", "Chicago_Energy_Benchmarking.csv"
    )
    fp_bld = os.path.join(
        fp_dir, "preparation", "geopackage", 
        "complex.gpkg|layername=building_crs4326"
    )
    fp_est = os.path.join(fp_dir, "estimation")
    fp_par = os.path.join(fp_est, "calibration", "parameter", 
                          "building_params_adjusted.csv")
    fp_agg = os.path.join(fp_est, "distillation", "aggregated")
    fp_gib = os.path.join(fp_agg, "GRID_indexed_by_building.csv")
    fp_fib = os.path.join(fp_agg, "FUEL_indexed_by_building.csv")
    fp_dmp = os.path.join(fp_dir, "evaluation", "accuracy")
    fp_out = os.path.join(fp_dmp, "comparison_result.csv")
    for f in [fp_tmp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print(f"{fp_out} already exists. Skip the evaluation.")
        return
    
    # load the benchmark data
    fp_pos = os.path.join(fp_tmp, "position.gpkg")
    if not os.path.exists(fp_pos):
        df_src = pd.read_csv(fp_src, index_col = 0)
        attrs, geoms = [], []
        for i in tqdm(range(len(df_src))):
            row = df_src.iloc[i]
            if pd.isna(row["Gross Floor Area - Buildings (sq ft)"]):
                continue
            if pd.isna(row["Primary Property Type"]):
                continue
            if pd.isna(row["Electricity Use (kBtu)"]):
                continue
            if pd.isna(row["Natural Gas Use (kBtu)"]):
                continue
            lat, lon = row["Latitude"], row["Longitude"]
            use = row["Primary Property Type"]
            gfa = row["Gross Floor Area - Buildings (sq ft)"]
            gfa = float(gfa.replace(",", "")) * 0.09290304  # m2
            ele = row["Electricity Use (kBtu)"]
            ele = float(ele.replace(",", "")) * 0.00029307107  # MWh
            nat = row["Natural Gas Use (kBtu)"]
            nat = float(nat.replace(",", "")) * 0.00029307107  # MWh
            attr = {"use": use, "gfa": gfa, "ele": ele, "nat": nat}
            geom = QgsGeometry.fromPointXY(QgsPointXY(lon, lat))
            attrs.append(attr)
            geoms.append(geom)
        pqt.layer_to_geopackage(
            pqt.create_layer_from_attr_geom(attrs, geoms, wkb = "Point"),
            fp_pos, crs = "EPSG:4326"
        )

    # intersection
    fp_int = os.path.join(fp_tmp, "intersection.gpkg")
    if not os.path.exists(fp_int):
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:intersection"
        para = {"INPUT": fp_pos, "OVERLAY": fp_bld, "OUTPUT": fp_int}
        processing.run(tool, para, feedback = feedback)
    
    # load the estimation results
    df_gib = pd.read_csv(fp_gib, index_col = 0)
    df_fib = pd.read_csv(fp_fib, index_col = 0)
    df_par = pd.read_csv(fp_par, index_col = 0)

    # filter
    layer = QgsVectorLayer(fp_int, "temporary", "ogr")
    feats = [f for f in layer.getFeatures()]
    data = {}
    for f in tqdm(feats):
        dmd = 0
        dmd += df_gib.loc[f["uid"], "baseline (MWh)"]
        dmd += df_fib.loc[f["uid"], "baseline (MWh)"] * 0.9  # efficiency
        gfa = int(df_par.loc[f["uid"], "height"] / 3 + 1) * float(f["area"])
        if dmd <= 5e2 or float(f["ele"]) + float(f["nat"]) <= 5e2:
            continue
        if dmd >= 5e4 or float(f["ele"]) + float(f["nat"]) >= 5e4:
            continue
        if np.isclose(gfa, float(f["gfa"]), rtol = 0.2):
            if f["uid"] in data.keys():
                u1 = data[f["uid"]][1]
                u2 = data[f["uid"]][2]
                v1 = float(f["ele"]) + float(f["nat"])
                v2 = dmd
                if np.abs(v1 - v2) <= np.abs(u1 - u2):
                    data[f["uid"]] = [f["uid"], v1, v2]
            else:
                data[f["uid"]] = [
                    f["uid"], float(f["ele"]) + float(f["nat"]), 
                    dmd
                ]
    columns = ["uid", "benchmark (MWh)", "inference (MWh)"]
    df = pd.DataFrame(list(data.values()), columns = columns)
    df.to_csv(fp_out, index = False)

    # calculate the median relative error
    x_data = df["benchmark (MWh)"].values
    y_data = df["inference (MWh)"].values
    v = np.median([abs(x - y) / max(x, y) for x, y in zip(x_data, y_data)])
    print(f"Median relative error: {v:.2%}")


# ----------------------------------------------------------------------- #
# evaluate the results in London
def evaluate_london(config, args, processing, pqt):
    
    # get the arguments
    city = args.city
    # cn = next(tempfile._get_candidate_names())
    cn = "eval_london"  # for debugging
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_tmp = os.path.join(config.get("path", ".tmp"), "trash", cn)
    fp_src = os.path.join(
        config.get("path", ".tmp"), "download", "dataset", 
        "London_Building_Stock_Model", "LBSMv2_Kensington_and_Chelsea.csv"
    )
    fp_bld = os.path.join(
        fp_dir, "preparation", "geopackage", 
        "building.gpkg|layername=Royal_Borough_Of_Kensington_And_Chelsea"
    )
    fp_est = os.path.join(fp_dir, "estimation")
    fp_par = os.path.join(fp_est, "calibration", "parameter", 
                          "building_params_adjusted.csv")
    fp_agg = os.path.join(fp_est, "distillation", "aggregated")
    fp_gib = os.path.join(fp_agg, "GRID_indexed_by_building.csv")
    fp_fib = os.path.join(fp_agg, "FUEL_indexed_by_building.csv")
    fp_dmp = os.path.join(fp_dir, "evaluation", "accuracy")
    fp_out = os.path.join(fp_dmp, "comparison_result.csv")
    for f in [fp_tmp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print(f"{fp_out} already exists. Skip the evaluation.")
        return

    # load the benchmark data
    fp_pos = os.path.join(fp_tmp, "position.gpkg")
    if not os.path.exists(fp_pos):
        df_src = pd.read_csv(fp_src, index_col = 0)
        attrs, geoms = [], []
        for i in tqdm(range(len(df_src))):
            row = df_src.iloc[i]
            for x in ["total_floor_area_known", "energy_consumption_known"]:
                if row[x] == 0:
                    continue
            e, n = row["easting"], row["northing"]
            attr = {
                "gfa": row["total_floor_area"],
                "dmd": row["energy_consumption"],
                "mft": row["main_fuel_type"]
            }
            geom = QgsGeometry.fromPointXY(QgsPointXY(e, n))
            geom = pqt.convert_to_crs4326(geom, "EPSG:27700")
            attrs.append(attr)
            geoms.append(geom)
        pqt.layer_to_geopackage(
            pqt.create_layer_from_attr_geom(attrs, geoms, wkb = "Point"),
            fp_pos, crs = "EPSG:4326"
        )

    # intersection
    fp_int = os.path.join(fp_tmp, "intersection.gpkg")
    if not os.path.exists(fp_int):
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:intersection"
        para = {"INPUT": fp_pos, "OVERLAY": fp_bld, "OUTPUT": fp_int}
        processing.run(tool, para, feedback = feedback)
    
    # load the estimation results
    df_gib = pd.read_csv(fp_gib, index_col = 0)
    df_fib = pd.read_csv(fp_fib, index_col = 0)
    df_par = pd.read_csv(fp_par, index_col = 0)

    # filter
    layer = QgsVectorLayer(fp_int, "temporary", "ogr")
    feats = [f for f in layer.getFeatures()]
    data = {}
    for f in tqdm(feats):
        dmd = 0
        dmd += df_gib.loc[f["uid"], "baseline (MWh)"]
        dmd += df_fib.loc[f["uid"], "baseline (MWh)"] * 0.25  # to electricity equivalent
        gfa = int(df_par.loc[f["uid"], "height"] / 3 + 1) * float(f["area"])
        if dmd <= 2.5e1 or float(f["dmd"]) / 1e3 <= 2.5e1:
            continue
        if dmd >= 5.0e2 or float(f["dmd"]) / 1e3 >= 5.0e2:
            continue
        if np.isclose(gfa, float(f["gfa"]), rtol = 0.2):
            if f["uid"] in data.keys():
                u1 = data[f["uid"]][1]
                u2 = data[f["uid"]][2]
                v1 = float(f["dmd"])
                v2 = dmd
                if np.abs(v1 - v2) <= np.abs(u1 - u2):
                    data[f["uid"]] = [f["uid"], v1, v2]
            else:
                data[f["uid"]] = [f["uid"], float(f["dmd"]) / 1e3, dmd]
    columns = ["uid", "benchmark (MWh)", "inference (MWh)"]
    df = pd.DataFrame(list(data.values()), columns = columns)
    df.to_csv(fp_out, index = False)

    # calculate the median relative error
    x_data = df["benchmark (MWh)"].values
    y_data = df["inference (MWh)"].values
    v = np.median([abs(x - y) / max(x, y) for x, y in zip(x_data, y_data)])
    print(f"Median relative error: {v:.2%}")


# ----------------------------------------------------------------------- #
# evaluate the results in Melbourne
def evaluate_melbourne(config, args, processing, pqt):
    
    # get the arguments
    city = args.city
    # cn = next(tempfile._get_candidate_names())
    cn = "eval_melbourne"  # for debugging
    # set the path
    fp_src = os.path.join(
        config.get("path", ".tmp"), "download", "dataset", 
        "Melbourne_Property", "property-level-energy-consumption.geojson"
    )
    fp_tmp = os.path.join(config.get("path", ".tmp"), "trash", cn)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_bld = os.path.join(fp_dir, "preparation", "geopackage", 
                          "building.gpkg|layername=City_Of_Melbourne")
    fp_est = os.path.join(fp_dir, "estimation")
    fp_par = os.path.join(fp_est, "calibration", "parameter", 
                          "building_params_adjusted.csv")
    fp_agg = os.path.join(fp_est, "distillation", "aggregated")
    fp_res = os.path.join(fp_agg, "GRID_indexed_by_building.csv")
    fp_dmp = os.path.join(fp_dir, "evaluation", "accuracy")
    fp_out = os.path.join(fp_dmp, "comparison_result.csv")
    for f in [fp_tmp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print(f"{fp_out} already exists. Skip the evaluation.")
        return
    
    # define the distance-area calculator
    qda = QgsDistanceArea()
    qda.setEllipsoid("WGS84")
    
    # load the estimation results
    df_res = pd.read_csv(fp_res, index_col = 0)
    df_par = pd.read_csv(fp_par, index_col = 0)
    
    # intersection
    fp_int = os.path.join(fp_tmp, "intersection.gpkg")
    if not os.path.exists(fp_int):
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:intersection"
        para = {"INPUT": fp_src, "OVERLAY": fp_bld, "OUTPUT": fp_int}
        processing.run(tool, para, feedback = feedback)
    
    # retrieve the original property-level energy use and floor area
    layer = QgsVectorLayer(fp_int, "temporary", "ogr")
    feats = [f for f in layer.getFeatures()]
    property_original = {}
    for f in tqdm(feats):
        if f["floor_area"] <= 50:
            continue
        if qda.measureArea(f.geometry()) / float(f["area"]) <= 0.65:
            continue
        pid = str(int(f["property_id"]))
        dmd = df_res.loc[f["uid"], "baseline (MWh)"]
        gfa = int(df_par.loc[f["uid"], "height"] / 3 + 1) * float(f["area"])
        if pid not in property_original:
            property_original[pid] = {
                "bench": [f["total_2021"], f["floor_area"]], 
                "infer": []
            }
        property_original[pid]["infer"].append([dmd, gfa])
    
    # filter the properties
    data = []
    property_filtered = {}
    for pid, info in property_original.items():
        gfa_bench = info["bench"][1]
        gfa_infer = sum([x[1] for x in info["infer"]])
        if np.isclose(gfa_bench, gfa_infer, rtol = 0.2):
            property_filtered[pid] = info
            x = info["bench"][0]
            y = sum([x[0] for x in info["infer"]])
            if 15 < x < 150 and 15 < y < 150:
                data.append([pid, x, y])
    columns = ["property_id", "benchmark (MWh)", "inference (MWh)"]
    df = pd.DataFrame(data, columns = columns)
    df.to_csv(fp_out, index = False)

    # calculate the median relative error
    x_data = df["benchmark (MWh)"].values
    y_data = df["inference (MWh)"].values
    v = np.median([abs(x - y) / max(x, y) for x, y in zip(x_data, y_data)])
    print(f"Median relative error: {v:.2%}")


# ----------------------------------------------------------------------- #
# evaluate the results in New York
def evaluate_new_york(config, args, processing, pqt):
    
    # get the arguments
    city = args.city
    # cn = next(tempfile._get_candidate_names())
    cn = "eval_new_york"  # for debugging
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_tmp = os.path.join(config.get("path", ".tmp"), "trash", cn)
    fp_src = os.path.join(
        config.get("path", ".tmp"), "download", "dataset", 
        "NYC_Building_Energy_and_Water", 
        "NYC_Building_Energy_and_Water_Data.csv"
    )
    fp_pkg = os.path.join(
        config.get("path", ".tmp"), "download", "dataset", 
        "NYC_Building_Energy_and_Water", "NYC_Building.gpkg"
    )
    fp_bld = os.path.join(
        fp_dir, "preparation", "geopackage", 
        "complex.gpkg|layername=building_crs4326"
    )
    fp_est = os.path.join(fp_dir, "estimation")
    fp_par = os.path.join(fp_est, "calibration", "parameter", 
                          "building_params_adjusted.csv")
    fp_agg = os.path.join(fp_est, "distillation", "aggregated")
    fp_gib = os.path.join(fp_agg, "GRID_indexed_by_building.csv")
    fp_fib = os.path.join(fp_agg, "FUEL_indexed_by_building.csv")
    fp_dmp = os.path.join(fp_dir, "evaluation", "accuracy")
    fp_out = os.path.join(fp_dmp, "comparison_result.csv")
    for f in [fp_tmp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print(f"{fp_out} already exists. Skip the evaluation.")
        return
    
    # define the distance-area calculator
    qda = QgsDistanceArea()
    qda.setEllipsoid("WGS84")

    # create the position layer for intersection
    fp_pos = os.path.join(fp_tmp, "position.gpkg")
    if not os.path.exists(fp_pos):
        # get the building footprints
        layer = QgsVectorLayer(fp_pkg, "temporary", "ogr")
        feats = {}
        for f in tqdm(layer.getFeatures(), total = layer.featureCount()):
            feats[str(f["BIN"])] = f
        # load the benchmark data
        df_src = pd.read_csv(fp_src, index_col = 0, dtype = str)
        attrs, geoms = [], []
        for i in tqdm(range(len(df_src))):
            row = df_src.iloc[i]
            gfa = row["Property GFA - Calculated (Buildings) (ft²)"]
            use = row["Largest Property Use Type"]
            ele = row["Electricity - Weather Normalized Site Electricity Use (Grid and Onsite Renewables) (kWh)"]
            nat = row["Natural Gas - Weather Normalized Site Natural Gas Use (therms)"]
            uid = row["NYC Building Identification Number (BIN)"]
            if pd.isna(gfa) or pd.isna(use) or pd.isna(ele) or pd.isna(nat):
                continue
            if ele == "Not Available":
                continue
            if nat == "Not Available":
                continue
            if uid not in feats.keys():
                continue
            gfa = float(gfa.replace(",", "")) * 0.09290304  # m2
            ele = float(ele.replace(",", "")) * 0.001  # MWh
            nat = float(nat.replace(",", "")) * 0.029307107  # MWh
            attr = {"bin": uid, "use": use, "gfa": gfa, "ele": ele, "nat": nat}
            geom = feats[uid].geometry()
            attrs.append(attr)
            geoms.append(geom)
        # random sample 2000 points for debugging
        len_data = len(attrs)
        if len_data > 10000:
            idx = random.sample(range(len_data), 10000)
            attrs = [attrs[i] for i in idx]
            geoms = [geoms[i] for i in idx]
        pqt.layer_to_geopackage(
            pqt.create_layer_from_attr_geom(
                attrs, geoms, wkb = "MultiPolygon", crs = "EPSG:3857"
            ),
            fp_pos, crs = "EPSG:4326"
        )

    # intersection
    fp_int = os.path.join(fp_tmp, "intersection.gpkg")
    if not os.path.exists(fp_int):
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:intersection"
        para = {"INPUT": fp_pos, "OVERLAY": fp_bld, "OUTPUT": fp_int}
        processing.run(tool, para, feedback = feedback)
    
    # load the estimation results
    df_gib = pd.read_csv(fp_gib, index_col = 0)
    df_fib = pd.read_csv(fp_fib, index_col = 0)
    df_par = pd.read_csv(fp_par, index_col = 0)

    # retrieve the original property-level energy use and floor area
    layer = QgsVectorLayer(fp_int, "temporary", "ogr")
    feats = [f for f in layer.getFeatures()]
    data = {}
    for f in tqdm(feats):
        if qda.measureArea(f.geometry()) / float(f["area"]) <= 0.75:
            continue
        dmd = 0
        dmd += df_gib.loc[f["uid"], "baseline (MWh)"]
        dmd += df_fib.loc[f["uid"], "baseline (MWh)"] * 0.9
        if f["use"] != "Multifamily Housing":
            continue
        if df_par.loc[f["uid"]]["use_type"] != "residential":
            continue
        gfa = int(df_par.loc[f["uid"], "height"] / 3 + 1) * float(f["area"])
        if np.isclose(gfa, float(f["gfa"]), rtol = 0.2):
            if dmd <= 1e2 or float(f["ele"]) + float(f["nat"]) <= 1e2:
                continue
            if dmd >= 1e4 or float(f["ele"]) + float(f["nat"]) >= 1e4:
                continue
            if f["uid"] in data.keys():
                u1 = data[f["uid"]][1]
                u2 = data[f["uid"]][2]
                v1 = float(f["ele"]) + float(f["nat"])
                v2 = dmd
                if np.abs(v1 - v2) <= np.abs(u1 - u2):
                    data[f["uid"]] = [f["uid"], v1, v2]
            else:
                data[f["uid"]] = [
                    f["uid"], 
                    float(f["ele"]) + float(f["nat"]), 
                    dmd
                ]
    
    columns = ["uid", "benchmark (MWh)", "inference (MWh)"]
    df = pd.DataFrame(list(data.values()), columns = columns)
    df.to_csv(fp_out, index = False)

    # calculate the median relative error
    x_data = df["benchmark (MWh)"].values
    y_data = df["inference (MWh)"].values
    v = np.median([abs(x - y) / max(x, y) for x, y in zip(x_data, y_data)])
    print(f"Median relative error: {v:.2%}")


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "London",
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

    # modify system path
    import sys
    sys.path.append(config.get("qgis", "sys_plugins"))
    sys.path.append(config.get("qgis", "usr_plugins"))
    sys.path.append(os.path.join(config.get("path", "src"), "module"))
    
    # set temporary folder to store the intermediate files
    for v in ["TMP", "TEMP", "TMPDIR"]:
        os.environ[v] = config.get("qgis", "temp_dir")

    # set path to qgis install location
    QgsApplication.setPrefixPath(config.get("qgis", "app"), True)
    # create a reference to the QgsApplication without the GUI.
    qgis_app = QgsApplication([], False)
    # load providers
    qgis_app.initQgis()

    # load processing framework
    import processing
    from processing.core.Processing import Processing
    Processing.initialize()

    # import pyqgistool module
    import pyqgistool as pqt
    # import pandas after QGIS initialization
    import pandas as pd

    # main function
    evaluate_building_annually(config, args, processing, pqt)

    # remove the provider and layer registries from memory
    qgis_app.exitQgis()