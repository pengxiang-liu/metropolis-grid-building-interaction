# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script processes the power data and outputs as a geopackage file.
"""

import os
import re
import configparser
import argparse

from qgis.core import *
from tqdm import tqdm


# ----------------------------------------------------------------------- #
# main function
def create_power(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "preparation", "power", city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_src = os.path.join(fp_dir, "collection", "power")
    fp_dmp = os.path.join(fp_dir, "preparation", "geopackage")
    fp_out = os.path.join(fp_dmp, "power.gpkg")
    for f in [fp_tmp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print("Geopackage data for power have already been prepared.")
        return
    
    # process the generator and line data
    layers = []
    for i in ["generator", "line"]:
        exec(f"process_power_{i}(config, args, processing, pqt)")
        layers.append(os.path.join(fp_tmp, f"{i}.gpkg"))
    
    # package the layers into a single geopackage file
    print("Packaging the data into a single geopackage file ...")
    feedback = pqt.setup_progress_bar_feedback()
    tool = "native:package"
    para = {"LAYERS": layers, "OUTPUT": fp_out, "OVERWRITE": True,
            "SAVE_STYLES": False, "SAVE_METADATA": False}
    processing.run(tool, para, feedback = feedback)


# ----------------------------------------------------------------------- #
# process the power generator data
def process_power_generator(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "preparation", "power", city)
    fp_pow = os.path.join(config.get("path", "misc"), "power")
    fp_tec = os.path.join(fp_pow, "technology.xlsx")
    fp_eco = os.path.join(fp_pow, "economic.xlsx")
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_col = os.path.join(fp_dir, "collection")
    fp_bnd = os.path.join(fp_col, "boundary", f"{city}.geojson")
    fp_wri = os.path.join(fp_col, "power", "wri")
    fp_gen = os.path.join(fp_wri, "global_power_plant_database.gpkg")
    fp_out = os.path.join(fp_tmp, "generator.gpkg")
    for f in [fp_tmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # read the reference data
    reference = {}
    for fp in [fp_tec, fp_eco]:
        fn = os.path.basename(fp).split(".")[0]
        wb = pd.read_excel(fp, sheet_name = None)
        reference[fn] = {}
        for sheet_name, df in wb.items():
            if sheet_name == "Sources":
                continue
            for i in range(len(df)):
                for j in range(len(df.columns)):
                    df.iat[i, j] = extract_data(df.iloc[i, j])
            reference[fn][sheet_name] = df.astype(float)

    # read the geopackage data
    layer_gen = QgsVectorLayer(fp_gen, "temporary", "ogr")
    layer_bnd = QgsVectorLayer(fp_bnd, "temporary", "ogr")
    admin_boundary = layer_bnd.getFeature(0).geometry()
    
    # create the dataframe
    attrs, geoms = [], []
    for f in layer_gen.getFeatures():
        k = f["source"].title()
        if k not in reference["technology"] and k not in reference["economic"]:
            continue
        df_tec = reference["technology"][k]
        df_eco = reference["economic"][k]
        cap_uid = float(f["capacity"].split(" ")[0])
        cap_tec = df_tec["Capacity (MW)"].values
        cap_eco = df_eco["Capacity (MW)"].values
        idx_tec = (abs(cap_tec - cap_uid)).argmin()
        idx_eco = (abs(cap_eco - cap_uid)).argmin()
        tec = df_tec.iloc[idx_tec]
        eco = df_eco.iloc[idx_eco]
        attrs.append({
            "uid": f["uid"],
            "lon": f.geometry().asPoint().x(),
            "lat": f.geometry().asPoint().y(),
            "inside": admin_boundary.intersects(f.geometry()),
            "fuel": f["source"],
            "capacity (MW)": cap_uid,
            "p_min (p.u.)": tec["Minimum output (MW)"] / cap_tec[idx_tec],
            "p_max (p.u.)": tec["Maximum output (MW)"] / cap_tec[idx_tec],
            "min_ut (h)": tec["Minimum start-up time (h)"],
            "min_dt (h)": tec["Minimum shut-down time (h)"],
            "max_ru (p.u./min)": float(tec["Maximum ramping limit (% of capacity/min)"]) / 100,
            "max_rd (p.u./min)": float(tec["Maximum ramping limit (% of capacity/min)"]) / 100,
            "annual_on_off": tec["Annual on-off cycles/year"],
            "carbon_intensity (tCO2/MWh)": tec["Carbon intensity (tCO2/MWh)"],
            "cost ($/MWh)": eco[f"{city} ($/MWh)"],
        })
        geoms.append(f.geometry())

    # export the refactored layer as a new geopackage file
    pqt.layer_to_geopackage(
        pqt.create_layer_from_attr_geom(attrs, geoms, wkb = "Point"),
        fp_out, crs = "EPSG:4326"
    )


# ----------------------------------------------------------------------- #
# process the power line data
def process_power_line(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "preparation", "power", city)
    fp_ref = os.path.join(config.get("path", "misc"), "power",
                          "transmission.xlsx")
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_col = os.path.join(fp_dir, "collection")
    fp_bnd = os.path.join(fp_col, "boundary", f"{city}.geojson")
    fp_osm = os.path.join(fp_col, "power", "quickosm")
    fp_pkg = os.path.join(fp_osm, "line.gpkg|layername=line_lines")
    fp_dif = os.path.join(fp_tmp, "line_difference.gpkg")
    fp_out = os.path.join(fp_tmp, "line.gpkg")
    for f in [fp_tmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # read the reference data
    reference = {}
    df = pd.read_excel(fp_ref, sheet_name = "Lines")
    for i in range(len(df)):
        for j in range(len(df.columns)):
            df.iat[i, j] = extract_data(df.iloc[i, j])
    reference["line"] = df.astype(float)
    
    # difference
    feedback = pqt.setup_progress_bar_feedback()
    tool = "native:difference"
    para = {"INPUT": fp_pkg, "OVERLAY": fp_bnd, "OUTPUT": fp_dif}
    processing.run(tool, para, feedback = feedback)

    # create the dataframe
    layer = QgsVectorLayer(fp_dif, "temporary", "ogr")
    attrs, geoms = [], []
    for f in layer.getFeatures():
        if f["voltage"] == None:
            continue
        df = reference["line"]
        circuit = 1 if f["cables"] == None else int(float(f["cables"].split(";")[0]) / 3)
        voltage_uid = float(f["voltage"].split(";")[0]) / 1000
        voltage_ref = df["Voltage (kV)"].values
        idx = (abs(voltage_ref - voltage_uid)).argmin()
        attrs.append({
            "uid": "osm_way_" + str(f["osm_id"]),
            "circuit": circuit,
            "voltage (kV)": voltage_uid,
            "capacity (MW)": df.iloc[idx]["Capacity (MW)"] * circuit,
        })
        geoms.append(f.geometry())
    
    # export the refactored layer as a new geopackage file
    if len(attrs) > 0 and len(geoms) > 0:
        pqt.layer_to_geopackage(
            pqt.create_layer_from_attr_geom(
                attrs, geoms, wkb = "MultiLineString"
            ),
            fp_out, crs = "EPSG:4326"
        )
    else:
        pqt.layer_to_geopackage(
            pqt.create_empty_layer(), 
            fp_out, crs = "EPSG:4326"
        )


# ----------------------------------------------------------------------- #
# extract pattern
def extract_data(text):
    """
    Support formats:
    - everything1 (everything2) [everything3]
    - everything1 [everything2] 
    """
    pattern = r"^(.*?)\s*(?:\((.*?)\))?\s*(?:\[(.*?)\])?$"
    matches = re.match(pattern, text)
    if matches:
        return matches.group(1).strip()
    else:
        raise ValueError(f"Failed to extract pattern from text: {text}")


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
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
    create_power(config, args, processing, pqt)

    # remove the provider and layer registries from memory
    qgis_app.exitQgis()