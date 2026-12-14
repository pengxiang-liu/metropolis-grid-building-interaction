# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

import os
import configparser
import argparse
import shutil
import json
import sys
import pandas as pd

from qgis.core import *
from qgis.PyQt.QtCore import QMetaType


# ----------------------------------------------------------------------- #
# simulate each distinct expert in the order used by MUBEX
def main(config, args, processing, pqt):

    # get the arguments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_wsp = os.path.join(fp_dir, "evaluation", "accuracy", "workspace")
    fp_mub = os.path.join(fp_wsp, "mubex")
    fp_cea = os.path.join(fp_wsp, "cea")
    fp_epw = os.path.join(fp_cea, f"{city}_2023.epw")
    with open(os.path.join(fp_mub, "inference.json"), "r") as f:
        result = json.load(f)
    with open(os.path.join(fp_mub, "reference.json"), "r") as f:
        cluster = json.load(f)[str((result["ut"], result["cy"]))]

    for uid, attr in cluster["building"].items():
        i = cluster["uid"].index(uid)
        print(f"Simulating R{i}: {uid} ...", flush = True)
        fp_scn = os.path.join(fp_cea, f"R{i}")
        simulate_expert(config, city, processing, pqt, fp_scn, fp_epw,
                        uid, attr, result)


# ----------------------------------------------------------------------- #
# run a fresh ERA5 simulation for one building or the PT2 prototype
def simulate_expert(config, city, processing, pqt, fp_scn, fp_epw, uid,
                    attr, result):

    import ceaforge as cf

    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_arc = os.path.join(fp_dir, "preparation", "architecture", "typical")
    fp_exe = config.get("exec", "cea4")
    inputs = prepare_cea_inputs(fp_dir, fp_scn, uid, attr, result, processing, pqt)
    cea = cf.CEA4Wrapper(
        workspace = fp_scn, weather = fp_epw, database = fp_arc,
        executable = fp_exe, **inputs
    )
    scenario = cea.prepare_inputs()
    if uid == result["uid"]:
        configure_hkust_cooling_season(scenario["database"])

    # recompute radiation and occupancy with the 2023 weather
    pipeline = cea.build_workflow(what_if_name = "typical")
    pipeline = [step for step in pipeline if step.get("script") != "emissions"]
    fp_yml = cf.set_workflow(pipeline, os.path.join(fp_scn, "workflow.yml"))
    env = prepare_cea_environment(fp_exe, fp_scn)
    # share compiled functions without writing to the CEA installation
    env["NUMBA_CACHE_DIR"] = os.path.join(config.get("qgis", "temp_dir"), "numba")
    cf.run_workflow(fp_exe, fp_yml, env = env)
    cf.correct_final_energy(fp_scn, what_if_name = "typical")


# ----------------------------------------------------------------------- #
# prepare the CEA geometry and terrain inputs
def prepare_cea_inputs(fp_dir, fp_scn, uid, attr, result, processing, pqt):

    fp_pre = os.path.join(fp_dir, "preparation")
    fp_pkg = os.path.join(fp_pre, "geopackage", "complex.gpkg")
    fp_bld = os.path.join(fp_pre, "parameter", "building.csv")
    fp_dem = os.path.join(fp_dir, "collection", "elevation", "terrain.tif")
    fp_inp = os.path.join(fp_scn, "inputs")
    inputs = {
        "zone": os.path.join(fp_inp, "building-geometry", "zone.shp"),
        "surroundings": os.path.join(fp_inp, "building-geometry", "surroundings.shp"),
        "streets": os.path.join(fp_inp, "networks", "streets.shp"),
        "terrain": os.path.join(fp_inp, "topography", "terrain.tif"),
    }

    if uid == "PT2":
        from pipe.prepare.prototype import exp_geodata as geo

        # the prototype script imports pandas only in its entry point
        geo.pd = pd
        fp_ctr = os.path.join(fp_pre, "geopackage", "center.gpkg")
        fp_arc = os.path.join(fp_pre, "architecture")
        layer = QgsVectorLayer(fp_ctr, "center", "ogr")
        point, crs = geo.get_projected_center(layer)
        geo.create_terrain(processing, fp_dem, fp_inp, point, crs)
        geo.create_shapefile(pqt, fp_inp, fp_arc, point, crs, "typical",
                             result["ut"], result["cy"], 15, 30, 6)
        return inputs

    buildings = QgsVectorLayer(fp_pkg + "|layername=building_crs3857",
                               "buildings", "ogr")
    geom_zon = create_cea_zone(buildings, uid, attr, result, inputs["zone"], pqt)
    extent = geom_zon.boundingBox()
    extent.grow(50)
    extent_ter = create_cea_surroundings(
        buildings, geom_zon, extent, fp_bld, inputs["surroundings"], pqt
    )
    create_cea_streets(fp_pkg, extent, inputs["streets"], processing, pqt)
    create_cea_terrain(fp_dem, extent_ter, buildings.crs(), inputs["terrain"],
                       processing)
    return inputs


# ----------------------------------------------------------------------- #
# create the zone from the prepared building footprint
def create_cea_zone(buildings, uid, attr, result, fp_out, pqt):

    expr = QgsExpression.createFieldEqualityExpression("uid", uid)
    request = QgsFeatureRequest().setFilterExpression(expr)
    feature = next(buildings.getFeatures(request), None)
    if feature is None:
        raise ValueError(f"{uid} not found in {buildings.source()}")
    geom_zon = feature.geometry()
    attr = {
        "name": uid, "floors_ag": attr["floors_ag"], "floors_bg": attr["floors_bg"],
        "height_ag": int(attr["ht"]), "height_bg": attr["floors_bg"] * 3,
        "reference": "User - Input", "year": attr["year"],
        "const_type": "COM" + result["cy"].removeprefix("S"),
        "use_type1": result["ut"].upper(), "use_type1r": 1.0,
        "use_type2": "NONE", "use_type2r": 0.0,
        "use_type3": "NONE", "use_type3r": 0.0,
    }
    zone = create_input_layer(
        "MultiPolygon", {k: type(v) for k, v in attr.items()},
        [(geom_zon, list(attr.values()))]
    )
    pqt.layer_to_shapefile(zone, fp_out)
    return geom_zon


# ----------------------------------------------------------------------- #
# select surrounding buildings in the buffered zone extent
def create_cea_surroundings(buildings, geom_zon, extent, fp_bld, fp_out, pqt):

    request = QgsFeatureRequest().setFilterRect(extent)
    request.setFlags(Qgis.FeatureRequestFlag.ExactIntersect)
    heights = pd.read_csv(fp_bld, usecols = ["uid", "height"], index_col = "uid")
    heights = heights["height"].fillna(6)
    extent_ter = geom_zon.boundingBox()
    rows = []
    for f in buildings.getFeatures(request):
        geom = f.geometry()
        if geom.intersects(geom_zon):
            continue
        floors = max(int(heights.loc[f["uid"]] / 3), 1)
        rows.append((geom, [f["uid"], floors, floors * 3, "User - Input"]))
        extent_ter.combineExtentWith(geom.boundingBox())
    surroundings = create_input_layer(
        "MultiPolygon", {"name": str, "floors_ag": int, "height_ag": int,
                         "REFERENCE": str}, rows
    )
    pqt.layer_to_shapefile(surroundings, fp_out)
    return extent_ter


# ----------------------------------------------------------------------- #
# clip the street network to the same extent
def create_cea_streets(fp_pkg, extent, fp_out, processing, pqt):

    mask = create_input_layer("Polygon", {},
                              [(QgsGeometry.fromRect(extent), [])])
    clipped = processing.run("native:clip", {
        "INPUT": fp_pkg + "|layername=road_crs3857",
        "OVERLAY": mask, "OUTPUT": "memory:"
    })["OUTPUT"]
    streets = create_input_layer("MultiLineString", {"Id": str}, [
        (f.geometry(), [f"S{i:05d}"])
        for i, f in enumerate(clipped.getFeatures(), 1)
    ])
    pqt.layer_to_shapefile(streets, fp_out)


# ----------------------------------------------------------------------- #
# clip the terrain around the zone and surrounding buildings
def create_cea_terrain(fp_dem, extent, crs, fp_out, processing):

    extent.grow(100)
    terrain = QgsRasterLayer(fp_dem, "terrain")
    tr = QgsCoordinateTransform(crs, terrain.crs(), QgsProject.instance())
    extent = QgsReferencedRectangle(
        tr.transformBoundingBox(extent), terrain.crs()
    )
    os.makedirs(os.path.dirname(fp_out), exist_ok = True)
    processing.run("gdal:cliprasterbyextent", {
        "INPUT": fp_dem, "PROJWIN": extent, "OUTPUT": fp_out
    })


# ----------------------------------------------------------------------- #
# set all-year cooling in the HKUST scenario copy of the database
def configure_hkust_cooling_season(fp_dbs):

    fp_typ = os.path.join(
        fp_dbs, "ARCHETYPES", "CONSTRUCTION", "CONSTRUCTION_TYPES.csv"
    )
    types = pd.read_csv(fp_typ, dtype = str, keep_default_na = False)
    selected = types["const_type"].eq("COM5")
    if selected.sum() != 1:
        raise ValueError(f"Expected one COM5 construction type in {fp_typ}")

    # CEA requires non-overlapping heating and cooling seasons.
    fields = ["hvac_heat_starts", "hvac_heat_ends",
              "hvac_cool_starts", "hvac_cool_ends"]
    types.loc[selected, fields] = ["00|00", "00|00", "01|01", "31|12"]
    types.to_csv(fp_typ, index = False)


# ----------------------------------------------------------------------- #
# isolate the scenario configuration and Windows GIS libraries
def prepare_cea_environment(fp_exe, fp_scn):

    env = os.environ.copy()
    env["USERPROFILE" if os.name == "nt" else "HOME"] = os.path.abspath(fp_scn)
    if os.name == "nt":
        fp_exe = shutil.which(fp_exe) or fp_exe
        fp_cea = os.path.dirname(os.path.dirname(os.path.abspath(fp_exe)))
        fp_win = env.get("SystemRoot", r"C:\Windows")
        fp_lib = os.path.join(fp_cea, "Library")
        env["PATH"] = os.pathsep.join([
            os.path.join(fp_lib, "bin"), os.path.join(fp_cea, "Scripts"), fp_cea,
            os.path.join(fp_win, "System32"), fp_win,
        ])
        env["GDAL_DATA"] = os.path.join(fp_lib, "share", "gdal")
        env["PROJ_DATA"] = os.path.join(fp_lib, "share", "proj")
        for key in ["GDAL_DRIVER_PATH", "PROJ_LIB"]:
            env.pop(key, None)
    return env


# ----------------------------------------------------------------------- #
# create a projected CEA input layer
def create_input_layer(wkb, fields, rows):
    layer = QgsVectorLayer(f"{wkb}?crs=EPSG:3857", "temporary", "memory")
    provider = layer.dataProvider()
    types = {str: QMetaType.Type.QString, int: QMetaType.Type.Int,
             float: QMetaType.Type.Double}
    provider.addAttributes([
        QgsField(name, type = types[dtype], len = 250 if dtype is str else 0)
        for name, dtype in fields.items()
    ])
    layer.updateFields()
    features = []
    for geom, attrs in rows:
        feature = QgsFeature(layer.fields())
        feature.setGeometry(geom)
        feature.setAttributes(attrs)
        features.append(feature)
    provider.addFeatures(features)
    layer.updateExtents()
    return layer


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        choices = ["Hong_Kong"], help = "city name")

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
    sys.path.append(config.get("path", "src"))
    sys.path.append(os.path.join(config.get("path", "src"), "module"))
    sys.path.append(config.get("qgis", "sys_plugins"))
    sys.path.append(config.get("qgis", "usr_plugins"))
    from pyqgistool import shutdown_qgis

    # initialize QGIS once for all experts
    for v in ["TMP", "TEMP", "TMPDIR"]:
        os.environ[v] = config.get("qgis", "temp_dir")
    QgsApplication.setPrefixPath(config.get("qgis", "app"), True)
    qgis_app = QgsApplication([], False)
    try:
        qgis_app.initQgis()
        import processing
        from processing.core.Processing import Processing
        Processing.initialize()
        import pyqgistool as pqt

        # main function
        main(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
