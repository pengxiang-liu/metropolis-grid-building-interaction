# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script processes the building data and outputs as a geopackage file.
"""

import os
import configparser
import argparse
import shutil
import json
import re

from qgis.core import *
from tqdm import tqdm
from util_vector import building_osm, building_tdt, building_msb


# ----------------------------------------------------------------------- #
# main function
def create_building(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "preparation", "building", city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_bnd = os.path.join(fp_dir, "collection", "boundary", "district")
    fp_dmp = os.path.join(fp_dir, "preparation", "geopackage")
    fp_out = os.path.join(fp_dmp, "building.gpkg")
    for f in [fp_tmp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print("Geopackage data for building have already been prepared.")
        return

    # refactor the city-scale layers
    refactor_osm_layers(config, args, processing, pqt)
    # process each district
    districts = [i.split(".")[0] for i in os.listdir(fp_bnd)]
    layers = []
    for n, d in enumerate(districts):
        print(f"Processing district - {d} ({n + 1}/{len(districts)}):")
        proc_building_overlap(config, args, processing, pqt, d)
        proc_place_intersection(config, args, processing, pqt, d)
        proc_property_info(config, args, processing, pqt, d)
        fp = os.path.join(fp_tmp, "workspaces", d, f"{d}.gpkg")
        layers.append(fp)
    
    # package the data into a single geopackage file
    print("Packaging the data into a single geopackage file ...")
    feedback = pqt.setup_progress_bar_feedback()
    tool = "native:package"
    para = {"LAYERS": layers, "OUTPUT": fp_out, "OVERWRITE": True,
            "SAVE_STYLES": False, "SAVE_METADATA": False}
    processing.run(tool, para, feedback = feedback)


# ----------------------------------------------------------------------- #
# refactor the city-scale layers
def refactor_osm_layers(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "preparation", "building", city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_osm = os.path.join(fp_dir, "collection", "osm")
    fp_geo = os.path.join(fp_osm, "geofabrik")
    fp_ovp = os.path.join(fp_osm, "overpass")
    fp_dmp = os.path.join(fp_tmp, "layers")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # function to detect the year information from a string
    def detect_year(x):
        four_digits = re.findall(r'\d{4}', x)
        years = [i for i in four_digits if 1000 <= int(i) <= 2030]
        if len(years) >= 1:
            return str(max([int(i) for i in years]))
        else:
            return ""

    # define the layer names to be refactored
    filenames = ["area_of_interest", "building", "land_use", 
                 "place_of_worship", "traffic", "transport"]
    # iterate over the layers and refactor the attributes
    for name in filenames:
        # set the path
        fp_msg = os.path.join(fp_ovp, f"{name}")
        fp_pkg = os.path.join(fp_geo, f"{name}.gpkg")
        fp_out = os.path.join(fp_dmp, f"{name}.gpkg")
        if os.path.exists(fp_out):
            continue
        
        # load the overpass information
        info = {}
        for i in tqdm(os.listdir(fp_msg)):
            assert i.endswith(".json"), "Invalid file: {}".format(i)
            fp = os.path.join(fp_msg, i)
            with open(fp, "r", encoding = 'utf-8') as f:
                temp = json.load(f)
                for k, v in temp.items():
                    assert "tags" in v.keys(), "Error: tags not found."
                    if "start_date" in v["tags"].keys():
                        x = v["tags"]["start_date"]
                        if not x.isdigit() or len(x) != 4:
                            v["tags"]["start_date"] = detect_year(x)
                    # merge the tags and type information
                    info.update({k[1:]: v["tags"] | {"full_id": k}})
        
        # refactor the geofabrik information
        vlayer = QgsVectorLayer(fp_pkg, "temporary", "ogr")
        attrs, geoms = [], []
        fields = vlayer.fields().names()[1:]
        for f in tqdm(vlayer.getFeatures(), total = vlayer.featureCount()):
            attr = {k: f[k] if f[k] is not None else "" for k in fields}
            tags = info[attr["osm_id"]]
            keys = ["full_id"]
            if name == "building":
                keys += ["location"]
                keys += ["building", "building:use"]
                keys += ["start_date", "opening_date", "construction_date", 
                         "open_date", "year_of_construction"]
                keys += ["height", "building:levels"]
            else:
                keys += ["start_date"]
            for k in keys:
                attr[k] = tags.get(k, "")
            attrs.append(attr)
            geoms.append(f.geometry())
        
        # export the refactored layer as a new geopackage file
        pqt.layer_to_geopackage(
            pqt.create_layer_from_attr_geom(attrs, geoms),
            fp_out, crs = "EPSG:4326"
        )


# ----------------------------------------------------------------------- #
# process the building data with overlaps between OSM and TDT/MSB
def proc_building_overlap(config, args, processing, pqt, d):

    # get the argument
    city = args.city
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "preparation", "building", city)
    fp_dmp = os.path.join(fp_tmp, "workspaces", d, "overlap")
    fp_osm = os.path.join(fp_dmp, "building_osm.gpkg")
    fp_tdt = os.path.join(fp_dmp, "building_tdt.gpkg")
    fp_msb = os.path.join(fp_dmp, "building_msb.gpkg")
    fp_int = os.path.join(fp_dmp, "building_intersected.gpkg")
    fp_out = os.path.join(fp_dmp, "building_updated.gpkg")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        return

    # retrieve the building information from OSM, TDT and MSB
    if not os.path.exists(fp_osm):
        building_osm(config, args, pqt).retrieve(d, fp_osm)
    if not os.path.exists(fp_tdt):
        building_tdt(config, args, pqt).retrieve(d, fp_tdt)
    if not os.path.exists(fp_msb):
        building_msb(config, args, pqt).retrieve(d, fp_msb)

    # resolve overlaps between OSM and TDT/MSB
    if os.path.exists(fp_tdt) or os.path.exists(fp_msb):
        match (fp_tdt, fp_msb):
            case _ if os.path.exists(fp_tdt) and not os.path.exists(fp_msb):
                fp_app = fp_tdt
            case _ if os.path.exists(fp_msb) and not os.path.exists(fp_tdt):
                fp_app = fp_msb
            case _:
                raise Exception("Error!")
        if not os.path.exists(fp_int):
            feedback = pqt.setup_progress_bar_feedback()
            tool = "native:intersection"
            para = {'INPUT': fp_app, 'OVERLAY': fp_osm, 'OUTPUT': fp_int}
            processing.run(tool, para, feedback = feedback)
        # OSM data
        layer_osm = QgsVectorLayer(fp_osm, "temporary", "ogr")
        attrs, geoms = [], []
        fields = layer_osm.fields().names()[1:]
        for f in layer_osm.getFeatures():
            attrs.append(dict(zip(fields, f.attributes()[1:])))
            geoms.append(f.geometry())
        # TDT/MSB data
        layer_app = QgsVectorLayer(fp_app, "temporary", "ogr")
        layer_int = QgsVectorLayer(fp_int, "temporary", "ogr")
        origin_ids = set(f["uid"] for f in layer_app.getFeatures())
        common_ids = set(f["uid"] for f in layer_int.getFeatures())
        diff = origin_ids - common_ids
        for f in layer_app.getFeatures():
            if f["uid"] in diff:
                attrs.append(dict(zip(fields, f.attributes()[1:])))
                geoms.append(f.geometry())
        # output
        pqt.layer_to_geopackage(
            pqt.create_layer_from_attr_geom(attrs, geoms),
            fp_out, crs = "EPSG:4326"
        )
    else:
        shutil.copy(fp_osm, fp_out)


# ----------------------------------------------------------------------- #
# process the building data with intersection between building and places
def proc_place_intersection(config, args, processing, pqt, d):

    # get the argument
    city = args.city
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "preparation", "building", city)
    fp_lyr = os.path.join(fp_tmp, "layers")
    fp_wsp = os.path.join(fp_tmp, "workspaces", d)
    fp_bld = os.path.join(fp_wsp, "overlap", "building_updated.gpkg")
    fp_dmp = os.path.join(fp_wsp, "intersection")
    fp_out = os.path.join(fp_dmp, "building_updated.gpkg")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        return
    
    # load the building layer
    layer_bld = QgsVectorLayer(fp_bld, "temporary", "ogr")
    feats_bld = {}
    fields = layer_bld.fields().names()[1:]
    for f in layer_bld.getFeatures():
        feats_bld[f["uid"]] = {
            "attr": dict(zip(fields, f.attributes()[1:])),
            "geom": f.geometry()
        }

    # define the layer names to be intersected
    filenames = ["area_of_interest", "land_use", "place_of_worship", 
                 "traffic", "transport"]
    # iterate over the layers and intersect with building
    mapping = {"use_type": "fclass", "construction_year": "start_date"}
    for name in filenames:
        # set the path
        fp_ovl = os.path.join(fp_lyr, f"{name}.gpkg")
        fp_exp = os.path.join(fp_dmp, f"building & {name}.gpkg")
        # intersect the building layer with the place layer
        if not os.path.exists(fp_exp):
            feedback = pqt.setup_progress_bar_feedback()
            tool = "native:intersection"
            para = {'INPUT': fp_bld, 'OVERLAY': fp_ovl, 'OUTPUT': fp_exp}
            processing.run(tool, para, feedback = feedback)
        layer = QgsVectorLayer(fp_exp, "temporary", "ogr")
        for f in layer.getFeatures():
            attr = feats_bld[f["uid"]]["attr"]
            for k, v in mapping.items():
                if attr[k] == "" and f[v] != "":
                    feats_bld[f["uid"]]["attr"][k] = "#" + f[v]
    # output
    attrs, geoms = [], []
    for k in feats_bld.keys():
        attrs.append(feats_bld[k]["attr"])
        geoms.append(feats_bld[k]["geom"])
    pqt.layer_to_geopackage(
        pqt.create_layer_from_attr_geom(attrs, geoms),
        fp_out, crs = "EPSG:4326"
    )


# ----------------------------------------------------------------------- #
# process the building data with queried property information
def proc_property_info(config, args, processing, pqt, d):

    # get the argument
    city = args.city
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "preparation", "building", city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_ppt = os.path.join(fp_dir, "collection", "osm", "property")
    fp_wsp = os.path.join(fp_tmp, "workspaces", d)
    fp_int = os.path.join(fp_wsp, "intersection")
    fp_bld = os.path.join(fp_int, "building_updated.gpkg")
    fp_dmp = os.path.join(fp_wsp, "property")
    fp_upd = os.path.join(fp_dmp, "building_updated.gpkg")
    fp_out = os.path.join(fp_wsp, f"{d}.gpkg")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        return
    
    # define the distance-area calculator
    qda = QgsDistanceArea()
    qda.setEllipsoid("WGS84")

    # retrieve the building information from the queried results
    info = {}
    for task in ["construction_year", "use_type", "height"]:
        info[task] = {}
        fp = os.path.join(fp_ppt, "building", f"building - {task}.json")
        with open(fp, "r", encoding = 'utf-8') as f:
            temp = json.load(f)
            for k, v in temp.items():
                info[task].update({k: v})
    
    # update building information with the queried data
    layer_bld = QgsVectorLayer(fp_bld, "temporary", "ogr")
    feats_bld = {}
    fields = layer_bld.fields().names()[1:]
    for f in layer_bld.getFeatures():
        attr, geom = dict(zip(fields, f.attributes()[1:])), f.geometry()
        # get the queried information
        osm_id = attr["uid"].split("_")[1][1:]
        for k in ["construction_year", "use_type", "height"]:
            if attr[k] == "" and osm_id in info[k].keys():
                attr[k] = "~" + info[k][osm_id]["data"]
        # update the attributes and geometry
        feats_bld[f["uid"]] = {"attr": attr, "geom": geom}

    # update building information with the place information
    filenames = ["area_of_interest", "land_use", "place_of_worship"]
    for name in filenames:
        fp_msg = os.path.join(fp_ppt, "place", f"{name} - start_date.json")
        fp_pkg = os.path.join(fp_int, f"building & {name}.gpkg")
        # load the place information
        with open(fp_msg, "r", encoding = 'utf-8') as f:
            info = json.load(f)
        layer = QgsVectorLayer(fp_pkg, "temporary", "ogr")
        for f in layer.getFeatures():
            attr = feats_bld[f["uid"]]["attr"]
            for k in ["construction_year"]:
                if attr[k] == "" and f["osm_id"] in info.keys():
                    attr[k] = "~" + info[f["osm_id"]]["data"]

    # export the updated building layer as a new geopackage file
    attrs, geoms = [], []
    for k in feats_bld.keys():
        attrs.append(feats_bld[k]["attr"])
        geoms.append(feats_bld[k]["geom"])
    pqt.layer_to_geopackage(
        pqt.create_layer_from_attr_geom(attrs, geoms),
        fp_upd, crs = "EPSG:4326"
    )

    # final output with area threshold filter
    attrs, geoms = [], []
    for k in feats_bld.keys():
        if qda.measureArea(feats_bld[k]["geom"]) >= args.area_threshold:
            attrs.append(feats_bld[k]["attr"])
            geoms.append(feats_bld[k]["geom"])
    pqt.layer_to_geopackage(
        pqt.create_layer_from_attr_geom(attrs, geoms),
        fp_out, crs = "EPSG:4326"
    )


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--spacing", type = int, default = 1000,
                        help = "H/V spacing of each cell in meters")
    parser.add_argument("--area_threshold", type = float, default = 10,
                        help = "area threshold of building footprints")
    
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
    create_building(config, args, processing, pqt)

    # remove the provider and layer registries from memory
    qgis_app.exitQgis()