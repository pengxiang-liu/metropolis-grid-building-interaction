# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script collects the auxiliary building data for Melbourne, Australia: 
- City of Melbourne (CoM) data portal
- Vicmap dataset
- Microsoft buildings dataset
"""

import os
import configparser
import argparse
import requests
import time
import subprocess
import shutil

from qgis.core import *
from tqdm import tqdm
from zipfile import ZipFile
from util_bing import download_bing_map_tile
from util_download import tqdm_downloader
from util_format import align_format


# ----------------------------------------------------------------------- #
# download the City of Melbourne building datasets
def download_buildings_com(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_dld = os.path.join(config.get("path", ".tmp"), "download",
                          "municipality", city, "Buildings (CoM)")
    fp_wsp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "auxiliary", city)
    fp_dmp = os.path.join(fp_wsp, "inputs")
    for f in [fp_dld, fp_wsp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # download the building footprint and information datasets
    datasets = {
        "footprint": "2023-building-footprints",
        "info": "buildings-with-name-age-size-accessibility-and-bicycle-facilities"
    }
    domain = "https://data.melbourne.vic.gov.au"
    params = {"lang": "en", "timezone": "Asia%2FShanghai"}
    for name, target in datasets.items():
        fp_exp = os.path.join(fp_dld, f"building_{name}_com.geojson")
        fp_out = os.path.join(fp_dmp, f"building_{name}_com.gpkg")
        # skip if the file already exists
        if os.path.exists(fp_out):
            print(f"The CoM building {name} file already exists.")
            continue
        # download the building dataset
        url = f"{domain}/api/explore/v2.1/catalog/datasets/{target}"
        url += "/exports/geojson?" 
        url += "&".join([f"{k}={v}" for k, v in params.items()])
        if not os.path.exists(fp_exp):
            tqdm_downloader(url, fp_exp)
        # convert the GeoJSON file to GeoPackage
        if name == "footprint":
            layer = QgsVectorLayer(fp_exp, "temporary", "ogr")
            attrs, geoms = [], []
            for f in layer.getFeatures():
                if f["footprint_type"] != "Structure":
                    continue
                attr = dict(zip(f.fields().names(), f.attributes()))
                if f.geometry().isMultipart():
                    for p in f.geometry().asMultiPolygon():
                        geom = QgsGeometry.fromMultiPolygonXY([p])
                        attrs.append(attr)
                        geoms.append(geom)
                else:
                    attrs.append(attr)
                    geoms.append(f.geometry())
            pqt.layer_to_geopackage(
                pqt.create_layer_from_attr_geom(attrs, geoms),
                fp_out
            )
        else:
            cmd = ["ogr2ogr", "-f", "GPKG", fp_out, fp_exp]
            subprocess.run(cmd, check = True)


# ----------------------------------------------------------------------- #
# download the VICMAP building polygons and points
def download_buildings_vicmap(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_dld = os.path.join(config.get("path", ".tmp"), "download",
                          "municipality", args.city, "Buildings (Vicmap)")
    fp_wsp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "auxiliary", city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_bnd = os.path.join(fp_dir, "collection", "boundary")
    fp_cit = os.path.join(fp_bnd, f"{city}.geojson")
    fp_dmp = os.path.join(fp_wsp, "inputs")
    for f in [fp_dld, fp_wsp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # dataset identifiers for building polygons and points
    identifier = {
        "building_footprint_vicmap": ["building_polygon", 7],
        "building_info_vicmap": ["building_point", 6]
    }
    # download the building polygon and point shapefiles
    url = "https://services-ap1.arcgis.com/P744lA0wf4LlBZ84/arcgis/rest/" \
          "services/Vicmap_Features_of_Interest/FeatureServer/createReplica"
    for fn, [layer, layer_id] in identifier.items():
        fp_exp = os.path.join(fp_dld, fn)
        fp_zip = os.path.join(fp_exp, f"{layer}.zip")
        fp_lyr = os.path.join(fp_exp, layer)
        fp_pkg = os.path.join(fp_exp, f"{layer}.gpkg")
        fp_out = os.path.join(fp_dmp, f"{fn}.gpkg")
        if os.path.exists(fp_out):
            print(f"The Vicmap {layer} file already exists.")
            continue
        if not os.path.exists(fp_zip):
            response = requests.post(url, data = {
                "f": "json", "replicaName": layer, "layers": layer_id,
                "syncModel": "none", "dataFormat": "shapefile",
                "transportType": "esriTransportTypeUrl", "async": "true"})
            response.raise_for_status()
            status_url = response.json()["statusUrl"]
            while True:
                response = requests.get(status_url, params = {"f": "json"})
                response.raise_for_status()
                result = response.json()
                if result["status"] == "Completed":
                    break
                if result["status"] == "Failed":
                    raise RuntimeError(result)
                time.sleep(5)
            tqdm_downloader(result["resultUrl"], fp_zip)
        if not os.path.exists(fp_lyr):
            with ZipFile(fp_zip, "r") as zip_ref:
                zip_ref.extractall(fp_lyr)
        for i in os.listdir(fp_lyr):
            if i.endswith(".shp"):
                fp_shp = os.path.join(fp_lyr, i)
                break
        if not os.path.exists(fp_pkg):
            cmd = ["ogr2ogr", "-f", "GPKG", "-t_srs", "EPSG:4326", 
                   fp_pkg, fp_shp]
            subprocess.run(cmd, check = True)
        # convert the GeoJSON file to GeoPackage
        if fn == "building_footprint_vicmap":
            layer_cit = QgsVectorLayer(fp_cit, "temporary", "ogr")
            layer_pkg = QgsVectorLayer(fp_pkg, "temporary", "ogr")
            admin_bnd = layer_cit.getFeature(0).geometry()
            total_pkg = layer_pkg.featureCount()
            attrs, geoms = [], []
            for f in tqdm(layer_pkg.getFeatures(), total = total_pkg):
                attr = dict(zip(f.fields().names(), f.attributes()))
                temp = []
                if f.geometry().isMultipart():
                    for p in f.geometry().asMultiPolygon():
                        temp.append(QgsGeometry.fromMultiPolygonXY([p]))
                else:
                    temp.append(f.geometry())
                for geom in temp:
                    if geom.intersects(admin_bnd):
                        attrs.append(attr)
                        geoms.append(geom)
            pqt.layer_to_geopackage(
                pqt.create_layer_from_attr_geom(attrs, geoms),
                fp_out, crs = "EPSG:4326"
            )
        else:
            feedback = pqt.setup_progress_bar_feedback()
            tool = "native:extractbylocation"
            para = {"INPUT": fp_pkg, "PREDICATE": [6], "INTERSECT": fp_cit,
                    "OUTPUT": fp_out}
            processing.run(tool, para, feedback = feedback)


# ----------------------------------------------------------------------- #
# download the Microsoft building footprints
def download_buildings_microsoft(config, args, processing, pqt):

    # get the argument
    city = args.city
    hv = f"{args.spacing}x{args.spacing}"
    # set the path
    fp_dld = os.path.join(config.get("path", ".tmp"), "download",
                          "municipality", args.city, "Buildings (Microsoft)")
    fp_wsp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "auxiliary", city)
    fp_csv = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_msb = os.path.join(fp_dld, "dataset-links.csv")
    fp_map = os.path.join(fp_dld, "map_tiles")
    fp_vec = os.path.join(fp_dld, "vectors")
    fp_bnd = os.path.join(fp_dir, "collection", "boundary")
    fp_cit = os.path.join(fp_bnd, f"{city}.geojson")
    fp_net = os.path.join(fp_bnd, "fishnet", f"fishnet_{hv}_crs4326.gpkg")
    fp_mer = os.path.join(fp_vec, "ms_buildings_merge.gpkg")
    fp_val = os.path.join(fp_vec, "ms_buildings_validate.gpkg")
    fp_dmp = os.path.join(fp_wsp, "inputs")
    fp_out = os.path.join(fp_dmp, "building_footprint_microsoft.gpkg")
    for f in [fp_dld, fp_map, fp_vec, fp_wsp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    # skip if the file already exists
    if os.path.exists(fp_out):
        print("The Microsoft building footprints file already exists.")
        return

    # get location
    df_csv = pd.read_csv(fp_csv)
    df_row = df_csv[df_csv["city_ascii"] == city].iloc[0]
    location = df_row["country/region"].replace(" ", "")
    # load the layer and get the features
    layer_pkg = QgsVectorLayer(fp_net, "temporary", "ogr")
    feats_pkg = {f.attributeMap()["zone_id"]: f.geometry().boundingBox()
                 for f in layer_pkg.getFeatures()}
    # download the Microsoft building footprints
    layers = download_bing_map_tile(location, feats_pkg, fp_map, fp_msb)

    # merge the GeoPackage files into one
    if not os.path.exists(fp_mer):
        print("Merging Microsoft building footprints...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:mergevectorlayers"
        para = {
            "LAYERS": layers,
            "CRS": QgsCoordinateReferenceSystem("EPSG:4326"),
            "ADD_SOURCE_FIELDS": False,
            "OUTPUT": fp_mer
        }
        processing.run(tool, para, feedback = feedback)

    # validate the merged GeoPackage file
    if not os.path.exists(fp_val):
        print("Validating building geometries...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:checkvalidity"
        para = {"INPUT_LAYER": fp_mer, "METHOD": 2, "VALID_OUTPUT": fp_val}
        processing.run(tool, para, feedback = feedback)

    # extract the features that intersect with the city boundary
    if not os.path.exists(fp_out):
        print("Extracting building features within the city boundary...")
        layer_cit = QgsVectorLayer(fp_cit, "temporary", "ogr")
        layer_val = QgsVectorLayer(fp_val, "temporary", "ogr")
        admin_bnd = layer_cit.getFeature(0).geometry()
        total_val = layer_val.featureCount()
        attrs, geoms = [], []
        for f in tqdm(layer_val.getFeatures(), total = total_val):
            attr, temp = f.attributeMap(), []
            if f.geometry().isMultipart():
                for p in f.geometry().asMultiPolygon():
                    temp.append(QgsGeometry.fromMultiPolygonXY([p]))
            else:
                temp.append(f.geometry())
            for geom in temp:
                if geom.intersects(admin_bnd):
                    attrs.append(attr)
                    geoms.append(geom)
        pqt.layer_to_geopackage(
            pqt.create_layer_from_attr_geom(attrs, geoms),
            fp_out, crs = "EPSG:4326"
        )


# ----------------------------------------------------------------------- #
# download the Melbourne housing market data
def download_housing_market(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_dld = os.path.join(config.get("path", ".tmp"), "download",
                          "municipality", args.city, "Melbourne Housing Market")
    fp_wsp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "auxiliary", city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_bnd = os.path.join(fp_dir, "collection", "boundary")
    fp_cit = os.path.join(fp_bnd, f"{city}.geojson")
    fp_zip = os.path.join(fp_dld, "melbourne_housing_market.zip")
    fp_csv = os.path.join(fp_dld, "melbourne_housing_market.csv")
    fp_dmp = os.path.join(fp_wsp, "inputs")
    fp_out = os.path.join(fp_dmp, "melbourne_housing_market.gpkg")
    for f in [fp_dld, fp_wsp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # download the Melbourne housing market dataset
    domain = "https://ndownloader.figshare.com"
    target = "33032540/versions/1"
    url = f"{domain}/articles/{target}"
    if not os.path.exists(fp_zip):
        tqdm_downloader(url, fp_zip)
    # extract the CSV file from the ZIP archive
    if not os.path.exists(fp_csv):
        with ZipFile(fp_zip, "r") as zip_ref:
            namelist = zip_ref.namelist()
            for i in namelist:
                if i == "Melbourne_housing_FULL.csv":
                    zip_ref.extract(i, fp_dld)
                    os.rename(os.path.join(fp_dld, i), fp_csv)
                    break

    # convert the CSV file to GeoPackage
    if not os.path.exists(fp_out):
        layer_cit = QgsVectorLayer(fp_cit, "temporary", "ogr")
        admin_bnd = layer_cit.getFeature(0).geometry()
        attrs, geoms = [], []
        df_csv = pd.read_csv(fp_csv)
        for _, row in tqdm(df_csv.iterrows()):
            if not pd.isna(row["YearBuilt"]):
                lon, lat = row["Longtitude"], row["Lattitude"]
                attr = {"year_built": int(row["YearBuilt"])}
                geom = QgsGeometry.fromPointXY(QgsPointXY(lon, lat))
                if admin_bnd.contains(geom):
                    attrs.append(attr)
                    geoms.append(geom)
        pqt.layer_to_geopackage(
            pqt.create_layer_from_attr_geom(attrs, geoms, wkb = "Point"),
            fp_out, crs = "EPSG:4326"
        )


# ----------------------------------------------------------------------- #
# match the coordinates of footprints and attributes geographically
def match_coordinates(config, args, processing, pqt):

    # get the argument
    city = args.city
    threshold = args.threshold
    # set the path
    fp_wsp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "collection", "auxiliary", city)
    fp_bfc = os.path.join(fp_wsp, "inputs", "building_footprint_com.gpkg")
    fp_bfv = os.path.join(fp_wsp, "inputs", "building_footprint_vicmap.gpkg")
    fp_bfm = os.path.join(fp_wsp, "inputs", "building_footprint_microsoft.gpkg")
    fp_bic = os.path.join(fp_wsp, "inputs", "building_info_com.gpkg")
    fp_biv = os.path.join(fp_wsp, "inputs", "building_info_vicmap.gpkg")
    fp_mhm = os.path.join(fp_wsp, "inputs", "melbourne_housing_market.gpkg")
    fp_dmp = os.path.join(fp_wsp, "intermediates")
    fp_icv = os.path.join(fp_dmp, "step1_intersect_bfc_bfv.gpkg")
    fp_icm = os.path.join(fp_dmp, "step2_intersect_bfc_bfm.gpkg")
    fp_ivm = os.path.join(fp_dmp, "step3_intersect_bfv_bfm.gpkg")
    fp_mer = os.path.join(fp_dmp, "step4_merge.gpkg")
    fp_ctr = os.path.join(fp_dmp, "step5_centroid.gpkg")
    fp_mat = os.path.join(fp_dmp, "step6_allocation.gpkg")
    fp_out = os.path.join(fp_wsp, "building.gpkg")
    for f in [fp_wsp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    # skip the process if the file already exists
    if os.path.exists(fp_out):
        print("Building footprint-attribute matching completed.")
        return

    # define distance-area measurement
    qda = QgsDistanceArea()
    qda.setEllipsoid("WGS84")

    # intersection of building polygons
    if not os.path.exists(fp_icv):
        print("Step [1/6]: Intersecting building polygons...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:intersection"
        para = {"INPUT": fp_bfc, "OVERLAY": fp_bfv, "OUTPUT": fp_icv}
        processing.run(tool, para, feedback = feedback)
    if not os.path.exists(fp_icm):
        print("Step [2/6]: Intersecting building polygons...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:intersection"
        para = {"INPUT": fp_bfc, "OVERLAY": fp_bfm, "OUTPUT": fp_icm}
        processing.run(tool, para, feedback = feedback)
    if not os.path.exists(fp_ivm):
        print("Step [3/6]: Intersecting building polygons...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:intersection"
        para = {"INPUT": fp_bfv, "OVERLAY": fp_bfm, "OUTPUT": fp_ivm}
        processing.run(tool, para, feedback = feedback)

    # merge the building polygons and resolve overlaps
    if not os.path.exists(fp_mer):
        print("Step [4/6]: Merging building polygons...")
        # load the building point layer
        layer_bfc = QgsVectorLayer(fp_bfc, "temporary", "ogr")
        layer_bfv = QgsVectorLayer(fp_bfv, "temporary", "ogr")
        layer_bfm = QgsVectorLayer(fp_bfm, "temporary", "ogr")
        layer_icv = QgsVectorLayer(fp_icv, "temporary", "ogr")
        layer_icm = QgsVectorLayer(fp_icm, "temporary", "ogr")
        layer_ivm = QgsVectorLayer(fp_ivm, "temporary", "ogr")
        # black list
        black_bfv = set([f["fid_2"] for f in layer_icv.getFeatures()])
        black_bfm = set([f["fid_2"] for layer in [layer_icm, layer_ivm] 
                         for f in layer.getFeatures()])
        # template for the attributes
        template = {}
        for layer in [layer_bfc, layer_bfv, layer_bfm]:
            for f in layer.fields().names():
                if f != "fid":
                    assert f not in template, f"Duplicate field: {f}"
                    template[f] = ""
        # create a new layer to store the features
        attrs, geoms = [], []
        for layer in [layer_bfc, layer_bfv, layer_bfm]:
            for f in tqdm(layer.getFeatures(), total = layer.featureCount()):
                if layer == layer_bfv and f["fid"] in black_bfv:
                    continue
                if layer == layer_bfm and f["fid"] in black_bfm:
                    continue
                temp = template.copy()
                for k, v in f.attributeMap().items():
                    if k != "fid":
                        temp[k] = v
                attrs.append(temp)
                geoms.append(f.geometry())
        # save the features to a new GeoPackage file
        pqt.layer_to_geopackage(
            pqt.create_layer_from_attr_geom(attrs, geoms),
            fp_mer
        )

    # get the centroids of the merged building polygons
    if not os.path.exists(fp_ctr):
        print("Step [5/6]: Getting centroids of building polygons...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:centroids"
        para = {"INPUT": fp_mer, "ALL_PARTS": False, "OUTPUT": fp_ctr}
        processing.run(tool, para, feedback = feedback)

    # match the coordinates of building footprints and attributes
    if not os.path.exists(fp_mat):
        print("Step [6/6]: Matching building footprints and attributes...")
        layer_mer = QgsVectorLayer(fp_mer, "temporary", "ogr")
        layer_ctr = QgsVectorLayer(fp_ctr, "temporary", "ogr")
        layer_bic = QgsVectorLayer(fp_bic, "temporary", "ogr")
        layer_biv = QgsVectorLayer(fp_biv, "temporary", "ogr")
        layer_mhm = QgsVectorLayer(fp_mhm, "temporary", "ogr")
        index_bic = QgsSpatialIndex(layer_bic.getFeatures())
        index_biv = QgsSpatialIndex(layer_biv.getFeatures())
        index_mhm = QgsSpatialIndex(layer_mhm.getFeatures())
        count_ctr = layer_ctr.featureCount()
        attrs, geoms = [], []
        for f_ctr in tqdm(layer_ctr.getFeatures(), total = count_ctr):
            attr_ctr, geom_ctr = f_ctr.attributeMap(), f_ctr.geometry()
            pt_ctr = geom_ctr.asPoint()
            temp = {"type": "", "year": "", "height": ""}
            ht = attr_ctr["structure_extrusion"]
            if ht is not None and ht != "":
                temp["height"] = round(float(ht), 1)
            ut = attr_ctr["feature_ty"]
            if ut is not None and ut != "" and ut != "building":
                temp["type"] = ut
            # find the nearest building information feature
            neighbors_bic = index_bic.nearestNeighbor(pt_ctr, 1)
            if neighbors_bic != []:
                f_bic = layer_bic.getFeature(neighbors_bic[0])
                attr_bic, geom_bic = f_bic.attributeMap(), f_bic.geometry()
                pt_bic = geom_bic.asPoint()
                if qda.measureLine(pt_ctr, pt_bic) <= threshold:
                    ut = attr_bic["predominant_space_use"]
                    if ut is not None and ut != "":
                        temp["type"] = ut
                    cy = attr_bic["construction_year"]
                    if cy is not None and cy != "":
                        temp["year"] = str(int(cy))
                    ht = attr_bic["number_of_floors_above_ground"]
                    if ht is not None and ht != "":
                        temp["height"] = round(float(ht) * 3.0, 1)
            # find the nearest building point feature
            neighbors_biv = index_biv.nearestNeighbor(pt_ctr, 1)
            if neighbors_biv != []:
                f_biv = layer_biv.getFeature(neighbors_biv[0])
                attr_biv, geom_biv = f_biv.attributeMap(), f_biv.geometry()
                pt_biv = geom_biv.asPoint()
                if qda.measureLine(pt_ctr, pt_biv) <= threshold:
                    ut = attr_biv["feature_type"]
                    if ut is not None and ut != "" and ut != "building":
                        if temp["type"] == "":
                            temp["type"] = ut
            # find the nearest housing market feature
            neighbors_mhm = index_mhm.nearestNeighbor(pt_ctr, 1)
            if neighbors_mhm != []:
                f_mhm = layer_mhm.getFeature(neighbors_mhm[0])
                attr_mhm, geom_mhm = f_mhm.attributeMap(), f_mhm.geometry()
                pt_mhm = geom_mhm.asPoint()
                if qda.measureLine(pt_ctr, pt_mhm) <= threshold:
                    cy = attr_mhm["year_built"]
                    if cy is not None and cy != "":
                        if temp["year"] == "":
                            temp["year"] = str(int(cy))
            # append the attributes and geometry
            attrs.append(temp)
            geoms.append(layer_mer.getFeature(f_ctr.id()).geometry())
        pqt.layer_to_geopackage(
            pqt.create_layer_from_attr_geom(attrs, geoms),
            fp_mat, crs = "EPSG:4326"
        )

    # copy the final output to the target folder
    shutil.copy(fp_mat, fp_out)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Melbourne",
                        help = "city name")
    parser.add_argument("--spacing", type = int, default = 1000,
                        help = "H/V spacing of each cell in meters")
    parser.add_argument("--threshold", type = int, default = 20,
                        help = "threshold for location matching (m)")
    parser.add_argument("--num_workers", type = int, default = 4,
                        help = "number of workers for parallel processing")
    
    # parse the arguments and return
    args = parser.parse_args()
    return args


# ----------------------------------------------------------------------- #
# main function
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
        # import pandas after QGIS initialization
        import pandas as pd
        # import geopandas after QGIS initialization
        import geopandas as gpd

        # main function
        if args.city in ["Melbourne"]:
            download_buildings_com(config, args, processing, pqt)
            download_buildings_vicmap(config, args, processing, pqt)
            download_buildings_microsoft(config, args, processing, pqt)
            download_housing_market(config, args, processing, pqt)
            match_coordinates(config, args, processing, pqt)
            align_format(config, args, processing, pqt)
        else:
            print(f"{args.city} is not supported.")
    finally:
        shutdown_qgis(qgis_app)
