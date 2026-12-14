# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script calculates the natural boundary for each city.
"""

import os
import configparser
import argparse
import logging
import shutil
import sys
import time

from qgis.core import *
from qgis.PyQt.QtCore import qFormatLogMessage, qInstallMessageHandler
from contextlib import contextmanager


# ----------------------------------------------------------------------- #
@contextmanager
def quiet_quickosm():
    """Silence QuickOSM logs during a synchronous run"""
    logger = logging.getLogger("QuickOSM")
    was_disabled = logger.disabled

    def qt_message_handler(message_type, context, message):
        if message.startswith("content-type missing in HTTP POST,"):
            return
        if message.startswith("Logged critical:") and "QuickOSM" in message:
            return
        if previous_handler is not None:
            previous_handler(message_type, context, message)
        else:
            sys.stderr.write(
                qFormatLogMessage(message_type, context, message) + "\n"
            )

    previous_handler = qInstallMessageHandler(qt_message_handler)
    logger.disabled = True
    try:
        yield
    finally:
        logger.disabled = was_disabled
        qInstallMessageHandler(previous_handler)


# ----------------------------------------------------------------------- #
# main function
def cal_natural_boundary(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "collection", "boundary", city)
    fp_csv = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_out = os.path.join(fp_tmp, "boundary_remove_ocean_area.gpkg")
    for f in [fp_tmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print("Natural boundary data have already been collected.")
        return
    
    # read the city info
    df_csv = pd.read_csv(fp_csv)
    df_row = df_csv[df_csv["city_ascii"] == city].iloc[0]

    # workflow
    download_necessary_data(config, processing, pqt, df_row, fp_tmp)
    retain_major_area(config, processing, pqt, df_row, fp_tmp)
    remove_water_area(config, processing, pqt, df_row, fp_tmp)
    remove_ocean_area(config, processing, pqt, df_row, fp_tmp)


# ----------------------------------------------------------------------- #
# download necessary data
def download_necessary_data(config, processing, pqt, df_row, fp_tmp):
    """
    Download OSM data for the specified city and save it to a temporary
    directory. The data is downloaded using the QuickOSM plugin in QGIS.
    """
    # get info
    city = df_row["city_ascii"]
    geocode_area = df_row["geocode_area"]
    
    # run query ([key, value] pairs)
    query_info = [
        ["boundary", "administrative"], 
        ["boundary", "local_authority"],
        ["boundary", "political"],
        ["boundary", "place"],
        ["natural", "coastline"],
        ["natural", "water"]
    ]
    for key, val in query_info:
        fp_out = os.path.join(fp_tmp, f"{key}_{val}.gpkg")
        download_by_area(processing, geocode_area, key, val, fp_out)
        time.sleep(5)


# ----------------------------------------------------------------------- #
# download by area
def download_by_area(processing, geocode_area, key, val, fp_out):
    """Download one OSM query with silent logging and retries."""
    total_attempts = 0
    while True:
        try:
            with quiet_quickosm():
                processing.run("quickosm:downloadosmdatainareaquery", {
                    'KEY': key,
                    'VALUE': val,
                    'TYPE_MULTI_REQUEST': '',
                    'AREA': geocode_area,
                    'TIMEOUT': 25,
                    'SERVER': 'https://overpass-api.de/api/interpreter',
                    'FILE': fp_out
                }, feedback = QgsProcessingFeedback(False))
            break
        except Exception:
            time.sleep(2 * (total_attempts + 1))
            total_attempts += 1
            if total_attempts >= 10:
                raise ValueError("Max attempts reached.")


# ----------------------------------------------------------------------- #
# retain central area
def retain_major_area(config, processing, pqt, df_row, fp_tmp):
    """
    Select the core area of the city based on the administrative boundary
    and the city center coordinates.
    """
    # get info
    city = df_row["city_ascii"]
    admin_level = df_row["admin_level"]
    lon = df_row["lon"]
    lat = df_row["lat"]
    # set path
    fp_brm = os.path.join(fp_tmp, "boundary_retain_major_area.gpkg")

    # setup distance area calculator
    qda = QgsDistanceArea()
    qda.setEllipsoid("WGS84")

    # extract by osm_id
    match city:
        case _ if city in ["Paris"]:
            fn = "boundary_local_authority"
        case _ if city in ["Melbourne"]:
            fn = "boundary_place"
        case _:
            fn = "boundary_administrative"
    tp = "multipolygons"
    fp_bax = os.path.join(fp_tmp, f"{fn}.gpkg|layername={fn}_{tp}")
    fp_bmp = os.path.join(fp_tmp, "boundary_multipolygons.gpkg")
    vlayer = QgsVectorLayer(fp_bax, "temporary", "ogr")
    features = [f for f in vlayer.getFeatures() 
                if str(f["osm_id"]) == str(df_row["osm_id"])]
    assert len(features) == 1, "Fail to find target feature!"
    # create layer from features
    pqt.layer_to_geopackage(
        pqt.create_layer_from_features(features, wkb = "MultiPolygon"), 
        output_path = fp_bmp, crs = "EPSG:4326"
    )
    
    # multi-part to single-parts
    fp_bms = os.path.join(fp_tmp, "boundary_multipolygons_single.gpkg")
    processing.run("native:multiparttosingleparts", {
        'INPUT': fp_bmp, 
        'OUTPUT': fp_bms
    })

    # select the ones within the range of the city center
    vlayer = QgsVectorLayer(fp_bms, "temporary", "ogr")
    features = []
    for f in vlayer.getFeatures():
        pt1 = f.geometry().centroid().asPoint()
        pt2 = QgsPointXY(lon, lat)
        distance = qda.measureLine(pt1, pt2)
        if distance <= 1e5:  # 100 km
            features.append(f)
    assert len(features) is not None, "Fail to find target feature!"
    pqt.layer_to_geopackage(
        pqt.create_layer_from_features(features, wkb = "MultiPolygon"), 
        output_path = fp_brm, crs = "EPSG:4326"
    )


# ----------------------------------------------------------------------- #
# remove water area
def remove_water_area(config, processing, pqt, df_row, fp_tmp):

    # get info
    city = df_row["city_ascii"]
    # set the output path
    fp_brm = os.path.join(fp_tmp, "boundary_retain_major_area.gpkg")
    fp_brw = os.path.join(fp_tmp, "boundary_remove_water_area.gpkg")
    
    # check the existence of necessary files
    for i in ["natural_water.gpkg"]:
        for j in ["multipolygons"]:
            fp = os.path.join(fp_tmp, f"{i}|layername={i[:-5]}_{j}")
            vl = QgsVectorLayer(fp, "temporary", "ogr")
            if not vl.isValid():
                shutil.copy(fp_brm, fp_brw)
                return
    
    # setup water id
    water_ids = {
        "New_York": ["r1845135", "r2389521", "r2389611"], # Hudson River
        "Toronto": ["r1206310"],  # Lake Ontario
    }
    
    # get external water area
    fn = "natural_water"
    fp_nwm = os.path.join(fp_tmp, f"{fn}.gpkg|layername={fn}_multipolygons")
    fp_nwd = os.path.join(fp_tmp, "natural_water_difference.gpkg")
    fp_nwf = os.path.join(fp_tmp, "natural_water_filtered.gpkg")
    processing.run("native:difference", {
        'INPUT': fp_nwm,
        'OVERLAY': fp_brm,
        'OUTPUT': fp_nwd
    })
    layer_nwd = QgsVectorLayer(fp_nwd, "temporary", "ogr")
    layer_nwm = QgsVectorLayer(fp_nwm, "temporary", "ogr")
    feats_nwd = [f for f in layer_nwd.getFeatures()]
    feats_nwm = [f for f in layer_nwm.getFeatures()]
    attrs, geoms = [], []
    for f_nwd in feats_nwd:
        attr_nwd, geom_nwd = f_nwd.attributeMap(), f_nwd.geometry()
        f = feats_nwm[int(attr_nwd["fid"]) - 1]
        attr_nwm, geom_nwm = f.attributeMap(), f.geometry()
        assert attr_nwd["full_id"] == attr_nwm["full_id"], "Error!"
        if city in water_ids and attr_nwm["full_id"] in water_ids[city]:
            attrs.append(attr_nwm)
            geoms.append(geom_nwm)
    if len(attrs) != 0 and len(geoms) != 0:
        pqt.layer_to_geopackage(
            pqt.create_layer_from_attr_geom(attrs, geoms),
            output_path = fp_nwf, crs = "EPSG:4326"
        )
        # remove external water area
        processing.run("native:difference", {
            'INPUT': fp_brm,
            'OVERLAY': fp_nwf,
            'OUTPUT': fp_brw
        })
    else:
        shutil.copy(fp_brm, fp_brw)


# ----------------------------------------------------------------------- #
# remove ocean area
def remove_ocean_area(config, processing, pqt, df_row, fp_tmp):

    # set the output path
    fp_brw = os.path.join(fp_tmp, "boundary_remove_water_area.gpkg")
    fp_bro = os.path.join(fp_tmp, "boundary_remove_ocean_area.gpkg")
    
    # check the existence of necessary files
    for i in ["natural_coastline.gpkg"]:
        for j in ["lines", "multipolygons"]:
            fp = os.path.join(fp_tmp, f"{i}|layername={i[:-5]}_{j}")
            vl = QgsVectorLayer(fp, "temporary", "ogr")
            if not vl.isValid():
                shutil.copy(fp_brw, fp_bro)
                return
    
    # setup distance area calculator
    qda = QgsDistanceArea()
    qda.setEllipsoid("WGS84")
    
    # dissolve coastline
    fn = "natural_coastline"
    fp_ncl = os.path.join(fp_tmp, f"{fn}.gpkg|layername={fn}_lines")
    fp_ncd = os.path.join(fp_tmp, "natural_coastline_dissolved.gpkg")
    processing.run("native:dissolve", {
        'INPUT': fp_ncl, 
        'FIELD': [], 
        'OUTPUT': fp_ncd
    })

    # dissolve coastline
    fn = "natural_coastline"
    fp_ncl = os.path.join(fp_tmp, f"{fn}.gpkg|layername={fn}_lines")
    fp_ncd = os.path.join(fp_tmp, "natural_coastline_dissolved.gpkg")
    processing.run("native:dissolve", {
        'INPUT': fp_ncl, 
        'FIELD': [], 
        'OUTPUT': fp_ncd
    })

    # split with lines
    fp_bsp = os.path.join(fp_tmp, "boundary_splitted.gpkg")
    processing.run("native:splitwithlines", {
        'INPUT': fp_brw, 
        'LINES': fp_ncd, 
        'OUTPUT': fp_bsp
    })

    # re-project to EPSG:3857
    fp_bsc = os.path.join(fp_tmp, "boundary_splitted_crs3857.gpkg")
    processing.run("native:reprojectlayer", {
        'INPUT': fp_bsp, 
        'TARGET_CRS': 'EPSG:3857', 
        'OUTPUT': fp_bsc
    })

    # fix geometry validity
    fp_bsv = os.path.join(fp_tmp, "boundary_splitted_valid.gpkg")
    processing.run("native:fixgeometries", {
        'INPUT': fp_bsc, 
        'METHOD': 1,
        'OUTPUT': fp_bsv
    })

    # random points in polygons
    fp_rpo = os.path.join(fp_tmp, "random_points.gpkg")
    processing.run("native:randompointsinpolygons", {
        'INPUT': fp_bsv,
        'POINTS_NUMBER': 25,
        'MIN_DISTANCE': 0,
        'MIN_DISTANCE_GLOBAL': 0,
        'MAX_TRIES_PER_POINT': 10,
        'SEED': None,
        'INCLUDE_POLYGON_ATTRIBUTES': False,
        'OUTPUT':fp_rpo
    })

    # export OSM basemap
    fp_map = os.path.join(fp_tmp, "map_basic.tif")
    vlayer = QgsVectorLayer(fp_bsv, "temporary", "ogr")
    extent = vlayer.extent()
    height, width = extent.height(), extent.width()
    h, w = int(height / 20), int(width / 20)  # 20 m per pixel
    pqt.export_basemap(extent, fp_map, "OSM Standard", h, w)

    # get the RGB values of sampled points
    fp_rgb = os.path.join(fp_tmp, "random_points_rgb.gpkg")
    processing.run("native:rastersampling", {
        'INPUT': fp_rpo, 
        'RASTERCOPY': fp_map, 
        'COLUMN_PREFIX': 'SAMPLE_',
        'OUTPUT': fp_rgb
    })

    # join attributes by location
    fp_rpj = os.path.join(fp_tmp, "random_points_joined.gpkg")
    processing.run("native:joinattributesbylocation", {
        'INPUT': fp_rgb,
        'PREDICATE': [5],  # are within
        'JOIN': fp_bsv,
        'JOIN_FIELDS': [],
        'METHOD': 0,
        'DISCARD_NONMATCHING': False,
        'PREFIX': '',
        'OUTPUT': fp_rpj
    })

    # check ocean points
    ocean_rgb = [170, 211, 223]
    layer_rpj = QgsVectorLayer(fp_rpj, "temporary", "ogr")
    feats = [f for f in layer_rpj.getFeatures()]
    check = {}
    ratio = {}
    for f in feats:
        attr, geom = f.attributeMap(), f.geometry()
        key = attr["fid_2"]
        rgb = [attr[f"SAMPLE_{i}"] for i in range(1, 4)]
        if key is not None:
            if key not in check:
                check[key] = []
            check[key].append(rgb == ocean_rgb)
    for k, v in check.items():
        ratio[k] = sum(v) / len(v)
    
    # remove boundaries with too many ocean points
    fp_bno = os.path.join(fp_tmp, "boundary_no_ocean.gpkg")
    vlayer = QgsVectorLayer(fp_bsp, "temporary", "ogr")
    features = []
    for k, v in ratio.items():
        if v <= 0.35:
            features.append(vlayer.getFeature(k))
    assert len(features) > 0, "No features left after filtering!"
    pqt.layer_to_geopackage(
        pqt.create_layer_from_features(features, wkb = "MultiPolygon"), 
        fp_bno
    )

    # polygonize coastline lines
    fn = "natural_coastline"
    fp_ncl = os.path.join(fp_tmp, f"{fn}.gpkg|layername={fn}_lines")
    fp_ncp = os.path.join(fp_tmp, f"{fn}_polygonized.gpkg")
    processing.run("native:polygonize", {
        'INPUT': fp_ncl,
        'OUTPUT': fp_ncp
    })

    # merge coastline polygons
    fn = "natural_coastline"
    fp_ncm = os.path.join(fp_tmp, f"{fn}.gpkg|layername={fn}_multipolygons")
    fp_bnm = os.path.join(fp_tmp, "boundary_no_ocean_merged.gpkg")
    processing.run("native:mergevectorlayers", {
        'LAYERS': [fp_bno, fp_ncp, fp_ncm], 
        'OUTPUT': fp_bnm
    })

    # remove the 'path' column
    fp_bdr = os.path.join(fp_tmp, "boundary_no_ocean_dropped.gpkg")
    processing.run("native:deletecolumn", {
        'INPUT':fp_bnm, 
        'COLUMN':['path'], 
        'OUTPUT': fp_bdr
    })

    # remove islands outside of extent or with small area
    fp_bsi = os.path.join(fp_tmp, "boundary_simplified.gpkg")
    layer_bdr = QgsVectorLayer(fp_bdr, "temporary", "ogr")
    layer_brw = QgsVectorLayer(fp_brw, "temporary", "ogr")
    count = layer_bdr.featureCount()
    bound = layer_brw.extent()
    limit = 1e6 if count <= 50 else 1e4  # threshold for area
    feats = []
    for f in layer_bdr.getFeatures():
        if qda.measureArea(f.geometry()) >= limit:
            if bound.contains(f.geometry().centroid().asPoint()):
                feats.append(f)
    assert len(feats) > 0, "No features left after filtering!"
    pqt.layer_to_geopackage(
        pqt.create_layer_from_features(feats, wkb = "MultiPolygon"), 
        fp_bsi
    )

    # dissolve boundaries
    processing.run("native:dissolve", {
        'INPUT': fp_bsi, 
        'FIELD': [], 
        'OUTPUT': fp_bro
    })


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--spacing", type = int, default = 1000,
                        help = "H/V spacing of each cell in meters")
    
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

        # load processing framework and add the quickosm provider
        import processing
        from QuickOSM.quick_osm_processing.provider import Provider
        provider = Provider()
        QgsApplication.processingRegistry().addProvider(provider)
        from processing.core.Processing import Processing
        Processing.initialize()

        # import pyqgistool module
        import pyqgistool as pqt
        # import pandas after QGIS initialization
        import pandas as pd

        # main function
        cal_natural_boundary(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
