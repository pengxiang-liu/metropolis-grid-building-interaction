# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script downloads the satellite imagery for the city.
"""

import os
import configparser
import argparse
import tempfile
import shutil
import json
import numpy as np
import cv2 as cv

from qgis.core import *


# ----------------------------------------------------------------------- #
# process footprint
def process_footprint(config, args, processing, pqt):

    # get the arguments
    city = args.city
    img_shape = args.img_shape.split("x")
    batch = args.batch
    map_feature = args.map_feature
    h, w = int(img_shape[0]), int(img_shape[1])
    cn = next(tempfile._get_candidate_names())
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "trash", cn)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_geo = os.path.join(fp_pre, "geopackage")
    fp_pkg = os.path.join(fp_geo, "complex.gpkg|layername=building_crs3857")
    fp_dmp = os.path.join(fp_pre, "imagery", "footprint", map_feature)
    fp_jsn = os.path.join(fp_pre, "imagery", "metadata.json")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # load the property file
    with open(fp_jsn, "r") as f:
        metadata = json.load(f)

    # export the imagery
    layer_zone = QgsVectorLayer(fp_pkg, "temporary", "ogr")
    for uid in batch:
        # get the information from image metadata
        meta = metadata[uid]
        # create temporary layer for single building
        f = layer_zone.getFeature(int(meta["index"]) + 1)
        assert f.attributeMap()["uid"] == uid, "The uid is not matched."
        layer_temp = pqt.create_layer_from_features([f])
        # get the extent
        extent = get_extent(pqt, meta)
        # export the footprint
        if map_feature == "building":
            pqt.layer_to_image(
                layer_temp, os.path.join(fp_dmp, f"{uid}.png"),
                extent = extent, h = h, w = w
            )
        if map_feature == "block":
            pqt.layer_to_image(
                layer_zone, os.path.join(fp_dmp, f"{uid}.png"),
                extent = extent, h = h, w = w
            )
        if map_feature == "highlight":
            # set the path for block and building images
            fp_fbk = os.path.join(fp_dmp, "..", "block", f"{uid}.png")
            fp_fbd = os.path.join(fp_dmp, "..", "building", f"{uid}.png")
            assert os.path.exists(fp_fbk), "No block image found."
            assert os.path.exists(fp_fbd), "No building image found."
            # dissolve the images
            im_blk = cv.imread(fp_fbk)
            im_bld = cv.imread(fp_fbd)
            im_blk = cv.cvtColor(im_blk, cv.COLOR_BGR2GRAY)
            im_bld = cv.cvtColor(im_bld, cv.COLOR_BGR2GRAY)
            # threshold the images
            _, im_blk = cv.threshold(im_blk, 254, 255, cv.THRESH_BINARY_INV)
            _, im_bld = cv.threshold(im_bld, 254, 255, cv.THRESH_BINARY_INV)
            # get the mask
            mask_blk = cv.bitwise_xor(im_blk, im_bld)
            mask_bld = cv.bitwise_and(im_blk, im_bld)
            images = np.ones((h, w, 3), dtype = np.uint8) * 255
            images[mask_blk == 255] = [225, 0, 0]
            images[mask_bld == 255] = [0, 0, 255]
            # save the images
            cv.imwrite(os.path.join(fp_dmp, f"{uid}.png"), images)
    
    # return the temporary folder for cleanup in main process
    return fp_tmp


# ----------------------------------------------------------------------- #
# process satellite
def process_satellite(config, args, processing, pqt):

    # get the arguments
    city = args.city
    map_service = args.map_service
    img_shape = args.img_shape.split("x")
    batch = args.batch
    h, w = int(img_shape[0]), int(img_shape[1])
    cn = next(tempfile._get_candidate_names())
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "trash", cn)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_sat = os.path.join(fp_dir, "collection", "imagery")
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_net = os.path.join(fp_pre, "parameter", "fishnet.csv")
    fp_dmp = os.path.join(fp_pre, "imagery", "satellite", map_service)
    fp_jsn = os.path.join(fp_pre, "imagery", "metadata.json")
    if not os.path.exists(fp_tmp):
        os.makedirs(fp_tmp)
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # load the property file
    with open(fp_jsn, "r") as f:
        metadata = json.load(f)
    
    # get the intersecting zones
    df = pd.read_csv(fp_net, dtype = str)
    neighbor_zone = dict(zip(df["zone_id"], df["neighbor_ids"]))
    x = list(set([metadata[i]["intersect"] for i in batch]))
    assert len(x) == 1, "The intersecting zones are not the same."
    zone_ids = []
    for z in x[0].split("|"):
        zone_ids.append(z)
        zone_ids += neighbor_zone[z].split("|")
    zone_ids = sorted(list(set(zone_ids)))

    # merge the zone layers
    merge_zone_layers(processing, zone_ids, map_service, fp_tmp, fp_sat)
    
    # export the imagery
    for uid in batch:
        # set the path for output image
        fp_out = os.path.join(fp_dmp, f"{uid}.png")
        # get the information from image metadata
        meta = metadata[uid]
        # get the extent
        extent = get_extent(pqt, meta)
        clip_raster(processing, pqt, extent, map_service, uid, 
                    fp_tmp, fp_out, h, w)

    # return the temporary folder for cleanup in main process
    return fp_tmp


# ----------------------------------------------------------------------- #
# get the extent
def get_extent(pqt, meta):
    # get the parameters
    x, y = float(meta["lon"]), float(meta["lat"])
    side_length = int(meta["fov_shape"].split("x")[0])
    # create the geometry
    geom = QgsGeometry.fromPointXY(QgsPointXY(x, y))
    geom = pqt.convert_to_crs3857(geom, original_crs = "EPSG:4326")
    centroid = geom.asPoint()
    x, y = centroid.x(), centroid.y()  # EPSG:3857
    # get the extent
    x_min, x_max = x - side_length / 2, x + side_length / 2
    y_min, y_max = y - side_length / 2, y + side_length / 2
    extent = QgsRectangle(x_min, y_min, x_max, y_max)
    # return the extent and side length
    return extent


# ----------------------------------------------------------------------- #
# merge zone layers
def merge_zone_layers(processing, zone_ids, map_service, fp_tmp, fp_sat):
    # set the path
    fp_mer = os.path.join(fp_tmp, "merged")
    fp_out = os.path.join(fp_mer, f"{map_service}_merged.tif")
    if not os.path.exists(fp_mer):
        os.makedirs(fp_mer)
    # copy the zone layers to the temporary folder
    layers = []
    for zone_id in zone_ids:
        fp_src = os.path.join(fp_sat, map_service, f"{zone_id}.tif")
        fp_dst = os.path.join(fp_mer, f"{map_service}_{zone_id}_copy.tif")
        shutil.copy(fp_src, fp_dst)
        assert os.path.exists(fp_src), "No raster found."
        layers.append(fp_dst)
    # merge the layers
    processing.run("gdal:merge", {
        'INPUT': layers,
        'PCT': False,
        'SEPARATE': False,
        'NODATA_INPUT': None,
        'NODATA_OUTPUT': None,
        'OPTIONS': None,
        'EXTRA': '',
        'DATA_TYPE': 5,
        'OUTPUT': fp_out
    })


# ----------------------------------------------------------------------- #
# clip raster by extent
def clip_raster(processing, pqt, extent, map_service, uid, 
                fp_tmp, fp_out, h, w):
    # set the path
    fp_mer = os.path.join(fp_tmp, "merged", f"{map_service}_merged.tif")
    fp_uid = os.path.join(fp_tmp, uid)
    if not os.path.exists(fp_uid):
        os.makedirs(fp_uid)
    # calculate the projection window
    x_min, x_max = extent.xMinimum(), extent.xMaximum()
    y_min, y_max = extent.yMinimum(), extent.yMaximum()
    proj_win = f"{x_min},{x_max},{y_min},{y_max} [EPSG:3857]"
    # clip the raster
    fp_clp = os.path.join(fp_uid, f"{map_service}_clipped.tif")
    processing.run("gdal:cliprasterbyextent", {
        'INPUT':fp_mer,
        'PROJWIN': proj_win,
        'OVERCRS': False,
        'NODATA': None,
        'OPTIONS': None,
        'DATA_TYPE': 0,
        'EXTRA': '',
        'OUTPUT': fp_clp
    })
    # convert and resize the image (CV_8U)
    img = cv.imread(fp_clp, cv.IMREAD_UNCHANGED)
    s0, s1 = img.sum(axis = (0, 2)), img.sum(axis = (1, 2))
    # check if the image has white pixels in both dimensions (especially for 
    # the buildings near the boundary of the zone)
    if (s0 != 0).all() and (s1 != 0).all():
        img = cv.convertScaleAbs(img)
        img = cv.resize(img, (h, w), interpolation = cv.INTER_LINEAR)
        cv.imwrite(fp_out, img)
    else:
        # if the image is invalid, export the basemap as the fallback option
        pqt.export_basemap(extent, fp_out, f"{map_service} Satellite", h, w)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--img_shape", type = str, default = "256x256",
                        help = "image shape")
    parser.add_argument("--job_title", type = str, default = None,
                        help = "job title for the batch processing")
    parser.add_argument("--map_feature", type = str, default = "building",
                        help = "map feature types")
    parser.add_argument("--map_service", type = str, default = "ESRI",
                        help = "map service provider")
    parser.add_argument("--batch", type = str, default = None, nargs = "+",
                        help = "zone IDs as batch for processing")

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
    match args.job_title:
        case "footprint":
            fp_tmp = process_footprint(config, args, processing, pqt)
        case "satellite":
            fp_tmp = process_satellite(config, args, processing, pqt)
        case _:
            raise ValueError("Invalid job title.")

    # remove the provider and layer registries from memory
    qgis_app.exitQgis()

    # remove the temporary folder
    if os.path.exists(fp_tmp):
        shutil.rmtree(fp_tmp)