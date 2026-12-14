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
import subprocess
import numpy as np
import cv2 as cv

from qgis.core import *
from qgis.PyQt.QtNetwork import QNetworkDiskCache
from contextlib import contextmanager


# ----------------------------------------------------------------------- #
# context manager to suppress stderr output
@contextmanager
def suppress_stderr():
    stderr_fd = 2
    saved_fd = os.dup(stderr_fd)
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull_fd, stderr_fd)
        yield
    finally:
        os.dup2(saved_fd, stderr_fd)
        os.close(saved_fd)
        os.close(devnull_fd)


# ----------------------------------------------------------------------- #
# process footprint
def process_footprint(config, args, processing, pqt):

    # get the arguments
    city = args.city
    img_shape = args.img_shape.split("x")
    batch = args.batch
    map_feature = args.map_feature
    h, w = int(img_shape[0]), int(img_shape[1])
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_geo = os.path.join(fp_pre, "geopackage")
    fp_pkg = os.path.join(fp_geo,
                          "complex.gpkg|layername=building_crs3857")
    fp_dmp = os.path.join(fp_pre, "imagery", "footprint", map_feature)
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # load the property file
    metadata = load_metadata(config, args)

    # load the geopackage layer for building footprints
    with suppress_stderr():  # suppress the version warning messages
        layer_zone = QgsVectorLayer(fp_pkg, "temporary", "ogr")
    # export the imagery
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
            _, im_blk = cv.threshold(im_blk, 254, 255,
                                     cv.THRESH_BINARY_INV)
            _, im_bld = cv.threshold(im_bld, 254, 255,
                                     cv.THRESH_BINARY_INV)
            # get the mask
            mask_blk = cv.bitwise_xor(im_blk, im_bld)
            mask_bld = cv.bitwise_and(im_blk, im_bld)
            images = np.ones((h, w, 3), dtype = np.uint8) * 255
            images[mask_blk == 255] = [225, 0, 0]
            images[mask_bld == 255] = [0, 0, 255]
            # save the images
            cv.imwrite(os.path.join(fp_dmp, f"{uid}.png"), images)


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
    if not os.path.exists(fp_tmp):
        os.makedirs(fp_tmp)
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # load the property file
    metadata = load_metadata(config, args)
    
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
    fp_vrt = merge_zone_layers(zone_ids, map_service, fp_tmp, fp_sat)
    src = gdal.Open(fp_vrt, gdal.GA_ReadOnly)
    try:
        if src is None:
            raise RuntimeError(f"Cannot open virtual mosaic: {fp_vrt}")
        # export the imagery, reusing the source dataset for this batch
        for uid in batch:
            # set the path for output image
            fp_out = os.path.join(fp_dmp, f"{uid}.png")
            # get the information from image metadata
            meta = metadata[uid]
            # get the extent
            extent = get_extent(pqt, meta)
            clip_raster(pqt, extent, src, map_service, fp_out, h, w)
    finally:
        src = None
        # remove the temporary folder after releasing the source dataset
        if os.path.exists(fp_tmp):
            shutil.rmtree(fp_tmp)


# ----------------------------------------------------------------------- #
# load batch metadata or the full city metadata for standalone runs
def load_metadata(config, args):
    fp_jsn = args.metadata_file
    if fp_jsn is None:
        fp_jsn = os.path.join(config.get("path", "data"), args.city,
                              "preparation", "imagery", "metadata.json")
    with open(fp_jsn, "r", encoding = "utf-8") as f:
        metadata = json.load(f)
    if not isinstance(metadata, dict):
        raise ValueError(f"Metadata must be a UID-keyed object: {fp_jsn}")
    missing_uids = [uid for uid in args.batch if uid not in metadata]
    if missing_uids:
        raise ValueError(
            f"Missing metadata for UIDs in {fp_jsn}: "
            + ", ".join(missing_uids)
        )
    return metadata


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
def merge_zone_layers(zone_ids, map_service, fp_tmp, fp_sat):
    # set the path
    fp_mer = os.path.join(fp_tmp, "merged")
    fp_out = os.path.join(fp_mer, f"{map_service}_merged.vrt")
    if not os.path.exists(fp_mer):
        os.makedirs(fp_mer)
    # reference source tiles without copying or materializing the mosaic
    layers = []
    for zone_id in zone_ids:
        fp_src = os.path.abspath(os.path.join(
            fp_sat, map_service, f"{zone_id}.tif"
        ))
        if not os.path.isfile(fp_src):
            raise FileNotFoundError(f"No raster found: {fp_src}")
        layers.append(fp_src)
    # merge the layers
    # Alpha marks gaps in the mosaic without reserving an RGB value.
    cmd = ["gdalbuildvrt", "-q", "-strict", "-overwrite", "-addalpha",
           fp_out] + layers
    subprocess.run(cmd, check = True)
    return fp_out


# ----------------------------------------------------------------------- #
# clip raster by extent
def clip_raster(pqt, extent, src, map_service, fp_out, h, w):
    # calculate the projection window
    x_min, x_max = extent.xMinimum(), extent.xMaximum()
    y_min, y_max = extent.yMinimum(), extent.yMaximum()
    bbox = [x_min, y_min, x_max, y_max]
    # clip in memory at the original resolution before resizing
    raster = gdal.Warp(
        "", src, format = "MEM", dstSRS = "EPSG:3857",
        outputBounds = bbox, outputBoundsSRS = "EPSG:3857",
        dstNodata = "None", dstAlpha = True, warpOptions = ["INIT_DEST=0"]
    )
    if raster is None:
        raise RuntimeError(f"Cannot clip satellite raster: {fp_out}")
    try:
        img = raster.ReadAsArray()
    finally:
        raster = None
    if img is None:
        raise RuntimeError(f"Cannot read clipped raster: {fp_out}")
    # GDAL uses band/row/column order and RGB(A); OpenCV uses BGR(A).
    img = np.moveaxis(img, 0, -1)
    if img.shape[2] == 2:
        # A grayscale source gains an alpha band during the warp.
        img = np.concatenate((np.repeat(img[:, :, :1], 3, axis = 2),
                              img[:, :, 1:]), axis = 2)
    elif img.shape[2] == 4:
        img = img[:, :, [2, 1, 0, 3]]
    else:
        raise RuntimeError(
            f"Unsupported raster band count: {img.shape[2]}"
        )
    # Check coverage, including gaps inside the mosaic. Zero is a valid
    # RGB value and must not be used to identify missing imagery.
    if (img[:, :, 3] > 0).all():
        # convert and resize the image (CV_8U), preserving alpha in the PNG
        img = cv.convertScaleAbs(img)
        img = cv.resize(img, (w, h), interpolation = cv.INTER_LINEAR)
        if not cv.imwrite(fp_out, img):
            raise RuntimeError(f"Cannot write satellite image: {fp_out}")
    else:
        # export the basemap if the image is invalid
        pqt.export_basemap(extent, fp_out,
                           f"{map_service} Satellite", h, w)


# ----------------------------------------------------------------------- #
# isolate settings and network cache for this batch process
def configure_process_cache(work_dir):
    """Keep concurrent QGIS processes from sharing Qt disk cache files."""
    cache_dir = os.path.join(work_dir, "cache")
    # QGIS_CUSTOM_CONFIG_PATH makes this a process-local settings file.
    # New network managers (including rendering threads) read this value.
    settings = QgsSettings()
    settings.setValue("cache/directory", cache_dir)
    settings.sync()
    manager = QgsNetworkAccessManager.instance()
    manager.setupDefaultProxyAndCache()
    cache = manager.cache()
    if isinstance(cache, QNetworkDiskCache):
        cache.setCacheDirectory(cache_dir)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--img_shape", type = str, default = "256x256",
                        help = "image shape")
    parser.add_argument("--job_title", type = str, default = "satellite",
                        help = "job title for the batch processing")
    parser.add_argument("--map_feature", type = str, default = "building",
                        help = "map feature types")
    parser.add_argument("--map_service", type = str, default = "ESRI",
                        help = "map service provider")
    parser.add_argument("--metadata_file", type = str, default = None,
                        help = "batch metadata file (defaults to full)")
    parser.add_argument("--batch", type = str, nargs = "+", 
                        default = ["OSM_W740101822"], 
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

    # disable the GUI for remote execution
    if "SSH_CONNECTION" in os.environ:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"

    # modify system path
    import sys
    sys.path.append(config.get("qgis", "sys_plugins"))
    sys.path.append(config.get("qgis", "usr_plugins"))
    sys.path.append(os.path.join(config.get("path", "src"), "module"))
    from pyqgistool import shutdown_qgis
    
    # set temporary folder to store the intermediate files
    for v in ["TMP", "TEMP", "TMPDIR"]:
        os.environ[v] = config.get("qgis", "temp_dir")

    # keep the private cache alive until Qt has released its file handles.
    with tempfile.TemporaryDirectory(
        prefix = "imagery-batch-", dir = config.get("qgis", "temp_dir")
    ) as work_dir:
        os.environ["QGIS_CUSTOM_CONFIG_PATH"] = work_dir
        QgsApplication.setPrefixPath(config.get("qgis", "app"), True)
        qgis_app = QgsApplication([], False)
        try:
            qgis_app.initQgis()
            configure_process_cache(work_dir)

            # load processing framework
            import processing
            from processing.core.Processing import Processing
            Processing.initialize()

            # import pyqgistool module
            import pyqgistool as pqt
            # import pandas after QGIS initialization
            import pandas as pd
            # import gdal after QGIS initialization
            from osgeo import gdal

            # main function
            match args.job_title:
                case "footprint":
                    process_footprint(config, args, processing, pqt)
                case "satellite":
                    process_satellite(config, args, processing, pqt)
                case _:
                    raise ValueError("Invalid job title.")
        finally:
            shutdown_qgis(qgis_app)
