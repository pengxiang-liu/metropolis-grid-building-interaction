# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script stores the utility functions for working with the TianDiTu 
data portal for Chinese cities.
"""

import os
import subprocess
import pathlib
import json
import time
import random
import shutil
import shapely
import zipfile
import sqlite3
import pandas as pd
import numpy as np
import cv2 as cv

from qgis.core import *
from qgis.PyQt import sip
from qgis.PyQt.QtCore import QMetaType
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsmr
from shapely.affinity import translate
from tqdm import tqdm
from datetime import datetime, timedelta
from PIL import Image
from itertools import product
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor, as_completed


# ----------------------------------------------------------------------- #
# rebuild archived vector tile
def rebuild_vector_tile(config, args, processing, pqt):

    # get the arguments
    city, ppm = args.city, args.ppm
    num_workers = args.num_workers
    hv = f"{args.spacing}x{args.spacing}"
    hw = [args.spacing * ppm, args.spacing * ppm]
    # set the path
    fp_arc = os.path.join(config.get("path", ".tmp"), "archive", 
                          "tianditu", city)
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "auxiliary", city, "vector")
    fp_dmp = os.path.join(config.get("path", ".tmp"), "download", 
                          "municipality", city, "tianditu", "vector")
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_bnd = os.path.join(fp_dir, "collection", "boundary")
    fp_net = os.path.join(fp_bnd, "fishnet", f"fishnet_{hv}_crs3857.gpkg")
    fp_ovl = os.path.join(fp_arc, "fishnet", f"fishnet_{hv}_crs3857.gpkg")
    for f in [fp_tmp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    # skip if archived files not found
    if not os.path.exists(fp_arc):
        return

    # print the starting message
    print(f"Rebuilding the vector tile data for {city}...")

    # load the layer and get the features
    layer_net = QgsVectorLayer(fp_net, "temporary", "ogr")
    feats_net = {}
    for f in layer_net.getFeatures():
        bbox = f.geometry().boundingBox()
        x_min, x_max = bbox.xMinimum(), bbox.xMaximum()
        y_min, y_max = bbox.yMinimum(), bbox.yMaximum()
        feats_net[f["zone_id"]] = {
            "dist": eval(f["district"]), 
            "bbox": [x_min, y_min, x_max, y_max]
        }

    # mapping rules
    mapping_rules = set_mapping_rules(processing, pqt, fp_net, fp_ovl, 
                                      fp_tmp)
    waiting_rules = {}
    for zone_id, rule in mapping_rules.items():
        for d in feats_net[zone_id]["dist"]:
            f = os.path.join(fp_dmp, d, f"{zone_id}.png")
            if not os.path.exists(f):
                waiting_rules[zone_id] = rule
                break
    if len(waiting_rules) != 0:
        for zone_id, rule in tqdm(waiting_rules.items()):
            process_tile(zone_id, rule, feats_net, hw, 
                         fp_arc, fp_tmp, fp_dmp)

    # print the completion message
    print("Done.")


# ----------------------------------------------------------------------- #
# set mapping rules
def set_mapping_rules(processing, pqt, fp_net, fp_ovl, fp_tmp):

    # set the path
    fp_dif = os.path.join(fp_tmp, "fishnet_difference.gpkg")
    fp_int = os.path.join(fp_tmp, "fishnet_intersection.gpkg")

    # difference
    if not os.path.exists(fp_dif):
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:difference"
        para = {"INPUT": fp_net, "OVERLAY": fp_ovl, "OUTPUT": fp_dif}
        processing.run(tool, para, feedback = feedback)
    # intersection
    if not os.path.exists(fp_int):
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:intersection"
        para = {"INPUT": fp_net, "OVERLAY": fp_ovl, "OUTPUT": fp_int}
        processing.run(tool, para, feedback = feedback)

    # load the layers
    layer_dif = QgsVectorLayer(fp_dif, "temporary", "ogr")
    layer_int = QgsVectorLayer(fp_int, "temporary", "ogr")
    layer_ovl = QgsVectorLayer(fp_ovl, "temporary", "ogr")
    zones_dif = set([f["zone_id"] for f in layer_dif.getFeatures()])

    # get the bounding boxes
    zone_info = {}
    for f in layer_ovl.getFeatures():
        zone_info[f["zone_id"]] = {
            "dist": eval(f["district"])[0],
            "bbox": f.geometry().boundingBox()
        }

    # create mapping rules
    mapping_rules = {}
    for f in layer_int.getFeatures():
        if f["zone_id"] not in zones_dif:
            i = f["zone_id_2"]
            if f["zone_id"] not in mapping_rules:
                mapping_rules[f["zone_id"]] = {}
            mapping_rules[f["zone_id"]][i] = zone_info[i]

    # return
    return mapping_rules


# ----------------------------------------------------------------------- #
# process vector tiles
def process_tile(zone_id, rule, feats_net, hw, fp_arc, fp_tmp, fp_dmp):

    # set the path
    fp_ref = os.path.join(fp_tmp, "referenced")
    fp_mer = os.path.join(fp_tmp, "merged")
    fp_clp = os.path.join(fp_tmp, "clipped")
    for f in [fp_ref, fp_mer, fp_clp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # create the raster files
    inputs = []
    for zone_id_2, info in rule.items():
        fp_png = os.path.join(fp_arc, "vector", info["dist"], 
                                f"{zone_id_2}.png")
        fp_tif = os.path.join(fp_ref, f"{zone_id_2}.tif")
        inputs.append(fp_tif)
        assert os.path.exists(fp_png), f" {fp_png} file not found!"
        if os.path.exists(fp_tif):
            continue
        bbox = info["bbox"]
        # get extent boundaries
        x_min, x_max = bbox.xMinimum(), bbox.xMaximum()
        y_min, y_max = bbox.yMinimum(), bbox.yMaximum()
        # upper-left x, upper-left y, lower-right x, lower-right y.
        a_ullr = [x_min, y_max, x_max, y_min]
        # run gdal_translate to geo-reference the raster
        cmd = ["gdal_translate", "-q", "-a_srs", "EPSG:3857", 
                "-of", "GTiff", "-co", "COMPRESS=LZW",
                "-a_ullr", *map(str, a_ullr), fp_png, fp_tif]
        subprocess.run(cmd, shell = True)
    # merge the layers
    fp_vrt = os.path.join(fp_mer, f"{zone_id}.vrt")
    if not os.path.exists(fp_vrt):
        cmd = ["gdalbuildvrt", "-q", "-overwrite", fp_vrt] + inputs
        subprocess.run(cmd, shell = True)
    # clip the merged layer
    fp_exp = os.path.join(fp_clp, f"{zone_id}.tif")
    if not os.path.exists(fp_exp):
        cmd = ["gdalwarp", "-q", "-co", "COMPRESS=LZW",
                "-te", *map(str, feats_net[zone_id]["bbox"]), 
                fp_vrt, fp_exp]
        subprocess.run(cmd, shell = True)
    # translate to PNG
    for d in feats_net[zone_id]["dist"]:
        fp_out = os.path.join(fp_dmp, d, f"{zone_id}.png")
        if not os.path.exists(os.path.dirname(fp_out)):
            os.makedirs(os.path.dirname(fp_out))
        if os.path.exists(fp_out):
            continue
        cmd = ["gdal_translate", "-q", "-of", "PNG", "-outsize",
                str(hw[0]), str(hw[1]), fp_exp, fp_out]
        subprocess.run(cmd, shell = True)
        if os.path.exists(fp_out + ".aux.xml"):
            os.remove(fp_out + ".aux.xml")


# ----------------------------------------------------------------------- #
# download the vector tile data from TianDiTu
def request_vector_tile(config, args, processing, pqt):

    # get the arguments
    city, ppm = args.city, args.ppm
    hv = f"{args.spacing}x{args.spacing}"
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "download", 
                          "municipality", city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_bnd = os.path.join(fp_dir, "collection", "boundary")
    fp_net = os.path.join(fp_bnd, "fishnet", f"fishnet_{hv}_crs3857.gpkg")
    fp_tdt = os.path.join(fp_tmp, "tianditu")
    fp_dmp = os.path.join(fp_tdt, "vector")
    fp_sts = os.path.join(fp_tdt, "tianditu_api_key_status.json")
    for f in [fp_tdt, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # print the starting message
    print(f"Downloading the vector tile data for {city}...")
    
    # create initial logging file if not exist
    if not os.path.exists(fp_sts):
        content = {
            f"K{n}": {"available": True, "time": "2026-01-01 00:00:00"}
            for n in np.arange(1, 6)
        }
        with open(fp_sts, "w") as f:
            json.dump(content, f, indent = 4)

    # load the layer and get the features
    layer_net = QgsVectorLayer(fp_net, "temporary", "ogr")
    feats_net = {f.attributeMap()["zone_id"]: f.geometry().boundingBox()
                 for f in layer_net.getFeatures()}
    # map district names to zone IDs and bounding boxes
    dist_zone = {}
    for f in layer_net.getFeatures():
        zone_id = f.attributeMap()["zone_id"]
        for d in eval(f.attributeMap()["district"]):
            if d not in dist_zone:
                dist_zone[d] = {}
            dist_zone[d][zone_id] = feats_net[zone_id]
    # sort alphabetically by district name
    dist_zone = {k: v for k, v in sorted(dist_zone.items())}

    # extract buildings by district
    for n, (d, zone_bbox) in enumerate(dist_zone.items()):
        if args.district is not None and d != args.district:
            continue  # skip if the district is not specified
        os.makedirs(os.path.join(fp_dmp, d), exist_ok = True)
        task_pool = []
        for z, bbox_geom in zone_bbox.items():
            fp_img = os.path.join(fp_dmp, d, f"{z}.png")
            if not os.path.exists(fp_img):
                task_pool.append((bbox_geom, fp_img))
        if len(task_pool) == 0:
            continue  # skip if the data has been collected
        print(f"District: {d} ({n + 1}/{len(dist_zone)}) - Vector")
        for bbox_geom, fp_img in tqdm(task_pool):
            api_query(pqt, bbox_geom, fp_img, fp_sts, ppm)

    # print the completion message
    print("Done.")


# ----------------------------------------------------------------------- #
# retrieve the data from TianDiTu
def api_query(pqt, bbox_geom, fp_img, fp_sts, ppm):
    # get the statistics of the keys
    with open(fp_sts, "r") as f:
        status = json.load(f)
    # calculate the height and width
    h, w = int(bbox_geom.height()), int(bbox_geom.width())
    # data preparation
    hours = 1  # waiting hours
    while True:
        for k in status.keys():  # try different keys
            if check_key_status(fp_sts, k, hours) == True:
                pqt.export_basemap(
                    bbox_geom, fp_img, f"TianDiTu Vector ({k})", 
                    h = h * ppm, w = w * ppm, s = 1
                )
                time.sleep(0.5)
                if check_pixel_validity(fp_img) == False:
                    renew_key_status(fp_sts, k, available = False)
                    os.remove(fp_img)
                else:
                    renew_key_status(fp_sts, k, available = True)
                    break
        if not os.path.exists(fp_img):
            # https://console.tianditu.gov.cn/api/statistics
            print("The maximum number of daily requests is reached. " +
                  "Wait for {} hours to continue.".format(hours))
            time.sleep(3600 * hours)  # wait for hours
        else:
            break


# ----------------------------------------------------------------------- #
# check validity
def check_pixel_validity(fp_img):
    # check if the white or black pixels exceed 20%
    with Image.open(fp_img) as im:
        data = np.array(im.convert("RGB"))
    total_pixel_count = data.shape[0] * data.shape[1]
    white_pixel_count = np.sum(np.all(data == [255, 255, 255], axis = -1))
    # check the ratio
    ratio_white = white_pixel_count / total_pixel_count
    if ratio_white >= 0.2:
        return False
    # check white plaque
    if white_pixel_count != 0:
        c = np.median(np.where(data == [255, 255, 255]), axis = 1)
        w = []  # check the neighborhood of the center pixel
        for k in range(10):
            i, j = random.randint(-20, 20), random.randint(-20, 20)
            x, y = int(c[0] + i), int(c[1] + j)
            if 0 <= x < data.shape[0] and 0 <= y < data.shape[1]:
                w.append(np.all(data[x, y] == [255, 255, 255]))
        if np.all(w):  # all pixels in the neighborhood are white
            return False
    # return True if no invalidity is detected
    return True


# ----------------------------------------------------------------------- #
# check key status
def check_key_status(fp_sts, k, hours):
    with open(fp_sts, "r") as f:
        status = json.load(f)
    # check if the key is currently available
    if status[k]["available"] == True:
        return True
    # check if the key status has been reset
    t1 = datetime.strptime(status[k]["time"], "%Y-%m-%d %H:%M:%S")
    t2 = datetime.now()
    if t2 - t1 >= timedelta(hours = hours):
        return True
    # return False
    return False


# ----------------------------------------------------------------------- #
# renew key status
def renew_key_status(fp_sts, k, available):
    with open(fp_sts, "r") as f:
        status = json.load(f)
    # renew the status
    ts = datetime.now()  # timestamp
    status[k]["available"] = available
    status[k]["time"] = ts.strftime("%Y-%m-%d %H:%M:%S")
    # save the status
    with open(fp_sts, "w") as f:
        json.dump(status, f, indent = 4)


# ----------------------------------------------------------------------- #
# extract the building data from the vector tile data
def process_building(config, args, processing, pqt):

    # get the arguments
    city = args.city
    hv = f"{args.spacing}x{args.spacing}"
    num_workers = args.num_workers
    # set the path
    fp_map = os.path.join(config.get("path", ".tmp"), "download", 
                          "municipality", city, "tianditu")
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "auxiliary", city, "building")
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_csv = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_bnd = os.path.join(fp_dir, "collection", "boundary")
    fp_net = os.path.join(fp_bnd, "fishnet", f"fishnet_{hv}_crs3857.gpkg")
    fp_aux = os.path.join(fp_dir, "collection", "auxiliary")
    for f in [fp_tmp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # print the starting message
    print(f"Processing the building data for {city}...")

    # read the city information
    df_csv = pd.read_csv(fp_csv)
    df_row = df_csv[df_csv["city_ascii"] == city].iloc[0]
    
    # load the layer and get the features
    layer_net = QgsVectorLayer(fp_net, "temporary", "ogr")
    feats_net = {f.attributeMap()["zone_id"]: f
                 for f in layer_net.getFeatures()}
    # district-zone mapping (district name -> {zone id -> zone feature})
    dist_zone = {}
    for f in layer_net.getFeatures():
        zone_id = f.attributeMap()["zone_id"]
        for d in eval(f.attributeMap()["district"]):
            if d not in dist_zone:
                dist_zone[d] = {}
            dist_zone[d][zone_id] = feats_net[zone_id]
    # sort alphabetically by district name
    dist_zone = {k: v for k, v in sorted(dist_zone.items())}

    # extract buildings by district
    for n, (d, zone_feat) in enumerate(dist_zone.items()):
        if args.district is not None and d != args.district:
            continue  # skip if the district is not specified
        # set the path
        fp_cnt = os.path.join(fp_bnd, "district", f"{d}.geojson")
        fp_exp = os.path.join(fp_tmp, d)
        fp_vec = os.path.join(fp_map, "vector", d)
        fp_out = os.path.join(fp_aux, f"{d}.gpkg")
        print(f"District: {d} ({n + 1}/{len(dist_zone)}) - Building")
        if os.path.exists(fp_out):
            print(f"Building data for {d} has already been collected.")
            # continue  # skip if the data has been collected
        prefix = df_row["airport"] + "_D" + str(n + 1).zfill(2)
        retrieve_data(
            processing, pqt, num_workers, zone_feat, prefix, d, 
            fp_cnt, fp_exp, fp_vec, fp_aux
        )

    # print the completion message
    print("Done.")


# ----------------------------------------------------------------------- #
# retrieve the building data from the vector tile data
def retrieve_data(processing, pqt, num_workers, zone_feat, prefix, d, 
                  fp_cnt, fp_exp, fp_vec, fp_aux):

    # set the path
    fp_tmp = os.path.abspath(os.path.join(fp_exp, ".."))
    fp_zip = os.path.join(fp_tmp, f"{d}.zip")
    if os.path.exists(fp_zip):
        return  # skip if the data has been archived

    # extraction (identify the building pixels and convert to polygons)
    get_extracted_layer(processing, pqt, num_workers, zone_feat, d,
                        fp_exp, fp_aux, fp_vec, fp_cnt)
    # optimization (modify the building pixels)
    get_optimized_layer(processing, pqt, num_workers, zone_feat, d,
                        fp_exp, fp_aux, fp_vec)
    # post-processing (simplify and filter the building polygons)
    get_processed_layer(processing, pqt, num_workers, prefix, d,
                        fp_exp, fp_aux)

    # archive
    entries = []
    for root, dirs, files in os.walk(fp_exp):
        entries.extend(os.path.join(root, n) for n in dirs + files)
    fp_prt = fp_zip + ".partial"
    try:
        with zipfile.ZipFile(
            fp_prt, "w", compression = zipfile.ZIP_DEFLATED
        ) as archive:
            for path in tqdm(entries, desc = "Archiving"):
                archive.write(
                    path, arcname = os.path.relpath(path, fp_exp)
                )
        os.replace(fp_prt, fp_zip)
    finally:
        if os.path.exists(fp_prt):
            os.remove(fp_prt)

    # remove the temporary folder
    if os.path.exists(fp_exp):
        shutil.rmtree(fp_exp)


# ----------------------------------------------------------------------- #
# get extracted polygon
def get_extracted_layer(processing, pqt, num_workers, zone_feat, d,
                        fp_exp, fp_aux, fp_vec, fp_cnt):

    # set the path
    fp_ext = os.path.join(fp_exp, "extracted")  # extracted by pixel
    fp_wsp = os.path.join(fp_ext, "workspace")  # intermediate files
    for f in [fp_ext, fp_wsp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # set the distance area calculator
    qda = QgsDistanceArea()

    # check the layers to be processed
    zone_id_wait, layers = [], []
    for zone_id in zone_feat.keys():
        fp_lyr = os.path.join(fp_wsp, zone_id, f"{zone_id}.gpkg")
        layers.append(fp_lyr)
        if not os.path.exists(fp_lyr):
            zone_id_wait.append(zone_id)
    # identify the building pixels and convert to polygons
    if len(zone_id_wait) > 0:
        for zone_id in tqdm(zone_id_wait):
            bbox = zone_feat[zone_id].geometry().boundingBox()
            # set the path
            fp_zid = os.path.join(fp_wsp, zone_id)
            fp_png = os.path.join(fp_vec, f"{zone_id}.png")
            fp_lyr = os.path.join(fp_zid, f"{zone_id}.gpkg")
            identify_pixels(
                processing, pqt, bbox, fp_cnt, fp_zid, fp_png, fp_lyr
            )
    
    # calculate the spacing
    bbox = zone_feat[next(iter(zone_feat))].geometry().boundingBox()
    spacing = max(bbox.width(), bbox.height())
    
    # merge the layers
    fp_mer = os.path.join(fp_ext, "step1_merged.gpkg")
    if not os.path.exists(fp_mer):
        print("Merging layers...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:mergevectorlayers"
        para = {"LAYERS": layers, 
                "CRS": QgsCoordinateReferenceSystem("EPSG:3857"), 
                "ADD_SOURCE_FIELDS": False,
                "OUTPUT": fp_mer}
        run_processing(processing, tool, para, feedback = feedback)

    # dissolve the merged layer
    fp_dis = os.path.join(fp_ext, "step2_dissolved.gpkg")
    if not os.path.exists(fp_dis):
        print("Dissolving layers...")
        layer_mer = QgsVectorLayer(fp_mer, "temporary", "ogr")
        dissolved = shapely.disjoint_subset_union_all(
            shapely.from_wkb([
                bytes(f.geometry().asWkb())
                for f in layer_mer.getFeatures() if f.hasGeometry()
            ])
        )
        unload_layer(layer_mer)
        if shapely.is_empty(dissolved) or not shapely.is_valid(dissolved):
            raise RuntimeError("Failed to dissolve the merged layer.")
        geom = QgsGeometry()
        geom.fromWkb(shapely.to_wkb(dissolved))
        if geom.isNull():
            raise RuntimeError(
                "Failed to convert the dissolved geometry to QGIS."
            )
        if not geom.isMultipart():
            geom.convertToMultiType()
        pqt.layer_to_geopackage(
            pqt.create_layer_from_attr_geom(
                [{}], [geom], wkb = "MultiPolygon", crs = "EPSG:3857"
            ),
            fp_dis, crs = "EPSG:3857"
        )

    # multi-part to single-parts
    fp_sin = os.path.join(fp_ext, "step3_separated.gpkg")
    if not os.path.exists(fp_sin):
        print("Converting multi-part to single-parts...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:multiparttosingleparts"
        para = {"INPUT":fp_dis, "OUTPUT": fp_sin}
        run_processing(processing, tool, para, feedback = feedback)

    # refactor the layer fields
    fp_ref = os.path.join(fp_ext, "step4_refactored.gpkg")
    if not os.path.exists(fp_ref):
        print("Refactoring layer fields...")
        info = {}
        for k, v in zone_feat.items():
            row_index = int(v.attributeMap()["row_index"])
            col_index = int(v.attributeMap()["col_index"])
            info[(row_index, col_index)] = [k, v.geometry()]
        layer_sin = QgsVectorLayer(fp_sin, "temporary", "ogr")
        feats_sin = [f for f in layer_sin.getFeatures()
                     if not f.geometry().isNull()]
        zfill_num = len(str(layer_sin.featureCount()))
        unload_layer(layer_sin)
        attrs, geoms = [], []
        for n, f in enumerate(tqdm(feats_sin, leave = False)):
            geom = f.geometry()
            pool = {}
            for (row, col), [zid, zgm] in info.items():
                if zgm.intersects(geom):
                    h = geom.boundingBox().height()
                    w = geom.boundingBox().width()
                    s = int(np.ceil(max(h, w) / spacing))
                    for (i, j) in product(range(-s, s + 1), repeat = 2):
                        neighbor = (row + i, col + j)
                        if neighbor in info:
                            zid_neighbor, zgm_neighbor = info[neighbor]
                            if zgm_neighbor.intersects(geom):
                                pool[zid_neighbor] = qda.measureArea(
                                    zgm_neighbor.intersection(geom)
                                )
                    break
            if len(pool) == 0:
                raise Exception("No zone found!")
            # sort the pool by the intersection area in descending order
            pool = dict(sorted(pool.items(), key = lambda item: item[1], 
                               reverse = True))
            attr = {
                "id": "P" + str(n + 1).zfill(zfill_num),
                "zones": str(list(pool.keys()))
            }
            attrs.append(attr)
            geoms.append(geom)
        # save the features
        if len(attrs) != 0 and len(geoms) != 0:
            pqt.layer_to_geopackage(
                pqt.create_layer_from_attr_geom(
                    attrs, geoms, wkb = "MultiPolygon", crs = "EPSG:3857"
                ), 
                output_path = fp_ref, crs = "EPSG:3857"
            )
        else:
            pqt.layer_to_geopackage(
                pqt.create_empty_layer(), fp_ref, crs = "EPSG:3857"
            )


# ----------------------------------------------------------------------- #
# identify building pixels
def identify_pixels(processing, pqt, bbox, fp_cnt, fp_zid, fp_png, fp_lyr):
    
    # create the output directory for the zone
    if not os.path.exists(fp_zid):
        os.makedirs(fp_zid)
    # convert .png to .tif and geo-reference the raster
    fp_tif = os.path.join(fp_zid, "basemap.tif")
    # get extent boundaries
    x_min, x_max = bbox.xMinimum(), bbox.xMaximum()
    y_min, y_max = bbox.yMinimum(), bbox.yMaximum()
    # upper-left x, upper-left y, lower-right x, lower-right y.
    a_ullr = [x_min, y_max, x_max, y_min]
    # run gdal_translate to geo-reference the raster
    cmd = ["gdal_translate", "-q", "-a_srs", "EPSG:3857",
            "-of", "GTiff", "-co", "COMPRESS=LZW",
            "-a_ullr", *map(str, a_ullr), fp_png, fp_tif]
    subprocess.run(cmd, shell = True)
    
    # build the expression
    building_rgb = {1: 249.0, 2: 250.0, 3: 243.0}
    bias = 0  # bias for the RGB values (set 0 for the exact match)
    expression = ""
    for k, v in building_rgb.items():
        expression += "("
        for n in np.arange(v - bias, v + bias + 1):
            expression += f'"{pathlib.Path(fp_tif).stem}@{k}" = {n} OR '
        expression = expression[:-4]
        expression += ") AND " if k < 3 else ")"
    
    # calculate the binarized raster
    fp_bin = os.path.join(fp_zid, "binary.tif")
    run_processing(processing, "native:rastercalc", {
        "LAYERS": [fp_tif],
        "EXPRESSION": expression,
        "EXTENT": None,
        "CELL_SIZE": None,
        "CRS": None,
        "CREATION_OPTIONS": "COMPRESS=LZW|PREDICTOR=2",
        "OUTPUT": fp_bin
    })

    # covert raster to vector
    fp_pol = os.path.join(fp_zid, "polygon.gpkg")
    cmd = ["gdal_polygonize", "-q", "-b", "1", "-f", "GPKG", 
           fp_bin, fp_pol]
    subprocess.run(cmd, shell = True)
    os.remove(fp_bin)

    # filter out invalid buildings
    layer_tif = QgsRasterLayer(fp_tif, "temporary")
    layer_pol = QgsVectorLayer(fp_pol, "temporary", "ogr")
    layer_cnt = QgsVectorLayer(fp_cnt, "temporary", "ogr")
    admin_boundary = pqt.convert_to_crs3857(
        layer_cnt.getFeature(0).geometry(), layer_cnt.crs().authid()
    )
    feats_original = [f for f in layer_pol.getFeatures()]
    unload_layer(layer_pol)
    unload_layer(layer_cnt)
    feats_filtered = []
    for f in feats_original:
        attr, geom = f.attributeMap(), f.geometry()
        # check the centroid
        if not admin_boundary.contains(geom.centroid().asPoint()):
            continue
        # check the building pixels
        points = geom.randomPointsInPolygon(3)
        for p in points:
            identify_result = layer_tif.dataProvider().identify(
                p, QgsRaster.IdentifyFormatValue
            )
            if identify_result.results() == building_rgb:
                feats_filtered.append(f)
                break
    
    # save the filtered features
    if len(feats_filtered) > 0:
        pqt.layer_to_geopackage(
            pqt.create_layer_from_features(
                feats_filtered, crs = "EPSG:3857"
            ),
            fp_lyr, crs = "EPSG:3857"
        )
    else:
        pqt.layer_to_geopackage(
            pqt.create_empty_layer(), fp_lyr, crs = "EPSG:3857"
        )

    # unload the raster layer and remove the temporary files
    QgsProject.instance().addMapLayer(layer_tif)
    QgsProject.instance().removeMapLayer(layer_tif)
    os.remove(fp_tif)
    if os.path.exists(fp_tif + ".aux.xml"):
        os.remove(fp_tif + ".aux.xml")

    # check the output layer
    if not os.path.exists(fp_lyr):
        raise Exception("Failed to identify building pixels!")


# ----------------------------------------------------------------------- #
# get optimized polygon
def get_optimized_layer(processing, pqt, num_workers, zone_feat, d,
                        fp_exp, fp_aux, fp_vec, group_size = 500):

    # set the path
    fp_ext = os.path.join(fp_exp, "extracted")
    fp_opt = os.path.join(fp_exp, "optimized")
    fp_wsp = os.path.join(fp_opt, "workspace")
    for f in [fp_ext, fp_opt, fp_wsp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # set the distance area calculator
    qda = QgsDistanceArea()

    # modify the building polygon pixels
    layer_ext = QgsVectorLayer(
        os.path.join(fp_ext, "step4_refactored.gpkg"), "temporary", "ogr"
    )
    group_ext = {}  # group the features
    feats_ext = layer_ext.getFeatures()
    try:
        for n, f in enumerate(feats_ext):
            i = f"Group-{n // group_size}"
            if i not in group_ext:
                group_ext[i] = []
            group_ext[i].append(f)
    finally:
        # close the iterator before invalidating OGR's pooled connections.
        feats_ext.close()
        del feats_ext
        try:
            layer_ext.dataProvider().reloadData()
        finally:
            sip.delete(layer_ext)
            del layer_ext
    
    # check the layers to be processed
    group_tbd = {}
    for k in group_ext.keys():
        fp_pkg = os.path.join(fp_wsp, f"{k}.gpkg")
        if not os.path.exists(fp_pkg):
            group_tbd[k] = group_ext[k]
    if len(group_tbd) != 0:
        if num_workers == 1:
            seq_optimization(pqt, num_workers, group_tbd, zone_feat, 
                             fp_vec, fp_wsp)
        else:
            par_optimization(pqt, num_workers, group_tbd, zone_feat, 
                             fp_vec, fp_wsp)
    
    # merge the optimized layers 
    layers = [os.path.join(fp_wsp, i) for i in os.listdir(fp_wsp) 
              if i.endswith(".gpkg")]
    fp_mer = os.path.join(fp_opt, "step1_merged.gpkg")
    if not os.path.exists(fp_mer):
        print("Merging layers...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:mergevectorlayers"
        para = {"LAYERS": layers, 
                "CRS": QgsCoordinateReferenceSystem("EPSG:3857"),
                "ADD_SOURCE_FIELDS": False,
                "OUTPUT": fp_mer}
        run_processing(processing, tool, para, feedback = feedback)
    
    # fix geometries for the merged layer
    fp_fix = os.path.join(fp_opt, "step2_fixed.gpkg")
    if not os.path.exists(fp_fix):
        print("Fixing geometries...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:fixgeometries"
        para = {"INPUT": fp_mer, "METHOD": 1, "OUTPUT": fp_fix}
        run_processing(processing, tool, para, feedback = feedback)

    # dissolve the fixed layer
    fp_dis = os.path.join(fp_opt, "step3_dissolved.gpkg")
    if not os.path.exists(fp_dis):
        print("Dissolving layers...")
        layer_fix = QgsVectorLayer(fp_fix, "temporary", "ogr")
        dissolved = shapely.disjoint_subset_union_all(
            shapely.from_wkb([
                bytes(f.geometry().asWkb())
                for f in layer_fix.getFeatures() if f.hasGeometry()
            ])
        )
        unload_layer(layer_fix)
        if shapely.is_empty(dissolved) or not shapely.is_valid(dissolved):
            raise RuntimeError("Failed to dissolve the fixed layer.")
        geom = QgsGeometry()
        geom.fromWkb(shapely.to_wkb(dissolved))
        if geom.isNull():
            raise RuntimeError(
                "Failed to convert the dissolved geometry to QGIS."
            )
        if not geom.isMultipart():
            geom.convertToMultiType()
        pqt.layer_to_geopackage(
            pqt.create_layer_from_attr_geom(
                [{}], [geom], wkb = "MultiPolygon", crs = "EPSG:3857"
            ),
            fp_dis, crs = "EPSG:3857"
        )

    # multi-part to single-parts
    fp_sin = os.path.join(fp_opt, "step4_separated.gpkg")
    if not os.path.exists(fp_sin):
        print("Converting multi-part to single-parts...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:multiparttosingleparts"
        para = {"INPUT": fp_dis, "OUTPUT": fp_sin}
        run_processing(processing, tool, para, feedback = feedback)
    
    # refactor the layer fields
    fp_ref = os.path.join(fp_opt, "step5_refactored.gpkg")
    if not os.path.exists(fp_ref):
        print("Refactoring layer fields...")
        info = {k: v.geometry() for k, v in zone_feat.items()}
        layer_sin = QgsVectorLayer(fp_sin, "temporary", "ogr")
        feats_sin = [f for f in layer_sin.getFeatures()
                     if not f.geometry().isNull()]
        zfill_num = len(str(layer_sin.featureCount()))
        unload_layer(layer_sin)
        attrs, geoms = [], []
        for n, f in enumerate(tqdm(feats_sin, leave = False)):
            geom = f.geometry()
            pool = {}
            for zid, zgm in info.items():
                if zgm.intersects(geom):
                    if not zgm.contains(geom.centroid().asPoint()):
                        pool[zid] = qda.measureArea(zgm.intersection(geom))
                    else:
                        pool[zid] = 1e8
                        break
            if len(pool) == 0:
                raise Exception("No zone found!")
            zone_id = max(pool, key = pool.get)
            attr = {
                "id": "B" + str(n + 1).zfill(zfill_num),
                "zone_id": zone_id
            }
            attrs.append(attr)
            geoms.append(geom)
        # save the features
        if len(attrs) != 0 and len(geoms) != 0:
            pqt.layer_to_geopackage(
                pqt.create_layer_from_attr_geom(
                    attrs, geoms, wkb = "MultiPolygon", crs = "EPSG:3857"
                ), 
                output_path = fp_ref, crs = "EPSG:3857"
            )
        else:
            pqt.layer_to_geopackage(
                pqt.create_empty_layer(), fp_ref, crs = "EPSG:3857"
            )


# ----------------------------------------------------------------------- #
# sequential optimization for each group of features
def seq_optimization(pqt, num_workers, group_tbd, zone_feat, fp_vec, 
                     fp_wsp):
    assert num_workers == 1, "Single worker required."
    # iterate the buildings
    for k, group in tqdm(group_tbd.items(), total = len(group_tbd)):
        result = optimize_single_group(k, group, zone_feat, fp_vec, fp_wsp)
        # save the optimized features
        fp_pkg = result["fp_pkg"]
        attrs, geoms = result["attrs"], result["geoms"]
        if not attrs:
            continue
        pqt.layer_to_geopackage(
            pqt.create_layer_from_attr_geom(
                attrs, geoms, wkb = "MultiPolygon", crs = "EPSG:3857"
            ), 
            output_path = fp_pkg, crs = "EPSG:3857"
        )


# ----------------------------------------------------------------------- #
# parallel optimization for each group of features
def par_optimization(pqt, num_workers, group_tbd, zone_feat, fp_vec, 
                     fp_wsp):
    assert num_workers > 1, "Multiple workers required."
    # iterate the buildings
    futures = {}
    with ThreadPoolExecutor(max_workers = num_workers) as executor:
        # submit the optimization tasks for each group of features
        for k, group in group_tbd.items():
            future = executor.submit(
                optimize_single_group, k, group, zone_feat, fp_vec, fp_wsp
            )
            futures[future] = k
        for future in tqdm(as_completed(futures), total = len(futures)):
            result = future.result()
            # save the optimized features
            fp_pkg = result["fp_pkg"]
            attrs, geoms = result["attrs"], result["geoms"]
            if not attrs:
                continue
            pqt.layer_to_geopackage(
                pqt.create_layer_from_attr_geom(
                    attrs, geoms, wkb = "MultiPolygon", crs = "EPSG:3857"
                ), 
                output_path = fp_pkg, crs = "EPSG:3857"
            )


# ----------------------------------------------------------------------- #
# optimize all building polygons in a single group of features
def optimize_single_group(k, group, zone_feat, fp_vec, fp_wsp):
    # set the path
    fp_pkg = os.path.join(fp_wsp, f"{k}.gpkg")
    # optimize the features in the group
    attrs, geoms = [], []
    zone_imgs = {}
    for f in tqdm(group, leave = False):
        # retrieve the attributes and geometry
        zone_imgs, opt = optimize_feature(f, zone_feat, zone_imgs, fp_vec)
        if opt is not None:
            attrs.append(opt["attr"])
            geoms.append(opt["geom"])
    # save the optimized features
    return {"fp_pkg": fp_pkg, "attrs": attrs, "geoms": geoms}


# ----------------------------------------------------------------------- #
# optimize the building polygons
def optimize_feature(f, zone_feat, zone_imgs, fp_vec):
    # retrieve the attributes and geometry
    attr, geom = f.attributeMap(), f.geometry()
    # check the geometry
    multi_polygon = geom.asMultiPolygon()
    assert len(multi_polygon) == 1, "Only one polygon is expected."
    building = multi_polygon[0]  # get the building polygon
    # check the zone IDs
    zones = eval(attr["zones"])
    for zid in zones:
        if zid not in zone_imgs:
            fp_png = os.path.join(fp_vec, f"{zid}.png")
            zone_imgs[zid] = cv.imread(fp_png)
    # only one zone
    if len(zones) == 1:
        box = zone_feat[zones[0]].geometry().boundingBox()
        img = zone_imgs[zones[0]]
    # multiple zones, need to merge the zone_imgs
    else:
        ind = {}
        for zid in zones:
            row_index = int(zone_feat[zid].attributeMap()["row_index"])
            col_index = int(zone_feat[zid].attributeMap()["col_index"])
            ind[zid] = [row_index, col_index]
        row_min = min(pos[0] for pos in ind.values())
        col_min = min(pos[1] for pos in ind.values())
        h_shape = max(pos[0] for pos in ind.values()) - row_min + 1
        w_shape = max(pos[1] for pos in ind.values()) - col_min + 1

        info = {}
        for zid in zones:
            info[zid] = {
                "box": zone_feat[zid].geometry().boundingBox(),
                "img": zone_imgs[zid],
                "pos": [ind[zid][0] - row_min, ind[zid][1] - col_min]
            }
        # merge the bounding boxes
        x_min = min(info[zid]["box"].xMinimum() for zid in zones)
        x_max = max(info[zid]["box"].xMaximum() for zid in zones)
        y_min = min(info[zid]["box"].yMinimum() for zid in zones)
        y_max = max(info[zid]["box"].yMaximum() for zid in zones)
        box = QgsRectangle(x_min, y_min, x_max, y_max)
        # merge the zone_imgs based on the zone positions
        h = max(info[zid]["img"].shape[0] for zid in zones)
        w = max(info[zid]["img"].shape[1] for zid in zones)
        img = np.zeros((h * h_shape, w * w_shape, 3), dtype = np.uint8)
        for zid in zones:
            pos = info[zid]["pos"]
            img[pos[0] * h:(pos[0] + 1) * h, 
                pos[1] * w:(pos[1] + 1) * w] = info[zid]["img"]
    
    # modify the building pixels
    polygons = modify_building_pixels(building, box, img)
    # save the optimized building polygons
    if len(polygons) > 0: # Optimized polygons found.
        # append attributes and geometries
        attr_opt = {"id": attr["id"], "zone_id": zones[0]}
        geom_opt = QgsGeometry.fromPolygonXY(polygons)
        opt = {"attr": attr_opt, "geom": geom_opt}
    else: # No optimized polygons found, return the original geometry.
        attr_opt = {"id": attr["id"], "zone_id": zones[0]}
        geom_opt = geom
        opt = {"attr": attr_opt, "geom": geom_opt}
    
    # return
    return zone_imgs, opt


# ----------------------------------------------------------------------- #
# modify the building pixels based on the RGB of the neighboring pixels
def modify_building_pixels(building, box, img, max_iter = 5, 
                           target_rgb = (249, 250, 243), threshold = 25):
    # get the bounding box of the building and the image dimensions
    x_min, x_max = box.xMinimum(), box.xMaximum()
    y_min, y_max = box.yMinimum(), box.yMaximum()
    h, w = img.shape[0], img.shape[1]
    # convert the building coordinates to pixel coordinates
    pixel_coords = []
    for part in building:
        pixel_part = []
        for x, y in part:
            px = int((x - x_min) / (x_max - x_min) * w)
            py = int((y_max - y) / (y_max - y_min) * h)
            pixel_part.append((px, py))
        pixel_coords.append(pixel_part)
    
    # outer contour of the building polygon
    outer_coords = np.array(pixel_coords[0], dtype = np.int32)
    # create a binary mask for the building
    mask = np.zeros((h, w), dtype = np.uint8)
    cv.fillPoly(mask, [outer_coords], 255)
    # modify the building pixels
    kernel = np.ones((3, 3), dtype = np.uint8)
    for _ in range(max_iter):
        # dilate the mask with 1-pixel width
        img_dilated = cv.dilate(mask, kernel, iterations = 1)
        # identify the candidate pixels for expansion 
        # (dilated pixels that are not in the original mask)
        candidate = (img_dilated > 0) & (mask == 0)
        if not np.any(candidate):
            break
        # get the RGB values of the candidate pixels
        candidate_pixels = img[candidate]
        # calculate the color distance from the target RGB
        diff = np.abs(candidate_pixels - target_rgb)
        dist = np.sqrt(np.sum(diff ** 2, axis = -1))
        # identify the pixels that are within the threshold distance
        accepted = np.zeros((h, w), dtype = bool)
        accepted[candidate] = dist < threshold
        # if no pixels are accepted, stop the expansion
        if not np.any(accepted):
            break
        # update the mask with the accepted pixels
        mask[accepted] = 255
    
    # inner holes
    for hole in pixel_coords[1:]:
        inner_coords = np.array(hole, dtype = np.int32)
        temp = np.zeros((h, w), dtype = np.uint8)
        cv.fillPoly(temp, [inner_coords], 255)
        for _ in range(max_iter):
            # erode the hole pixels with 1-pixel width
            temp_eroded = cv.erode(temp, kernel, iterations = 1)
            # identify the candidate pixels for erosion
            candidate = (temp_eroded == 0) & (temp > 0)
            if not np.any(candidate):
                break
            # get the RGB values of the candidate pixels
            candidate_pixels = img[candidate]
            # calculate the color distance from the target RGB
            diff = np.abs(candidate_pixels - target_rgb)
            dist = np.sqrt(np.sum(diff ** 2, axis = -1))
            # identify the pixels that are within the threshold distance
            accepted = np.zeros((h, w), dtype = bool)
            accepted[candidate] = dist < threshold
            # if no pixels are accepted, stop the erosion
            if not np.any(accepted):
                break
            # update the temp mask with the accepted pixels
            temp[accepted] = 0
        # update the building mask to fill the eroded hole
        mask[temp == 255] = 0

    # get the contour of the modified building pixels
    contours, _ = cv.findContours(
        mask, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE
    )
    # convert the contour to polygon geometry
    polygons = []
    for contour in contours:
        if len(contour) < 3:
            continue
        polygon = []
        for point in contour:
            px, py = point[0]
            x = x_min + (px / w) * (x_max - x_min)
            y = y_max - (py / h) * (y_max - y_min)
            polygon.append(QgsPointXY(x, y))
        polygons.append(polygon)
    # return the modified building polygons
    return polygons


# ----------------------------------------------------------------------- #
# post-processing (regularize and filter the building polygons)
def get_processed_layer(processing, pqt, num_workers, prefix, d,
                        fp_exp, fp_aux, min_area = 8.0):
    
    # set the path
    fp_opt = os.path.join(fp_exp, "optimized")
    fp_pro = os.path.join(fp_exp, "processed")
    for f in [fp_pro]:
        if not os.path.exists(f):
            os.makedirs(f)

    # set the distance area calculator
    qda = QgsDistanceArea()

    # regularize the building polygons
    fp_inp = os.path.join(fp_opt, "step5_refactored.gpkg")
    fp_reg = os.path.join(fp_pro, "step1_regularized.gpkg")
    if not os.path.exists(fp_reg):
        print("Regularizing building polygons...")
        regularize_building_layer(fp_inp, fp_reg)
    
    # filter, refactor and export the building polygons to EPSG:4326
    fp_ref = os.path.join(fp_pro, "step2_refactored.gpkg")
    cached = False
    if os.path.exists(fp_ref):
        layer = QgsVectorLayer(fp_ref, "temporary", "ogr")
        cached = layer.isValid() and layer.crs().authid() == "EPSG:4326"
        unload_layer(layer)
    if not cached:
        print("Refactoring layer fields...")
        layer_reg = QgsVectorLayer(fp_reg, "temporary", "ogr")
        feats_reg = [f for f in layer_reg.getFeatures()
                     if not f.geometry().isNull()]
        unload_layer(layer_reg)
        areas_sts = [qda.measureArea(f.geometry()) >= min_area 
                     for f in feats_reg]
        zfill_num = len(str(sum(areas_sts)))
        assert zfill_num <= 6, "Too many buildings!"
        attrs, geoms = [], []
        for n, f in enumerate(tqdm(feats_reg, leave = False)):
            if not areas_sts[n]:
                continue
            attrs.append({
                "id": f["id"],
                "uid": prefix + "_B" + str(len(attrs) + 1).zfill(6),
                "zone_id": f.attributeMap()["zone_id"],
                "district": d,
                "type": "",
                "year": "",
                "height": ""
            })
            geoms.append(f.geometry())
        # save the features
        assert len(attrs) != 0 and len(geoms) != 0, "No valid buildings!"
        pqt.layer_to_geopackage(
            pqt.create_layer_from_attr_geom(
                attrs, geoms, wkb = "MultiPolygon", crs = "EPSG:3857"
            ), 
            output_path = fp_ref, crs = "EPSG:4326"
        )

    # repair the exported geometries or restore the original polygons
    fp_val = os.path.join(fp_pro, "step3_validated.gpkg")
    if not cached or not os.path.exists(fp_val):
        print("Validating building geometries...")
        validate_building_layer(fp_ref, fp_inp, fp_val)

    # export with a layer name matching the final filename
    os.makedirs(fp_aux, exist_ok = True)
    fp_out = os.path.join(fp_aux, f"{d}.gpkg")
    layer_val = QgsVectorLayer(fp_val, "temporary", "ogr")
    try:
        if not layer_val.isValid():
            raise RuntimeError("Invalid validated building layer.")
        features = list(layer_val.getFeatures())
        geoms = [shapely.from_wkb(bytes(f.geometry().asWkb()))
                 for f in features]
        save_building_layer(layer_val, features, geoms, fp_out,
                            validated = True)
    finally:
        unload_layer(layer_val)


# ----------------------------------------------------------------------- #
# validate exported buildings with a fallback to their source polygons
def validate_building_layer(fp_inp, fp_src, fp_out):
    layer = QgsVectorLayer(fp_inp, "temporary", "ogr")
    source = QgsVectorLayer(fp_src, "temporary", "ogr")
    try:
        if not all(l.isValid() and l.crs().isValid()
                   for l in [layer, source]):
            raise RuntimeError("Invalid building layer or CRS.")
        original = {f["id"]: f.geometry() for f in source.getFeatures()}
        if len(original) != source.featureCount():
            raise RuntimeError("Duplicate source building IDs.")
        transform = QgsCoordinateTransform(
            source.crs(), layer.crs(),
            QgsProject.instance().transformContext()
        )
        fields = QgsFields(layer.fields())
        index = fields.indexFromName("id")
        if index < 0:
            raise RuntimeError("Missing source building IDs.")
        fields.remove(index)
        features, geoms = list(layer.getFeatures()), []
        counts = {s: 0 for s in ["unchanged", "repaired", "original"]}
        for feature in tqdm(features, desc = "Validating", leave = False):
            geometry = feature.geometry()
            shape = (shapely.MultiPolygon() if geometry.isNull() else
                     shapely.from_wkb(bytes(geometry.asWkb())))
            status = "unchanged" if valid_building(shape) else "repaired"
            geom = repair_building(shape)
            if geom is not None:
                geometry.fromWkb(shapely.to_wkb(geom))
                if not geometry.isGeosValid():
                    geom = None
            if geom is None:
                geometry = original.get(feature["id"])
                if geometry is None:
                    raise RuntimeError(
                        f"Missing original building: {feature['uid']}"
                    )
                geometry = QgsGeometry(geometry)
                geom = (shapely.MultiPolygon() if geometry.isNull() else
                        shapely.from_wkb(bytes(geometry.asWkb())))
                geom = transform_building(geom, transform)
                geometry.fromWkb(shapely.to_wkb(geom))
                if (not valid_building(geom)
                        or not geometry.isGeosValid()):
                    reason = shapely.is_valid_reason(geom)
                    raise RuntimeError(
                        f"Invalid original building: {feature['uid']} "
                        f"({feature['id']}): {reason}; "
                        f"empty={geom.is_empty}, area={geom.area}"
                    )
                geom = shapely.MultiPolygon(shapely.get_parts(geom))
                status = "original"
            counts[status] += 1
            geoms.append(geom)
            attrs = feature.attributes()
            del attrs[index]
            feature.setFields(fields)
            feature.setAttributes(attrs)
        save_building_layer(layer, features, geoms, fp_out,
                            fields = fields, validated = True)
        print(f"Building validation: {counts}")
    finally:
        unload_layer(layer)
        unload_layer(source)


# ----------------------------------------------------------------------- #
# keep only polygonal area and remove numerical repair fragments
def repair_building(geom):
    if valid_building(geom):
        return shapely.MultiPolygon(shapely.get_parts(geom))
    try:
        fixed = shapely.make_valid(geom, method = "structure",
                                   keep_collapsed = False)
        parts = [p for p in shapely.get_parts(shapely.get_parts(fixed))
                 if p.geom_type == "Polygon"]
        area = sum(p.area for p in parts)
        fixed = shapely.MultiPolygon([
            p for p in parts if p.area > area * 1e-10
        ])
        return fixed if valid_building(fixed) else None
    except shapely.errors.GEOSException:
        return None


# ----------------------------------------------------------------------- #
# require nonempty, valid polygons with positive area
def valid_building(geom):
    return (geom.geom_type in ["Polygon", "MultiPolygon"]
            and not geom.is_empty and geom.is_valid and geom.area > 0)


# ----------------------------------------------------------------------- #
# regularize a building layer in a local metric coordinate system
def regularize_building_layer(fp_inp, fp_out):
    if os.path.exists(fp_out):
        return
    layer = QgsVectorLayer(fp_inp, "temporary", "ogr")
    try:
        if not layer.isValid() or not layer.crs().isValid():
            raise RuntimeError("Invalid input building layer or CRS.")
        features, source = list(layer.getFeatures()), []
        for feature in tqdm(features, desc = "Reading", leave = False):
            geom = feature.geometry()
            if geom.isNull() or geom.isEmpty():
                raise RuntimeError(f"Empty building: {feature.id()}")
            shape = shapely.from_wkb(bytes(geom.asWkb()))
            if (shape.geom_type not in ["Polygon", "MultiPolygon"]
                    or not shape.is_valid or shape.area <= 0):
                raise RuntimeError(f"Invalid building: {feature.id()}")
            source.append(shapely.MultiPolygon(shapely.get_parts(shape)))
        context = QgsProject.instance().transformContext()
        crs = (building_metric_crs(layer, context) if features
               else layer.crs())
        forward = QgsCoordinateTransform(layer.crs(), crs, context)
        backward = QgsCoordinateTransform(crs, layer.crs(), context)
        original = [transform_building(g, forward) for g in
                    tqdm(source, desc = "Projecting", leave = False)]

        def restore(geom):
            exported = transform_building(geom, backward)
            return transform_building(exported, forward), exported

        _, geoms, details = regularize_buildings(
            original, restore = restore
        )
        geoms = [source[i] if d[0] == "original" else geoms[i]
                 for i, d in enumerate(details)]
        save_regularized_layer(layer, features, geoms, details, fp_out)
        counts = {s: sum(d[0] == s for d in details) for s in
                  ["orthogonalized", "simplified", "original"]}
        print(f"Building regularization: {counts}")
    finally:
        if layer.isValid():
            layer.dataProvider().reloadData()
        sip.delete(layer)


# ----------------------------------------------------------------------- #
# choose a local metric coordinate system
def building_metric_crs(layer, context):
    transform = QgsCoordinateTransform(
        layer.crs(), QgsCoordinateReferenceSystem("EPSG:4326"), context
    )
    center = transform.transform(layer.extent().center())
    zone = min(60, max(1, int((center.x() + 180) // 6) + 1))
    epsg = (32600 if center.y() >= 0 else 32700) + zone
    return QgsCoordinateReferenceSystem(f"EPSG:{epsg}")


# ----------------------------------------------------------------------- #
# transform a shapely geometry through QGIS
def transform_building(geom, transform):
    geometry = QgsGeometry()
    geometry.fromWkb(shapely.to_wkb(geom))
    geometry.transform(transform)
    return shapely.from_wkb(bytes(geometry.asWkb()))


# ----------------------------------------------------------------------- #
# select regularized candidates and roll back new overlaps
def regularize_buildings(original, restore = None):
    original = np.asarray(original, dtype = object)
    candidates, output = original.copy(), original.copy()
    neighbors = building_neighbors(original)
    protected = set(neighbors.ravel())
    existing = set(map(tuple, neighbors.T))
    states = np.full(len(original), 6, dtype = np.int8)
    default = ("original", "quality_limits_or_unchanged", 0, 1, 0, 0)
    details = [default for _ in original]

    def select(i, start = 0, reason = ""):
        center = original[i].centroid
        local = translate(original[i], -center.x, -center.y)
        for state in range(start, 6):
            tolerance = (0.25, 0.125, 0.0625)[state % 3]
            simple = local.simplify(tolerance, preserve_topology = True)
            simple = shapely.MultiPolygon(shapely.get_parts(simple))
            candidate, status = simple, "simplified"
            if state < 3:
                parts = [regularize_polygon(p)
                         for p in shapely.get_parts(simple)]
                if not any(p[1] for p in parts):
                    continue
                candidate = shapely.MultiPolygon([
                    p[0] if p[0] is not None else s
                    for p, s in zip(parts, shapely.get_parts(simple))
                ])
                status = "orthogonalized"
            if candidate.equals(local):
                continue
            candidate = translate(candidate, center.x, center.y)
            checked, exported = candidate, candidate
            if restore is not None:
                checked, exported = restore(candidate)
            metrics = building_metrics(original[i], checked)
            if metrics is None:
                continue
            candidates[i], output[i], states[i] = checked, exported, state
            fallback = "lower_tolerance" if tolerance < 0.25 else ""
            details[i] = (status, reason or fallback, *metrics, tolerance)
            return
        candidates[i], output[i], states[i] = original[i], original[i], 6
        details[i] = (default[0], reason or default[1], *default[2:])

    for i in tqdm(range(len(original)), desc = "Regularizing",
                  leave = False):
        if i in protected:
            details[i] = (default[0], "original_touching", *default[2:])
        else:
            select(i)
    while True:
        pairs = building_neighbors(candidates, min_overlap = 0.01)
        conflicts = [p for p in pairs.T if tuple(p) not in existing]
        if not conflicts:
            break
        affected = [i for i in np.unique(conflicts) if states[i] < 6]
        if not affected:
            raise RuntimeError("Failed to resolve building overlaps.")
        for i in tqdm(affected, desc = "Rolling back", leave = False):
            select(i, int(states[i]) + 1, "overlap_fallback")
    return candidates, output, details


# ----------------------------------------------------------------------- #
# write a verified geopackage with typed diagnostic fields
def save_regularized_layer(layer, features, geoms, details, path):
    fields = QgsFields(layer.fields())
    for name in ["reg_status", "reg_reason", "area_change_pct", "iou",
                 "boundary_m", "simplify_m"]:
        if fields.indexFromName(name) >= 0:
            raise RuntimeError(f"Diagnostic field already exists: {name}")
        kind = (QMetaType.Type.QString if name.startswith("reg_")
                else QMetaType.Type.Double)
        fields.append(QgsField(name, kind))
    save_building_layer(layer, features, geoms, path, fields, details)


# ----------------------------------------------------------------------- #
# write typed building fields and verify before replacing the output
def save_building_layer(layer, features, geoms, path, fields = None,
                        details = None, validated = False):
    fields = QgsFields(layer.fields()) if fields is None else fields
    details = [() for _ in features] if details is None else details
    options = QgsVectorFileWriter.SaveVectorOptions()
    options.driverName = "GPKG"
    options.fileEncoding = "UTF-8"
    options.layerName = pathlib.Path(path).stem
    options.layerOptions = ["FID=fid", "SPATIAL_INDEX=YES"]
    partial = path + ".partial.gpkg"
    try:
        writer = QgsVectorFileWriter.create(
            partial, fields, QgsWkbTypes.MultiPolygon, layer.crs(),
            QgsProject.instance().transformContext(), options
        )
        try:
            if writer.hasError() != QgsVectorFileWriter.NoError:
                raise RuntimeError(writer.errorMessage())
            for i, feature in enumerate(tqdm(
                features, desc = "Writing", leave = False
            )):
                saved = QgsFeature(fields)
                saved.setId(feature.id())
                attrs = feature.attributes() + list(details[i])
                saved.setAttributes(attrs)
                geom = QgsGeometry()
                geom.fromWkb(shapely.to_wkb(geoms[i]))
                saved.setGeometry(geom)
                if not writer.addFeature(saved):
                    raise RuntimeError(writer.lastError())
        finally:
            del writer
        check_building_layer(partial, layer, features, geoms, fields,
                             details, validated)
        os.replace(partial, path)
    finally:
        if os.path.exists(partial):
            os.remove(partial)


# ----------------------------------------------------------------------- #
# find intersecting building pairs using a spatial index
def building_neighbors(geoms, min_overlap = None):
    pairs = shapely.STRtree(geoms).query(geoms, predicate = "intersects")
    pairs = pairs[:, pairs[0] < pairs[1]]
    if min_overlap is not None and pairs.shape[1]:
        areas = shapely.area(shapely.intersection(
            geoms[pairs[0]], geoms[pairs[1]]
        ))
        pairs = pairs[:, areas > min_overlap]
    return pairs


# ----------------------------------------------------------------------- #
# regularize the exterior and interior rings in the same direction
def regularize_polygon(polygon):
    points = np.asarray(polygon.exterior.coords)[:, :2][:-1]
    edges = np.roll(points, -1, axis = 0) - points
    weights = np.sum(edges ** 2, axis = 1)
    angles = np.arctan2(edges[:, 1], edges[:, 0])
    moment = np.sum(weights * np.exp(4j * angles))
    if weights.sum() == 0 or abs(moment) / weights.sum() < 0.4:
        return None, False
    theta = np.angle(moment) / 4
    try:
        rings = [regularize_ring(r, theta)
                 for r in [polygon.exterior, *polygon.interiors]]
        candidate = shapely.Polygon(rings[0][0],
                                    [r[0] for r in rings[1:]])
        return candidate, any(r[1] for r in rings)
    except (ValueError, ArithmeticError):
        return None, False


# ----------------------------------------------------------------------- #
# check building topology, area, overlap and boundary displacement
def building_metrics(original, candidate):
    if candidate.is_empty or not candidate.is_valid or candidate.area <= 0:
        return None
    parts = [shapely.get_parts(g) for g in [original, candidate]]
    if len(parts[0]) != len(parts[1]):
        return None
    holes = [shapely.get_num_interior_rings(p) for p in parts]
    if not np.array_equal(*holes):
        return None
    change = (candidate.area - original.area) / original.area
    if abs(change) > 0.05:
        return None
    try:
        iou = original.intersection(candidate).area
        iou /= original.union(candidate).area
    except shapely.errors.GEOSException:
        return None
    if iou < 0.90:
        return None
    if original.boundary.hausdorff_distance(candidate.boundary) > 0.5:
        return None
    distance = building_boundary_distance(original, candidate)
    if distance > 0.5:
        return None
    return 100 * change, iou, distance


# ----------------------------------------------------------------------- #
# verify exported geometries, attributes and spatial index
def check_building_layer(path, layer, features, geoms, fields, details,
                         validated = False):
    result = QgsVectorLayer(path, "temporary", "ogr")
    iterator = None
    try:
        if not result.isValid() or result.crs() != layer.crs():
            raise RuntimeError("Invalid exported building layer.")
        if result.featureCount() != len(features):
            raise RuntimeError("Building count changed during export.")
        if result.fields().count() != fields.count():
            raise RuntimeError("Building field count changed.")
        for i, field in enumerate(fields):
            saved = result.fields()[i]
            if (saved.name() != field.name()
                    or saved.type() != field.type()):
                raise RuntimeError("Building field types changed.")
        indices = {f.id(): i for i, f in enumerate(features)}
        iterator = result.getFeatures()
        for feature in tqdm(iterator, total = len(features),
                            desc = "Checking", leave = False):
            i = indices.get(feature.id())
            if i is None:
                raise RuntimeError("Building feature IDs changed.")
            expected = features[i].attributes() + list(details[i])
            geom = shapely.from_wkb(bytes(feature.geometry().asWkb()))
            if validated and (not valid_building(geom)
                              or not feature.geometry().isGeosValid()):
                raise RuntimeError(f"Invalid exported building: {i}")
            if (feature.attributes() != expected
                    or not geom.equals_exact(geoms[i], 0)):
                raise RuntimeError("Building data changed during export.")
        uri = pathlib.Path(path).resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri = True)) as db:
            table, column = db.execute(
                "SELECT table_name, column_name "
                "FROM gpkg_geometry_columns"
            ).fetchone()
            index = f"rtree_{table}_{column}"
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name = ?",
                              (index,)).fetchone():
                raise RuntimeError("Missing building spatial index.")
    finally:
        if iterator is not None:
            iterator.close()
        if result.isValid():
            result.dataProvider().reloadData()
        sip.delete(result)


# ----------------------------------------------------------------------- #
# regularize a ring with minimum vertex displacement
def regularize_ring(ring, theta):
    points = np.asarray(ring.coords)[:, :2][:-1]
    n = len(points)
    center = points.mean(axis = 0)
    local = points - center
    edges = np.roll(local, -1, axis = 0) - local
    angles = np.arctan2(edges[:, 1], edges[:, 0])
    turn = np.pi / 2
    target = theta + np.round((angles - theta) / turn) * turn
    deviation = abs(np.angle(np.exp(1j * (angles - target))))
    use = deviation <= np.deg2rad(15)
    changed = np.any(use & (deviation > np.deg2rad(0.001)))
    angles = np.where(use, target, angles)
    normals = np.column_stack([-np.sin(angles), np.cos(angles)])
    idx = np.arange(n)
    cols = np.column_stack([2 * idx, 2 * idx + 1,
                            2 * ((idx + 1) % n),
                            2 * ((idx + 1) % n) + 1]).ravel()
    matrix = coo_matrix(
        (np.column_stack([-normals, normals]).ravel(),
         (np.repeat(idx, 4), cols)), shape = (n, 2 * n)
    ).tocsr()
    original = local.ravel()
    result = lsmr(matrix.T, original, atol = 1e-11, btol = 1e-11,
                  maxiter = max(100, 10 * n))
    adjusted = original - matrix.T @ result[0]
    if np.max(abs(matrix @ adjusted)) > 1e-7:
        raise ValueError("Failed to constrain ring directions.")
    adjusted = adjusted.reshape(n, 2) + center
    old, new = ring_turns(points), ring_turns(adjusted)
    if np.any((old != 0) & (new != 0) & (old != new)):
        raise ValueError("Regularization reversed a corner.")
    return adjusted, changed


# ----------------------------------------------------------------------- #
# certify continuous boundary distance with a sampling error bound
def building_boundary_distance(original, candidate):
    boundaries = [original.boundary, candidate.boundary]
    if boundaries[0].equals(boundaries[1]):
        return 0.0
    step = 0.1
    for _ in range(6):
        distances = []
        for a, b in [boundaries, boundaries[::-1]]:
            coords = shapely.get_coordinates(shapely.segmentize(a, step))
            distances.append(shapely.distance(shapely.points(coords), b))
        observed = max(float(d.max()) for d in distances)
        upper = observed + step / 2 + 1e-9
        if observed > 0.5 or upper <= 0.5:
            return upper
        step /= 2
    return upper


# ----------------------------------------------------------------------- #
# get the turn signs of a polygon ring
def ring_turns(points):
    edges = np.roll(points, -1, axis = 0) - points
    prev = np.roll(edges, 1, axis = 0)
    cross = prev[:, 0] * edges[:, 1] - prev[:, 1] * edges[:, 0]
    scale = np.linalg.norm(prev, axis = 1)
    scale *= np.linalg.norm(edges, axis = 1)
    return np.where(abs(cross) > scale * np.sin(np.deg2rad(1)),
                    np.sign(cross), 0)


# ----------------------------------------------------------------------- #
# unload vector layer
def unload_layer(layer):
    if layer.isValid():
        layer.dataProvider().reloadData()
    sip.delete(layer)


# ----------------------------------------------------------------------- #
# run processing and unload temporary layers
def run_processing(processing, tool, para, feedback = None):
    from processing.tools.dataobjects import createContext
    context = createContext(feedback)
    try:
        return processing.run(tool, para, feedback = feedback,
                              context = context)
    finally:
        store = context.temporaryLayerStore()
        for layer in store.mapLayers().values():
            if layer.isValid() and layer.providerType() == "ogr":
                layer.dataProvider().reloadData()
        store.removeAllMapLayers()
