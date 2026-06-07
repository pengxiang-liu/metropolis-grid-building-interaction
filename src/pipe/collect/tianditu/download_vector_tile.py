# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script collect the vector tile data from the TianDiTu database for 
Chinese cities.
"""

import os
import configparser
import argparse
import json
import time
import random
import numpy as np

from qgis.core import *
from tqdm import tqdm
from datetime import datetime, timedelta
from PIL import Image


# ----------------------------------------------------------------------- #
# download the vector tile data from TianDiTu
def download_vector_tile(config, args, processing, pqt):

    # get the arguments
    city, ppm = args.city, args.ppm
    hv = f"{args.spacing}x{args.spacing}"
    # set the path
    fp_log = os.path.join(config.get("path", ".tmp"), "logging")
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_csv = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_bnd = os.path.join(fp_dir, "collection", "boundary")
    fp_net = os.path.join(fp_bnd, "fishnet", f"fishnet_{hv}_crs3857.gpkg")
    fp_dmp = os.path.join(fp_dir, "collection", "tianditu", "vector")
    fp_sts = os.path.join(fp_log, "tianditu_api_key_status.json")
    for f in [fp_log, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # read the city info
    df_csv = pd.read_csv(fp_csv)
    df_row = df_csv[df_csv["city_ascii"] == args.city].iloc[0]
    if df_row["country/region"] not in ["China", "Hong Kong"]:
        print(f"{city} is not in China, skip TianDiTu data collection.")
        return
    
    # create initial logging file if not exist
    if not os.path.exists(fp_sts):
        content = {
            f"K{n}": {"available": True, "time": "2024-01-01 00:00:00"}
            for n in np.arange(1, 2)
        }
        with open(fp_sts, "w") as f:
            json.dump(content, f, indent = 4)

    # load the layer and get the features
    layer_net = QgsVectorLayer(fp_net, "temporary", "ogr")
    feats_net = {f.attributeMap()["zone_id"]: f.geometry().boundingBox()
                 for f in layer_net.getFeatures()}
    # district-zone mapping (district name -> {zone id -> zone bounding box})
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
        print(f"District: {d} ({n + 1}/{len(dist_zone)}) - Vector")
        if len(zone_bbox) == len(os.listdir(os.path.join(fp_dmp, d))):
            print(f"Vector tiles for {d} have already been collected.")
            continue  # skip if the data has been collected
        task_pool = []
        for z, bbox_geom in tqdm(zone_bbox.items()):
            fp_img = os.path.join(fp_dmp, d, f"{z}.png")
            # if os.path.exists(fp_img):
            #     if check_pixel_validity(fp_img) == False:
            #         print(f"Invalid image detected: {fp_img}.")
            #         os.remove(fp_img)
            if not os.path.exists(fp_img):
                task_pool.append((bbox_geom, fp_img))
        for bbox_geom, fp_img in tqdm(task_pool):
            retrieve_data(pqt, bbox_geom, fp_img, fp_sts, ppm)


# ----------------------------------------------------------------------- #
# retrieve the data from TianDiTu
def retrieve_data(pqt, bbox_geom, fp_img, fp_sts, ppm):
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
    # check if the image's white or black pixels exceed 20%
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
    # check if the key's statistic has been reset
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
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Beijing",
                        help = "city name")
    parser.add_argument("--district", type = str, default = None,
                        help = "district name (optional)")
    parser.add_argument("--spacing", type = int, default = 1000,
                        help = "H/V spacing of each cell in meters")
    parser.add_argument("--ppm", type = int, default = 4,
                        help = "pixel per meter")
    parser.add_argument("--num_workers", type = int, default = 8,
                        help = "number of workers for parallel processing")
    
    # parse the arguments and return
    args = parser.parse_args()
    return args


# ----------------------------------------------------------------------- #
# debug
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
    download_vector_tile(config, args, processing, pqt)

    # remove the provider and layer registries from memory
    qgis_app.exitQgis()