# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script extracts the building parameters.
"""

import os
import configparser
import argparse
import math
import json
import re

from qgis.core import *
from tqdm import tqdm


# ----------------------------------------------------------------------- #
# main function
def extract_building(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_src = os.path.join(fp_dir, "preparation", "geopackage")
    fp_bld = os.path.join(fp_src, "complex.gpkg|layername=building_crs4326")
    fp_dmp = os.path.join(fp_dir, "preparation", "parameter")
    fp_out = os.path.join(fp_dmp, "building.csv")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print("Parameters for building have already been extracted.")
        return
    
    # load the building layer
    vlayer = QgsVectorLayer(fp_bld, "temporary", "ogr")
    fields = vlayer.fields().names()
    features = list(vlayer.getFeatures())
    data = [f.attributes() for f in features]
    # correct the building parameters
    correct_use_type(data, fields, fp_dir)
    correct_construction_year(data, fields, fp_dir)
    correct_height(data, fields, fp_dir, features, vlayer.crs())
    # convert the data into a dataframe and store as csv file
    df = pd.DataFrame(data, columns = fields)
    df.to_csv(fp_out, index = True)


# ----------------------------------------------------------------------- #
# correct the building use types
def correct_use_type(data, fields, fp_dir):

    fp_osm = os.path.join(fp_dir, "collection", "osm", "osmium", 
                          "building.json")
    restored = 0
    osm_yes = None
    for attr in tqdm(data):
        value = attr[fields.index("use_type")]
        if ((QgsVariantUtils.isNull(value) or str(value).strip() == "")
                and attr[fields.index("source")] == "osm"):
            uid = re.fullmatch(r"OSM_([WR])([0-9]+)(?:_[0-9]+)?",
                               str(attr[fields.index("uid")]))
            if uid is not None:
                if osm_yes is None:
                    osm_yes = load_osm_yes(fp_osm)
                osm_type = {"W": "way", "R": "relation"}[uid[1]]
                if (osm_type, uid[2]) in osm_yes:
                    attr[fields.index("use_type")] = "yes"
                    restored += 1
    print(f"Restored 'yes' use types for {restored} buildings.")


# ----------------------------------------------------------------------- #
# correct the building construction years
def correct_construction_year(data, fields, fp_dir):
    pass


# ----------------------------------------------------------------------- #
# correct the building heights
def correct_height(data, fields, fp_dir, features, crs):

    fp_ref = os.path.join(fp_dir, "collection", "estate", "atlas.gpkg")
    # load the reference once; missing atlas data do not block extraction
    layer_ref, transform = None, None
    if os.path.exists(fp_ref):
        layer_ref = QgsVectorLayer(fp_ref + "|layername=atlas", "atlas", "ogr")
        if (not layer_ref.isValid() or not layer_ref.crs().isValid()
                or "height" not in layer_ref.fields().names()):
            raise ValueError(
                f"Invalid atlas layer, height field or CRS: {fp_ref}"
            )
        if not crs.isValid():
            raise ValueError("Invalid building CRS.")
        transform = QgsCoordinateTransform(
            crs, layer_ref.crs(), QgsProject.instance()
        )
    else:
        print("Atlas data are missing; checking height validity only.")
    removed = 0
    for i, f in enumerate(tqdm(features)):
        if detect_anomaly(f, layer_ref, transform):
            data[i][fields.index("height")] = ""
            removed += 1
    print(f"Cleared {removed} building heights out of {len(data)} buildings.")


# ----------------------------------------------------------------------- #
# index OSM records that explicitly carry building=yes
def load_osm_yes(fp):

    try:
        with open(fp, "r", encoding = "utf-8") as f:
            info = json.load(f)
    except FileNotFoundError:
        print(f"OSM building data are missing; leaving empty use types "
              f"unchanged: {fp}")
        return set()
    if not isinstance(info, dict):
        raise ValueError(f"Invalid OSM building data: {fp}")
    return {
        (record["type"], osm_id)
        for osm_id, record in info.items()
        if isinstance(record, dict)
        and record.get("type") in ("way", "relation")
        and isinstance(record.get("tags"), dict)
        and record["tags"].get("building") == "yes"
    }


# ----------------------------------------------------------------------- #
# identify height anomalies
def detect_anomaly(feature, layer_ref, transform, ratio = 10, difference = 50,
                   distance = 30, neighbor_difference = 300):

    value = feature["height"]
    if QgsVariantUtils.isNull(value) or str(value).strip() == "":
        return False
    try:
        height = float(value)
    except (TypeError, ValueError):
        return True
    if not math.isfinite(height) or height <= 0:
        return True
    if layer_ref is None or height <= min(difference, neighbor_difference):
        return False

    geom = feature.geometry()
    if geom.area() <= 0 or not geom.isGeosValid():
        return False
    geom.transform(transform)

    reference = get_reference_height(geom, layer_ref)
    # Nearby buildings are a fallback only when no reliable overlap exists.
    if reference == 0 and height > neighbor_difference and distance > 0:
        reference = get_reference_height(geom, layer_ref, distance)
        difference = neighbor_difference
    return (reference > 0 and height > ratio * reference
            and height - reference > difference)


# ----------------------------------------------------------------------- #
# get the highest valid atlas height from overlaps or a metric neighborhood
def get_reference_height(geom, layer_ref, distance = 0):

    geom = QgsGeometry(geom)
    extent = geom.boundingBox()
    metric = None
    if distance > 0:
        # Use the local UTM zone so the search radius is in ground meters.
        point = QgsCoordinateTransform(
            layer_ref.crs(), QgsCoordinateReferenceSystem("EPSG:4326"),
            QgsProject.instance()
        ).transform(geom.centroid().asPoint())
        zone = min(60, int((point.x() + 180) // 6) + 1)
        crs = QgsCoordinateReferenceSystem(
            f"EPSG:{(32600 if point.y() >= 0 else 32700) + zone}"
        )
        metric = QgsCoordinateTransform(
            layer_ref.crs(), crs, QgsProject.instance()
        )
        geom.transform(metric)
        extent = geom.boundingBox()
        extent.grow(distance)
        extent = metric.transformBoundingBox(
            extent, Qgis.TransformDirection.Reverse
        )

    reference = 0
    request = QgsFeatureRequest().setFilterRect(extent)
    for f in layer_ref.getFeatures(request):
        try:
            value = float(f["height"])
        except (TypeError, ValueError):
            continue
        if not math.isfinite(value) or value <= 0:
            continue
        other = f.geometry()
        if other.area() <= 0 or not other.isGeosValid():
            continue
        if metric is not None:
            other.transform(metric)
            separation = geom.distance(other)
            match = 0 <= separation <= distance
        else:
            overlap = geom.intersection(other).area()
            match = overlap >= max(0.5 * min(geom.area(), other.area()),
                                   0.1 * geom.area())
        if match:
            reference = max(reference, value)
    return reference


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

        # main function
        extract_building(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
