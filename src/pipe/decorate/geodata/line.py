# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script exports the power line information for the target city.
"""

import os
import math
import configparser
import argparse
import tempfile
import requests

from qgis.core import *
from qgis.PyQt.QtCore import QMetaType


# ----------------------------------------------------------------------- #
# export power line data
def export_line(config, args, processing, pqt):

    # get the arguments
    city = args.city
    distance = args.distance
    if not math.isfinite(distance) or distance < 0:
        raise ValueError("Buffer distance must be finite and non-negative.")

    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "download",
                          "geofabrik", "power_line.parquet")
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_bnd = os.path.join(fp_dir, "collection", "boundary", f"{city}.geojson")
    fp_dmp = os.path.join(fp_dir, "decoration", "geodata")
    fp_out = os.path.join(fp_dmp, "line.gpkg")
    os.makedirs(fp_dmp, exist_ok = True)

    # download the power line data if the cache is missing
    url = "https://parquetry.geomermaids.com/gmwid/latest/power_line.parquet"
    if not os.path.exists(fp_tmp):
        fp_cache = os.path.dirname(fp_tmp)
        os.makedirs(fp_cache, exist_ok = True)
        with tempfile.TemporaryDirectory(dir = fp_cache) as tmp_dir:
            fp_part = os.path.join(tmp_dir, "power_line.parquet")
            with requests.get(url, stream = True) as r, open(fp_part, "wb") as f:
                r.raise_for_status()
                for chunk in r.iter_content(chunk_size = 8192):
                    f.write(chunk)
            os.replace(fp_part, fp_tmp)

    # extend the city's bounding square in Web Mercator
    layer_bnd = QgsVectorLayer(fp_bnd, "boundary", "ogr")
    boundary = QgsGeometry.unaryUnion([f.geometry() for f in layer_bnd.getFeatures()])
    if boundary.isEmpty():
        raise ValueError(f"Empty or invalid city boundary: {fp_bnd}")
    extent = pqt.convert_to_crs3857(
        boundary, original_crs = layer_bnd.crs().authid()
    ).boundingBox()
    center = extent.center()
    half_side = max(extent.width(), extent.height()) / 2 + distance
    square = QgsRectangle(center.x() - half_side, center.y() - half_side,
                          center.x() + half_side, center.y() + half_side)
    window = pqt.convert_to_crs4326(
        QgsGeometry.fromRect(square), original_crs = "EPSG:3857"
    )

    # set the colors by voltage class
    voltage_colors = {
        110: "#276A2B", 220: "#1F4386", 345: "#B96822",
        500: "#6F488B", 750: "#AA3A35",
    }
    layer_lin = QgsVectorLayer(fp_tmp, "power_line", "ogr")
    if not layer_lin.isValid():
        raise ValueError(f"Invalid power line layer: {fp_tmp}")
    fields = layer_lin.fields().toList() + [
        QgsField("voltage_class_kv", QMetaType.Type.Int),
        QgsField("color", QMetaType.Type.QString),
    ]
    schema = "MultiLineString?crs=EPSG:4326"
    layers = {v: QgsVectorLayer(schema, f"Line ({v}kV)", "memory")
              for v in voltage_colors}
    for layer in layers.values():
        layer.dataProvider().addAttributes(fields)
        layer.updateFields()

    # filter by voltage, clip the lines and assign the nearest class
    request = QgsFeatureRequest().setFilterRect(window.boundingBox())
    for f in layer_lin.getFeatures(request):
        voltage = f["voltage_kv"]
        if QgsVariantUtils.isNull(voltage) or not math.isfinite(voltage) or voltage < 100:
            continue
        geom = f.geometry().intersection(window)
        geom.convertGeometryCollectionToSubclass(Qgis.GeometryType.Line)
        if geom.isEmpty() or geom.type() != Qgis.GeometryType.Line:
            continue
        geom.convertToMultiType()

        level = min(voltage_colors, key = lambda v: (abs(v - voltage), v))
        layer = layers[level]
        feature = QgsFeature(layer.fields())
        feature.setGeometry(geom)
        feature.setAttributes(f.attributes() + [level, voltage_colors[level]])
        layer.dataProvider().addFeature(feature)

    processing.run("native:package", {
        "LAYERS": list(layers.values()), "OUTPUT": fp_out, "OVERWRITE": True,
        "SAVE_STYLES": False, "SAVE_METADATA": False,
    })


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--distance", type = float, default = 100000,
                        help = "buffer distance (m)")
    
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

        # main function
        export_line(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
