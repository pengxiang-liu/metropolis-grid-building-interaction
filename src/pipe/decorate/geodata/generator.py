# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script is used to export the generator information for the target city.
"""

import os
import configparser
import argparse

from qgis.core import *
from bisect import bisect_left


# ----------------------------------------------------------------------- #
# export generator data
def export_generator(config, args, processing, pqt):

    # get the arguments
    city = args.city
    distance = args.distance
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_bnd = os.path.join(fp_dir, "collection", "boundary", f"{city}.geojson")
    fp_gpp = os.path.join(fp_dir, "collection", "power", "wri",
                          "global_power_plant_database.gpkg")
    fp_dmp = os.path.join(fp_dir, "decoration", "geodata")
    fp_out = os.path.join(fp_dmp, "generator.gpkg")
    os.makedirs(fp_dmp, exist_ok = True)

    # Match the cpx4 generation palette and extend it to the other WRI fuels.
    fuel_colors = {
        "Grid": "#A7B4C2", "Coal": "#38383C", "Gas": "#8255A4",
        "Waste": "#C97098", "Oil": "#9A592D", "Hydro": "#087B75",
        "Nuclear": "#AF343D", "Biomass": "#709A3F",
        "Wind": "#45B9DE", "Solar": "#F2B632",
        "Geothermal": "#D8C4B6", "Cogeneration": "#D78143",
        "Storage": "#5276B5", "Petcoke": "#665044",
        "Wave and tidal": "#38A899", "Other": "#909090",
    }
    
    # load the collected power plant data
    layer_gpp = QgsVectorLayer(fp_gpp, "generator", "ogr")
    if not layer_gpp.isValid():
        raise ValueError(f"Invalid generator layer: {fp_gpp}")

    # Classify against the original boundary and limit the surroundings in meters.
    layer_bnd = QgsVectorLayer(fp_bnd, "boundary", "ogr")
    layer_crs = layer_bnd.crs().authid()
    boundary = QgsGeometry.unaryUnion([f.geometry() for f in layer_bnd.getFeatures()])
    mercator = pqt.convert_to_crs3857(boundary, original_crs = layer_crs)
    buffered = pqt.convert_to_crs4326(
        mercator.buffer(distance, 5), original_crs = "EPSG:3857"
    )

    # Merge co-located plants, keeping the first plant's name and fuel.
    plants = {}
    for f in layer_gpp.getFeatures():
        point = f.geometry().asPoint()
        key = (point.x(), point.y())
        capacity = float(f["capacity"].split()[0])
        if key in plants:
            plants[key]["capacity"] += capacity
        else:
            plants[key] = {"name": f["name"], "source": f["source"].capitalize(),
                           "capacity": capacity}

    schema = ("Point?crs=EPSG:4326&field=name:string&field=source:string"
              "&field=capacity:string&field=color:string&field=size:string")
    layers = {name: QgsVectorLayer(schema, name, "memory")
              for name in ("Gen (inner)", "Gen (outer)")}
    for (lon, lat), plant in plants.items():
        geom = QgsGeometry.fromPointXY(QgsPointXY(lon, lat))
        if boundary.intersects(geom):
            layer = layers["Gen (inner)"]
        elif buffered.intersects(geom):
            layer = layers["Gen (outer)"]
        else:
            continue
        source, capacity = plant["source"], plant["capacity"]
        size = 1 + bisect_left((10, 100, 500, 1000), capacity)
        feature = QgsFeature(layer.fields())
        feature.setGeometry(geom)
        feature.setAttributes([plant["name"], source, str(capacity),
                               fuel_colors[source], str(size)])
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
    parser.add_argument("--distance", type = float, default = 50000,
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
        export_generator(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
