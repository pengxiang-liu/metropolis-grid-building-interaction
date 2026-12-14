# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script retrieves the data from OpenStreetMap (OSM) with the provided 
OSM ID and type, and converts it into a vectorized format file.
"""

import os
import configparser
import argparse
import requests
import xmltodict

from qgis.core import *
from qgis.PyQt.QtCore import QMetaType
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm


# ----------------------------------------------------------------------- #
# main function
def osm2shp(config, args, processing, pqt):

    # define the function name based on the OSM type
    function = f"crawl_osm_{args.osm_type}"
    osm_data = globals()[function](args.osm_id, args.n_workers)
    # define the output path
    if args.output_path is not None:
        output_path = args.output_path
    else:
        output_path = os.path.join(
            config.get("path", ".tmp"), "trash", "vector",
            f"{args.osm_type}{args.osm_id}.shp"
        )
    if not os.path.exists(os.path.dirname(output_path)):
        os.makedirs(os.path.dirname(output_path))

    # OSM coordinates are longitude/latitude in EPSG:4326.
    layer = QgsVectorLayer("Polygon?crs=EPSG:4326", "temporary", "memory")
    if not layer.crs().isValid():
        raise RuntimeError("Wrong CRS. Check the QGIS PROJ data.")
    layer.startEditing()

    attributes = {
        "name": ["B1000", QMetaType.Type.QString, 250],
        "floors_ag": [6, QMetaType.Type.Int, 10],
        "floors_bg": [2, QMetaType.Type.Int, 10],
        "void_deck": [0, QMetaType.Type.Int, 10],
        "height_ag": [18, QMetaType.Type.Int, 10],
        "height_bg": [6, QMetaType.Type.Int, 10],
        "year": [1994, QMetaType.Type.Int, 10],
        "const_type": ["STANDARD4", QMetaType.Type.QString, 250],
        "use_type1": ["OFFICE", QMetaType.Type.QString, 250],
        "use_type1r": [1, QMetaType.Type.Int, 10],
        "use_type2": ["NONE", QMetaType.Type.QString, 250],
        "use_type2r": [0, QMetaType.Type.Int, 10],
        "use_type3": ["NONE", QMetaType.Type.QString, 250],
        "use_type3r": [0, QMetaType.Type.Int, 10],
        "REFERENCE": ["User - Input", QMetaType.Type.QString, 250]
    }
    layer.dataProvider().addAttributes([
        QgsField(name = name, type = attr[1], len = attr[2])
        for name, attr in attributes.items()
    ])

    # set geometry
    polygons = []
    for item in osm_data.values():
        points = []
        for node in item:
            lat, lon = float(node["@lat"]), float(node["@lon"])
            points.append(QgsPointXY(lon, lat))
        polygons.append(points)
    geom = QgsGeometry.fromPolygonXY(polygons)
    # add feature
    feat = QgsFeature()
    feat.setAttributes([x[0] for x in attributes.values()])
    feat.setGeometry(geom)
    layer.dataProvider().addFeatures([feat])
    # commit changes
    layer.commitChanges()
    # export the layer
    match output_path.split(".")[-1].lower():
        case "shp":
            pqt.layer_to_shapefile(layer, output_path, crs = "EPSG:4326")
        case "geojson":
            pqt.layer_to_geojson(layer, output_path, crs = "EPSG:4326")
        case "gpkg":
            pqt.layer_to_geopackage(layer, output_path, crs = "EPSG:4326")
        case _:
            raise ValueError("Wrong output file format!")


# ----------------------------------------------------------------------- #
# retrieve the position data for a relation
def crawl_osm_relation(osm_id, num_workers = 8):
    # query the position data
    ret = download_xml("relation", osm_id)
    # iterate through the members and retrieve the data for each member
    members = ret["osm"]["relation"]["member"]
    members = members if isinstance(members, list) else [members]
    data = {}
    if num_workers <= 1:
        for member in tqdm(members, leave = False):
            assert member["@type"] == "way", "Error!"
            data.update(crawl_osm_way(f"{member["@ref"]}"))
    else:
        with ThreadPoolExecutor(max_workers = num_workers) as e:
            futures = []
            for member in members:
                assert member["@type"] == "way", "Error!"
                futures.append(
                    e.submit(crawl_osm_way, f"{member["@ref"]}")
                )
            for future in tqdm(as_completed(futures), total = len(futures),
                               leave = False):
                data.update(future.result())
    # put the outer ring first and the inner rings later
    outer_ring_id = []
    for member in members:
        if member["@role"] == "outer":
            outer_ring_id.append(member["@ref"])
    assert len(outer_ring_id) == 1, "Error: More than one outer ring!"
    outer_ring_id = outer_ring_id[0]
    outer_ring = {outer_ring_id: data[outer_ring_id]}
    inner_ring = {ref: data[ref] for ref in data if ref != outer_ring_id}
    data = {**outer_ring, **inner_ring}
    return data


# ----------------------------------------------------------------------- #
# retrieve the position data for a way
def crawl_osm_way(osm_id, num_workers = 8):
    # query the position data
    ret = download_xml("way", osm_id)
    # iterate through the nodes and retrieve the data for each node
    nds = ret["osm"]["way"]["nd"]
    nds = nds if isinstance(nds, list) else [nds]
    data = {}
    if num_workers <= 1:
        for nd in tqdm(nds, leave = False):
            data[nd["@ref"]] = crawl_osm_node(f"{nd["@ref"]}")
    else:
        with ThreadPoolExecutor(max_workers = num_workers) as e:
            futures = []
            for nd in nds:
                futures.append(
                    e.submit(crawl_osm_node, f"{nd["@ref"]}")
                )
            for future in tqdm(as_completed(futures), total = len(futures),
                               leave = False):
                data[future.result()["@id"]] = future.result()
    return {osm_id: [data[nd["@ref"]] for nd in nds]}


# ----------------------------------------------------------------------- #
# retrieve the position data for a node
def crawl_osm_node(osm_id):
    # query the position data
    ret = download_xml("node", osm_id)
    return ret["osm"]["node"]


# ----------------------------------------------------------------------- #
# download the XML data from OpenStreetMap
def download_xml(osm_type, osm_id, counter = 0):
    url = f"https://www.openstreetmap.org/api/0.6/{osm_type}/{osm_id}"
    while True:
        ret = requests.get(url, headers = {"User-Agent": "Mozilla/5.0"})
        if ret.status_code == 200:
            return xmltodict.parse(ret.text)
        counter += 1
        if counter >= 10:
            raise ValueError(f"Failed to download data for url: {url}")


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--osm_id", type = str, default = "689551264",
                        help = "OSM ID")
    parser.add_argument("--osm_type", type = str, default = "way",
                        help = "OSM type (way or relation)")
    parser.add_argument("--n_workers", type = int, default = 8,
                        help = "number of workers for parallel processing")
    parser.add_argument("--output_path", type = str, default = None,
                        help = "path to the shapefile outputs")
    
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
    # set the environment variable for offscreen rendering
    os.environ["QT_QPA_PLATFORM"] = "offscreen"

    # modify system path
    import sys
    sys.path.append(config.get("qgis", "sys_plugins"))
    sys.path.append(config.get("qgis", "usr_plugins"))
    sys.path.append(os.path.join(config.get("path", "src"), "module"))
    from pyqgistool import shutdown_qgis

    # set path to qgis temporary folder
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
        osm2shp(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
