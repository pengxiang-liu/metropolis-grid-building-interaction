# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script estimates flexibility around city centers on a 250 m fishnet.
"""

import os
import configparser
import argparse
import numpy as np

from qgis.core import *


# ----------------------------------------------------------------------- #
# estimate flexibility in city center
def main(config, args, processing, pqt):

    # get the arguments
    city = args.city
    n_step = args.n_step
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_ctr = os.path.join(fp_dir, "preparation", "geopackage", "center.gpkg")
    fp_dec = os.path.join(fp_dir, "decoration")
    fp_bld = os.path.join(fp_dec, "geodata", "building.gpkg")
    fp_dmp = os.path.join(fp_dec, "tabular")
    fp_out = os.path.join(fp_dmp, "estimate_flex_in_center.csv")
    os.makedirs(fp_dmp, exist_ok = True)

    # calculate a local heatmap for each center point
    layer_bld = QgsVectorLayer(fp_bld, "building", "ogr")
    layer_ctr = QgsVectorLayer(fp_ctr, "temporary", "ogr")
    ring_avg = []
    for s in layer_ctr.dataProvider().subLayers():
        layer_name = s.split('!!::!!')[1]
        layer = QgsVectorLayer(f"{fp_ctr}|layername={layer_name}",
                               "center", "ogr")
        for f in layer.getFeatures():
            flex_map = create_heatmap(f.geometry().asPoint(), layer_bld)
            ring_avg.append(estimate_rings(f["name"], flex_map, n_step))
    
    # convert to dataframe
    df = pd.DataFrame(ring_avg)
    df = df.round(4)
    df.to_csv(fp_out, index = True, encoding = "utf-8-sig")


# ----------------------------------------------------------------------- #
# build a 10 km square fishnet in the center point's local UTM zone
def create_heatmap(point, layer_bld):

    # center.gpkg stores points in EPSG:4326
    zone = min(60, int((point.x() + 180) // 6) + 1)
    crs = QgsCoordinateReferenceSystem(
        f"EPSG:{(32600 if point.y() >= 0 else 32700) + zone}"
    )
    context = QgsProject.instance().transformContext()
    center = QgsCoordinateTransform(
        QgsCoordinateReferenceSystem("EPSG:4326"), crs, context
    ).transform(point)
    width, spacing = 10000, 250
    size = width // spacing
    x_min, y_max = center.x() - width / 2, center.y() + width / 2
    extent = QgsRectangle(x_min, y_max - width, x_min + width, y_max)

    # index the cells from north to south and west to east
    index = QgsSpatialIndex(flags = QgsSpatialIndex.FlagStoreFeatureGeometries)
    for row in range(size):
        for col in range(size):
            x, y = x_min + col * spacing, y_max - row * spacing
            rect = QgsRectangle(x, y - spacing, x + spacing, y)
            cell = QgsFeature(row * size + col)
            cell.setGeometry(QgsGeometry.fromRect(rect))
            index.addFeature(cell)

    # distribute each building's flexibility by its footprint in each cell
    flex_map = np.zeros((size, size))
    request = QgsFeatureRequest().setDestinationCrs(crs, context)
    request.setFilterRect(extent)
    for f in layer_bld.getFeatures(request):
        geom = f.geometry()
        area = geom.area()
        for i in index.intersects(geom.boundingBox()):
            part = geom.intersection(index.geometry(i))
            if not part.isEmpty():
                flex_map.flat[i] += f["grid_flex"] * (part.area() / area)
    return flex_map * 1000 / spacing ** 2


# ----------------------------------------------------------------------- #
# estimate nonzero ring averages around the local peak
def estimate_rings(name, flex_map, n_step):

    # search three cells beyond the four cells touching the center
    start = flex_map.shape[0] // 2 - 4
    peaks = flex_map[start:start + 8, start:start + 8]
    row, col = np.unravel_index(peaks.argmax(), peaks.shape)
    rows, cols = np.indices(flex_map.shape)
    distance = np.maximum(abs(rows - (start + row)), abs(cols - (start + col)))

    temp = {"name": name.removesuffix(".json")}
    for n in range(n_step):
        values = flex_map[(distance == n) & (flex_map != 0)]
        temp[f"R{n + 1}"] = values.mean() if values.size else np.nan
    rings = pd.Series([temp[f"R{n + 1}"] for n in range(n_step)])
    v_avg = rings.iloc[1:].mean()
    temp["v_max"] = rings.max()
    temp["v_min"] = rings.min()
    temp["v_avg"] = v_avg
    temp["ratio"] = temp["v_max"] / v_avg if v_avg != 0 else np.nan
    return temp


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city")
    parser.add_argument("--max_shape", type = int, default = 250,
                        help = "maximum value of fishnet's shape")
    parser.add_argument("--n_step", type = int, default = 5,
                        help = "number of steps for peak analysis")
    parser.add_argument("--preferences", type = str, nargs = "+",
                        default = ["typical", "efficient", "excessive"],
                        help = "operating modes")
    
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
        main(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
