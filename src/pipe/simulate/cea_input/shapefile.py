# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script creates the shapefile of the zone.
"""

import os
import argparse
import configparser
import tempfile
import json
import numpy as np

from qgis.core import *
from qgis.PyQt.QtCore import QMetaType
from tqdm import tqdm


# ----------------------------------------------------------------------- #
# create shapefile
def create_shapefile(config, args, processing, pqt):

    # get the arguments
    city, uid = args.city, args.uid
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dat = os.path.join(fp_dir, "preparation", "dataset", "sampled")
    fp_lyr = os.path.join(fp_dir, "preparation", "geopackage")
    fp_pkg = os.path.join(fp_lyr, "complex.gpkg|layername=building_crs4326")

    # get the info of uid's district and fid
    data = {}
    for n in ["train", "valid"]:
        with open(os.path.join(fp_dat, n + ".json"), "r") as f:
            data.update(json.load(f))
    if uid not in data.keys():
        raise ValueError(f"uid {uid} not found in the dataset!")
    # get the features of given uid
    vlayer = QgsVectorLayer(fp_pkg, "temporary", "ogr")
    f_uid = vlayer.getFeature(int(data[uid]["fid"]))
    if not f_uid.attributeMap()["uid"] == uid:
        raise ValueError(f"uid {uid} not found in the layer!")

    # create shapefile
    create_zone(config, args, processing, pqt, f_uid)
    create_surroundings(config, args, processing, pqt, f_uid)
    create_streets(config, args, processing, pqt, f_uid)


# ----------------------------------------------------------------------- #
# create shapefile for zone
def create_zone(config, args, processing, pqt, f_uid):

    # get the arguments
    city, mode, uid = args.city, args.mode, args.uid
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "trash",
                          next(tempfile._get_candidate_names()))
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_jsn = os.path.join(fp_dir, "annotation", "parameters.json")
    fp_dmp = os.path.join(fp_dir, "simulation", mode, uid)
    fp_out = os.path.join(fp_dmp, "geodata", "shapefile", "zone.shp")
    if not os.path.exists(fp_tmp):
        os.makedirs(fp_tmp)
    if not os.path.exists(os.path.dirname(fp_out)):
        os.makedirs(os.path.dirname(fp_out))
    
    # load the json file
    with open(fp_jsn, "r") as f:
        para = json.load(f)
    height = para[uid]["height"]

    # basement setting based on city
    match city:
        case _ if city in ["Chicago", "London", "Los_Angeles", "Melbourne", 
                           "New_York", "Paris", "Toronto"]:
            basement = 1  # one-story basement
        case _ if city in ["Beijing", "Shanghai", "Tokyo", "Hong_Kong", 
                           "Singapore"]:
            basement = 0  # no basement
        case _:
            raise ValueError(f"City {city} is not supported.")

    # create layer
    layer = QgsVectorLayer("Polygon", "temporary", "memory")
    layer.startEditing()
    layer.dataProvider().addAttributes([
        QgsField(name = "Name", type = QMetaType.Type.QString, len = 250),
        QgsField(name = "floors_ag", type = QMetaType.Type.Int, len = 10),
        QgsField(name = "floors_bg", type = QMetaType.Type.Int, len = 10),
        QgsField(name = "height_ag", type = QMetaType.Type.Int, len = 10),
        QgsField(name = "height_bg", type = QMetaType.Type.Int, len = 10),
        QgsField(name = "REFERENCE", type = QMetaType.Type.QString, len = 250),
    ])
    # add features
    for f in tqdm([f_uid], desc = "Buildings", leave = False, 
                  disable = True):
        # simplify the geometry
        try:
            attr, geom = modify_building_polygon(f, fp_tmp)
        except Exception as e:
            attr, geom = f.attributeMap(), f.geometry()
            print(f'Warning: simplification of {attr["uid"]} failed, '
                   'using its original geometry instead.')
        # calculate new attribute
        floors_ag = int(float(height) / 3)
        floors_bg = int(float(height) / 50 + basement)
        height_ag = int(float(height))
        height_bg = int((floors_bg + basement) * 3)
        # set new attribute
        new_attr = [
            attr["uid"], floors_ag, floors_bg, height_ag, height_bg, 
            "User - Input"
        ]
        # add feature
        new_feat = QgsFeature()
        new_feat.setGeometry(geom)
        new_feat.setAttributes(new_attr)
        layer.dataProvider().addFeatures([new_feat])
    # commit changes
    layer.commitChanges()

    # export
    pqt.layer_to_shapefile(layer, fp_out)


# ----------------------------------------------------------------------- #
# create shapefile for surroundings
def create_surroundings(config, args, processing, pqt, f_uid):

    # get the arguments
    city, mode, uid = args.city, args.mode, args.uid
    buffer = args.buffer
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "trash", 
                          next(tempfile._get_candidate_names()))
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_fgd = os.path.join(fp_tmp, "foreground.gpkg")
    fp_lyr = os.path.join(fp_dir, "preparation", "geopackage")
    fp_bld = os.path.join(fp_lyr, "complex.gpkg|layername=building_crs4326")
    fp_dmp = os.path.join(fp_dir, "simulation", mode, uid)
    fp_out = os.path.join(fp_dmp, "geodata", "shapefile", "surroundings.shp")
    for f in [fp_fgd, fp_out]:
        if not os.path.exists(os.path.dirname(f)):
            os.makedirs(os.path.dirname(f))
    
    # get the clipped background
    layer_tmp = pqt.create_layer_from_features([f_uid])
    pqt.layer_to_geopackage(layer_tmp, fp_fgd)
    fp_clp = clip_on_buffered_extent(processing, fp_bld, fp_fgd, fp_tmp, 
                                     buffer)
    
    # load the features of clipped buildings
    layer_clp = QgsVectorLayer(fp_clp, "temporary", "ogr")
    feats_clp = [i for i in layer_clp.getFeatures()]

    # load the layer of buildings
    layer_bld = QgsVectorLayer(fp_bld, "temporary", "ogr")

    # create the distance area object
    qda = QgsDistanceArea()
    qda.setEllipsoid("WGS84")

    # get the surrounding buildings
    feats_sur = []
    for f_clp in tqdm(feats_clp, desc = "Surroundings", leave = False, 
                      disable = True):
        attr, geom = f_clp.attributeMap(), f_clp.geometry()
        if attr["uid"] != args.uid:
            # retrieve the original feature
            f_bld = layer_bld.getFeature(attr["fid"])
            assert f_bld.attributeMap()["uid"] == attr["uid"], "Error!"
            # check if the building is in the buffered range
            if not f_uid.geometry().intersects(f_bld.geometry()):
                feats_sur.append(f_bld)
    
    # create layer
    layer = QgsVectorLayer("Polygon", "temporary", "memory")
    layer.startEditing()
    layer.dataProvider().addAttributes([
        QgsField(name = "Name", type = QMetaType.Type.QString, len = 250),
        QgsField(name = "floors_ag", type = QMetaType.Type.Int, len = 10),
        QgsField(name = "height_ag", type = QMetaType.Type.Int, len = 10),
        QgsField(name = "REFERENCE", type = QMetaType.Type.QString, len = 250),
    ])
    # get the surrounding buildings from OSM
    for f in feats_sur:
        attr, geom = f.attributeMap(), f.geometry()
        if attr["height"] != "":
            h = attr["height"].replace("#", "").replace("~", "")
        else:
            h = 6  # two-story building
        floors_ag = max(int(float(h) / 3), 1)
        height_ag = floors_ag * 3
        attr_new = [
            attr["uid"], floors_ag, height_ag, "User - Input"
        ]
        feat_new = QgsFeature()
        feat_new.setGeometry(geom)
        feat_new.setAttributes(attr_new)
        layer.dataProvider().addFeatures([feat_new])
    # create a fictitious building if no building is found
    if layer.featureCount() == 0:
        bbox = f_uid.geometry().boundingBox()
        x_min, y_min = bbox.xMinimum(), bbox.yMinimum()
        x_max, y_max = bbox.xMaximum(), bbox.yMaximum()
        x_new = (x_min + x_max) / 2
        y_new = y_max if y_min + y_max >= 0 else y_min
        anchor = qda.computeSpheroidProject(
            QgsPointXY(x_new, y_new), buffer, 0
        )
        square = [[
            qda.computeSpheroidProject(anchor, buffer * 0.2, i / 180 * np.pi)
            for i in [45, 135, 225, 315, 45]
        ]]
        feat_new = QgsFeature()
        feat_new.setGeometry(QgsGeometry.fromPolygonXY(square))
        feat_new.setAttributes(["Fictitious", 1, 3, "User - Input"])
        layer.dataProvider().addFeatures([feat_new])
    # commit changes
    layer.commitChanges()

    # export
    pqt.layer_to_shapefile(layer, fp_out)


# ----------------------------------------------------------------------- #
# create shapefile for streets
def create_streets(config, args, processing, pqt, f_uid):

    # get the arguments
    city, mode, uid = args.city, args.mode, args.uid
    buffer = args.buffer
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "trash", 
                          next(tempfile._get_candidate_names()))
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_fgd = os.path.join(fp_tmp, "foreground.gpkg")
    fp_lyr = os.path.join(fp_dir, "preparation", "geopackage")
    fp_str = os.path.join(fp_lyr, "complex.gpkg|layername=road_crs4326")
    fp_dmp = os.path.join(fp_dir, "simulation", mode, uid)
    fp_out = os.path.join(fp_dmp, "geodata", "shapefile", "streets.shp")
    for f in [fp_fgd, fp_out]:
        if not os.path.exists(os.path.dirname(f)):
            os.makedirs(os.path.dirname(f))
    
    # get the clipped background
    layer_tmp = pqt.create_layer_from_features([f_uid])
    pqt.layer_to_geopackage(layer_tmp, fp_fgd)
    fp_clp = clip_on_buffered_extent(processing, fp_str, fp_fgd, fp_tmp, 
                                     buffer)
    
    # load the features of streets
    layer_str = QgsVectorLayer(fp_clp, "temporary", "ogr")
    feats_str = [i for i in layer_str.getFeatures()]

    # get the centroid of the zone
    pt_uid = f_uid.geometry().centroid().asPoint()

    # create the distance area object
    qda = QgsDistanceArea()
    qda.setEllipsoid("WGS84")

    # create layer
    layer = QgsVectorLayer("LineString", "temporary", "memory")
    layer.startEditing()
    layer.dataProvider().addAttributes([
        QgsField(name = "osm_id", type = QMetaType.Type.QString, len = 250),
    ])
    # get the streets from OSM
    for f in tqdm(feats_str, desc = "Streets", leave = False, 
                  disable = True):
        attr, geom = f.attributeMap(), f.geometry()
        new_feat = QgsFeature()
        new_feat.setGeometry(geom)
        new_feat.setAttributes([attr["code"], attr["fclass"]])
        layer.dataProvider().addFeatures([new_feat])
    # create a fictitious street if no street is found
    if layer.featureCount() == 0:
        area = qda.measureArea(f_uid.geometry())
        coef = np.sqrt(area) * 2.5
        line = [[qda.computeSpheroidProject(pt_uid, coef, i / 180 * np.pi)
                 for i in [45, 135, 225, 315, 45]]]
        new_feat = QgsFeature()
        new_feat.setGeometry(QgsGeometry.fromMultiPolylineXY(line))
        new_feat.setAttributes(["-1", "fictitious"])
        layer.dataProvider().addFeatures([new_feat])
    # commit changes
    layer.commitChanges()

    # export
    pqt.layer_to_shapefile(layer, fp_out)


# ----------------------------------------------------------------------- #
# modify the polygon of the building
def modify_building_polygon(feature, fp_tmp, sigma = 1.0):

    # get the attribute and geometry
    attr, geom = feature.attributeMap(), feature.geometry()
    # check if the source is TianDiTu
    if not attr["source"] == "tianditu":
        return attr, geom
    # check if the geometry is already simplified
    n_vertex = len(geom.asMultiPolygon()[0][0])
    if n_vertex <= 16:  # already simplified
        return attr, geom

    # measurement tool
    qda = QgsDistanceArea()
    qda.setEllipsoid("WGS84")

    # get the area of the original geometry
    geom_original = QgsGeometry(geom)  # copy the geometry
    area_original = qda.measureArea(geom_original)
    
    # create temporary layer
    fp_ori = os.path.join(fp_tmp, "original.gpkg")
    layer_ori = pqt.create_layer_from_features([feature])
    pqt.layer_to_geopackage(layer_ori, fp_ori)

    # reprojection
    fp_rpj = os.path.join(fp_tmp, "reprojected.gpkg")
    processing.run("native:reprojectlayer", {
        "INPUT": fp_ori,
        "TARGET_CRS": QgsCoordinateReferenceSystem("EPSG:3857"),
        "OUTPUT": fp_rpj
    })

    # smooth the geometry
    fp_smo = os.path.join(fp_tmp, "smoothed.gpkg")
    processing.run("native:smoothgeometry", {
        "INPUT": fp_rpj,
        "ITERATIONS": 1,
        "OFFSET": 0.25,
        "MAX_ANGLE": 180,
        "OUTPUT": fp_smo
    })

    # simplify the geometry
    fp_sim = os.path.join(fp_tmp, "simplified.gpkg")
    processing.run("native:simplifygeometries", {
        "INPUT": fp_smo,
        "METHOD": 0,
        "TOLERANCE": 0.35,
        "OUTPUT": fp_sim
    })

    # load the simplified geometry
    layer_sim = QgsVectorLayer(fp_sim, "temporary", "ogr")
    feat = layer_sim.getFeature(1)
    geom = feat.geometry()
    
    # convert qgis geometry to shapely geometry
    match geom.wkbType():
        case QgsWkbTypes.MultiPolygon:
            assert len(geom.asMultiPolygon()) == 1, "Error!"
            polygons = geom.asMultiPolygon()[0]
        case QgsWkbTypes.Polygon:
            polygons = geom.asPolygon()
        case _:
            raise ValueError("Error!")

    # iterate the polygons (including holes)
    geoms, areas = [], []
    for polygon in polygons:
        # create a polygon geometry
        original_polygon = QgsGeometry.fromPolygonXY([polygon])
        # convert to shapely geometry
        shapely_geometry = loads(original_polygon.asWkt())
        # modify the polygon
        modified_polygon = recursive_regression(shapely_geometry, sigma)
        # convert to qgis geometry and reproject to EPSG:4326
        geom = QgsGeometry.fromWkt(modified_polygon.wkt)
        geom = pqt.convert_to_crs4326(geom, "EPSG:3857")
        # append the geometry to the list
        if qda.measureArea(geom) <= area_original * 1.2:
            x = geom
            geoms.append(x)
            areas.append(qda.measureArea(x))
        else:
            x = pqt.convert_to_crs4326(original_polygon, "EPSG:3857")
            geoms.append(x)
            areas.append(qda.measureArea(x))
    # sort the polygons by area
    geoms = [geoms[i] for i in np.argsort(areas[::-1]).tolist()]
    # differentiate the polygons
    if len(geoms) > 1:
        for i in range(1, len(geoms)):
            geoms[0] = geoms[0].difference(geoms[i])
    
    # get the first geometry
    geom = geoms[0]
    if geom.wkbType() != QgsWkbTypes.Polygon:  # not a polygon
        return attr, geom_original  # return the original geometry
    # measure the area of the modified geometry
    area_modified = qda.measureArea(geom)
    # export the simplified geometry
    layer = pqt.create_layer_from_attr_geom([attr], [geom])
    pqt.layer_to_geopackage(layer, os.path.join(fp_tmp, "output.gpkg"))

    # check the area difference ratio
    ratio = abs(area_modified - area_original) / area_original
    if ratio >= 0.2:  # difference is too large
        return attr, geom_original  # return the original geometry
    else:
        return attr, geom  # return the simplified geometry


# ----------------------------------------------------------------------- #
# clip on buffered extent
def clip_on_buffered_extent(processing, fp_bgd, fp_fgd, fp_tmp, buffer):

    # re-projection
    fp_rpj = os.path.join(fp_tmp, "reprojected.gpkg")
    processing.run("native:reprojectlayer", {
        "INPUT": fp_fgd,
        "TARGET_CRS": QgsCoordinateReferenceSystem("EPSG:3857"),
        "OUTPUT": fp_rpj
    })

    # fix the geometry of the reprojected foreground
    fp_fix = os.path.join(fp_tmp, "fixed.gpkg")
    processing.run("native:fixgeometries", {
        "INPUT": fp_rpj,
        "OUTPUT": fp_fix
    })

    # get the bounding box of the background
    fp_bnd = os.path.join(fp_tmp, "bounds.gpkg")
    processing.run("native:boundingboxes", {
        "INPUT": fp_fix,
        "OUTPUT": fp_bnd
    })

    # buffer the bounding box
    fp_buf = os.path.join(fp_tmp, "buffered.gpkg")
    processing.run("native:buffer", {
        "INPUT": fp_bnd,
        "DISTANCE": buffer,
        "SEGMENTS": 5,
        "END_CAP_STYLE": 1,
        "JOIN_STYLE": 1,
        "MITER_LIMIT": 2,
        "DISSOLVE": False,
        "SEPARATE_DISJOINT": False,
        "OUTPUT": fp_buf
    })

    # clip the foreground
    fp_clp = os.path.join(fp_tmp, "clipped.gpkg")
    processing.run("native:clip", {
        "INPUT": fp_bgd,
        "OVERLAY": fp_buf,
        "OUTPUT": fp_clp
    })

    # return the clipped shapefile
    return fp_clp


# ----------------------------------------------------------------------- #
# check if the point-2 is in the buffered range of point-1
def in_buffered_range(pt_1, pt_2, buffer, shape = "rectangle"):

    qda = QgsDistanceArea()
    qda.setEllipsoid("WGS84")

    match shape:
        case "rectangle":
            pt_n = qda.computeSpheroidProject(pt_1, buffer, 0)  # north
            pt_e = qda.computeSpheroidProject(pt_1, buffer, 0.5 * np.pi)  # east
            pt_s = qda.computeSpheroidProject(pt_1, buffer, np.pi)  # south
            pt_w = qda.computeSpheroidProject(pt_1, buffer, 1.5 * np.pi)  # west
            x_min, y_min = pt_w.x(), pt_s.y()
            x_max, y_max = pt_e.x(), pt_n.y()
            x, y = pt_2.x(), pt_2.y()
            return x_min <= x <= x_max and y_min <= y <= y_max
        case "circle":
            return qda.measureLine(pt_1, pt_2) <= buffer
        case _:
            return False


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city")
    parser.add_argument("--mode", type = str, default = "baseline",
                        help = "operating mode")
    parser.add_argument("--uid", type = str, default = "OSM_R3174704",
                        help = "unique identifier")
    parser.add_argument("--buffer", type = int, default = 50,
                        help = "buffer")
    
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

    # set path to qgis temporary folder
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

    # import polygon simplification algorithms
    from cartagen import recursive_regression
    from shapely.wkt import loads

    # import pyqgistool module
    import pyqgistool as pqt

    # import pandas after QGIS initialization
    import pandas as pd

    # main function
    create_shapefile(config, args, processing, pqt)

    # remove the provider and layer registries from memory
    qgis_app.exitQgis()