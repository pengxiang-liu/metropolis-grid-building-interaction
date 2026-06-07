# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script processes the building data and outputs as a geopackage file.
"""

import os
import configparser
import argparse
import json
import re
import numpy as np

from qgis.core import *
from tqdm import tqdm


# ----------------------------------------------------------------------- #
# building data from OpenStreetMap
class building_osm(object):

    def __init__(self, config, args, pqt):
        # get the arguments
        city = args.city
        hv = f"{args.spacing}x{args.spacing}_crs4326"
        # set the path
        fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                              "preparation", "building", city)
        fp_dir = os.path.join(config.get("path", "data"), city)
        fp_bnd = os.path.join(fp_dir, "collection", "boundary")
        fp_net = os.path.join(fp_bnd, "fishnet", f"fishnet_{hv}.gpkg")
        fp_pkg = os.path.join(fp_tmp, "layers", "building.gpkg")
        # set the attributes
        self.zone_matcher = zone_matcher(config, args)
        self.fp_bnd, self.fp_net, self.fp_pkg = fp_bnd, fp_net, fp_pkg
        self.pqt = pqt
    
    def retrieve(self, d, fp_out):

        # set the path
        fp_net, fp_pkg = self.fp_net, self.fp_pkg
        fp_bnd = os.path.join(self.fp_bnd, "district", f"{d}.geojson")
        if not os.path.exists(os.path.dirname(fp_out)):
            os.makedirs(os.path.dirname(fp_out))
        if os.path.exists(fp_out):
            return

        # distance-area measurement
        qda = QgsDistanceArea()
        qda.setEllipsoid("WGS84")  # for EPSG:4326

        # administrative boundary
        layer_bnd = QgsVectorLayer(fp_bnd, "temporary", "ogr")
        admin_boundary = layer_bnd.getFeature(0).geometry()

        # get the reference data
        layer_pkg = QgsVectorLayer(fp_pkg, "temporary", "ogr")
        feats_pkg = [f for f in layer_pkg.getFeatures()]
        attrs, geoms = [], []
        for feat in tqdm(feats_pkg, desc = "OSM"):
            # iterate the geometry
            for n, polygon in enumerate(feat.geometry().asMultiPolygon()):
                attr = feat.attributeMap()
                geom = QgsGeometry.fromMultiPolygonXY([polygon])
                # check the extent
                pt = geom.centroid().asPoint()
                if not admin_boundary.contains(pt):
                    continue
                # get the bounding box
                temp = self.pqt.convert_to_crs3857(geom, "EPSG:4326")
                bbox = temp.boundingBox()
                # specify unique identifier
                uid = "OSM_" + str(attr["full_id"]).upper()
                if len(feat.geometry().asMultiPolygon()) > 1:
                    uid += "_" + str(n + 1)
                # filter the non-building features
                if attr["building"] == "no":
                    continue
                # filter the underground buildings
                if attr["location"] == "underground":
                    continue
                # update the attributes and geometry
                attrs.append({
                    "uid": uid,
                    "source": "osm",
                    "district": d,
                    "zone_id": self.zone_matcher.match(geom),
                    "lon": np.round(pt.x(), 8),
                    "lat": np.round(pt.y(), 8),
                    "bbox_height": np.round(bbox.height(), 4),  # m
                    "bbox_width": np.round(bbox.width(), 4),  # m
                    "area": np.round(qda.measureArea(geom), 4),  # m^2
                    "use_type": self.get_use_type(attr),
                    "construction_year": self.get_construction_year(attr),
                    "height": self.get_height(attr)
                })
                geoms.append(geom)
        
        # output
        if len(attrs) > 0 and len(geoms) > 0:
            self.pqt.layer_to_geopackage(
                self.pqt.create_layer_from_attr_geom(attrs, geoms),
                fp_out, crs = "EPSG:4326"
            )
    
    # match the location of the geometry with the location information
    def match_location(self, qda, geom, location):
        pool = {}
        for k, v in location.items():
            if v.intersects(geom):
                if not v.contains(geom.centroid().asPoint()):
                    pool[k] = qda.measureArea(v.intersection(geom))
                else:
                    pool[k] = 1e8
                    break
        if len(pool) == 0:
            raise Exception("No location found!")
        key = max(pool, key = pool.get)
        return key
    
    def get_use_type(self, info):
        # case 1: use type is available in the info
        for k in ["building", "building:use"]:
            if k in info.keys() and info[k] != "yes":
                for i in info[k].split(";"):
                    if i != "yes":
                        return i
        # case 2: use type is not available
        return ""
    
    # get the construction year and height from the info
    def get_construction_year(self, info):
        # case 1: construction year is available in the info
        for k in ["start_date", "construction_date", "year_of_construction", 
                  "opening_date", "open_date"]:
            if k in info.keys():
                x = info[k]
                if x == "":
                    continue
                four_digits = re.findall(r'\d{4}', x)
                years = [i for i in four_digits if 1000 <= int(i) <= 2030]
                if len(years) >= 1:
                    return str(max([int(i) for i in years]))
        # case 2: construction year is not available
        return ""
    
    # get the height from the info
    def get_height(self, info):
        if "height" in info.keys() and info["height"] != "":
            case_remove = [
                "underground", "Unit 3", "1ç", "3q", "3qqq", "-1",
                "t'as trop cru toi"
            ]
            x = info["height"]
            if x.replace(".", "").isdigit():
                return float(x) if 0 < float(x) <= 1000 else ""
            elif not re.search(r'\d', x):  # no digit
                return ""
            elif all([i in x for i in ["'", "\""]]):  # feet and inches
                return (float(x.split("'")[0]) * 12 + float(x.split("'")[1].rstrip('"'))) * 0.0254
            elif any([i in x for i in [",", ";", "~", "|"]]):  # multiple values
                return np.mean([float(i) for i in re.split(r'[,;~|]', x) if i.replace(".", "").isdigit()])
            elif x.startswith("mi:"):
                return float(x.replace("mi:", ""))
            elif x.startswith("~"):
                return float(x.replace("~", ""))
            elif x.endswith("m"):
                return float(x.replace("m", ""))
            elif x.endswith("'"):
                return float(x.replace("'", "")) * 0.3048
            elif x.endswith("ft"):
                return float(x.replace("ft", "")) * 0.3048
            elif x.endswith("yd"):
                return float(x.replace("yd", "")) * 0.9144
            elif x == "18roof:height=3":  # special value
                return 18.0
            elif x in case_remove:
                return ""
            else:
                print("Unknown height: {}".format(x))
                return ""
        elif "building:levels" in info.keys() and info["building:levels"] != "":
            x = info["building:levels"]
            case_remove = [
                "13Yunei river Yunei river", "-1-0", "b1", "5m", "2 (BF1)",
                "3q", "3qqq", "R+4", "1-21", "01-22", "-1", "-2", "1+1"
            ]
            if x.replace(".", "").isdigit():
                return float(x) * 3.0 if 0 < float(x) <= 250 else ""
            elif not re.search(r'\d', x):  # no digit
                return ""
            elif x.endswith("F"):  # floor
                return float(x.replace("F", "")) * 3.0
            elif len(x) >= 20:  # unreasonable long string
                return ""
            elif any([i in x for i in [",", ";", "~", ":", "/", "`"]]):  # multiple values
                return np.mean([float(i) for i in re.split(r'[,;~:/`]', x) if i.replace(".", "").isdigit()]) * 3.0
            elif any([i.isdigit() for i in x]) == False:  # no digit
                return ""
            elif len(re.findall(r'[\u4e00-\u9fff]', x)) != 0:  # Chinese
                return ""
            elif len(re.findall(r'[\uFF00-\uFF0F]', x)) != 0:  # full-width characters
                return ""
            elif len(re.findall(r'[\u3000-\u303F]', x)) != 0:  # CJK symbols and punctuation
                return ""
            elif x in case_remove:  # special cases
                return ""
            else:
                print("Unknown building levels: {}".format(x))
                return ""
        else:
            return ""


# ----------------------------------------------------------------------- #
# building data from TianDiTu (TDT)
class building_tdt(object):

    def __init__(self, config, args, pqt):
        # get the arguments
        city = args.city
        # set the path
        fp_dir = os.path.join(config.get("path", "data"), city)
        fp_bnd = os.path.join(fp_dir, "collection", "boundary")
        fp_tdt = os.path.join(fp_dir, "collection", "tianditu")
        fp_bld = os.path.join(fp_tdt, "building")
        # set the attributes
        self.zone_matcher = zone_matcher(config, args)
        self.fp_bnd, self.fp_bld = fp_bnd, fp_bld
        self.pqt = pqt
    
    def retrieve(self, d, fp_out):

        # set the path
        fp_bld = self.fp_bld
        fp_pkg = os.path.join(fp_bld, f"{d}.gpkg")
        fp_bnd = os.path.join(self.fp_bnd, "district", f"{d}.geojson")
        if os.path.exists(fp_out) or not os.path.exists(fp_pkg):
            return
        if not os.path.exists(os.path.dirname(fp_out)):
            os.makedirs(os.path.dirname(fp_out))
        
        # distance-area measurement
        qda = QgsDistanceArea()
        qda.setEllipsoid("WGS84")  # for EPSG:4326

        # administrative boundary
        layer_bnd = QgsVectorLayer(fp_bnd, "temporary", "ogr")
        admin_boundary = layer_bnd.getFeature(0).geometry()

        # get the data
        layer_pkg = QgsVectorLayer(fp_pkg, "temporary", "ogr")
        feats_pkg = [f for f in layer_pkg.getFeatures()]
        attrs, geoms = [], []
        for feat in tqdm(feats_pkg, desc = "TDT"):
            # iterate the geometry
            for n, polygon in enumerate(feat.geometry().asMultiPolygon()):
                geom = QgsGeometry.fromMultiPolygonXY([polygon])
                # check the administrative boundary
                pt = geom.centroid().asPoint()
                if not admin_boundary.contains(pt):
                    continue
                # get the bounding box
                temp = self.pqt.convert_to_crs3857(geom, "EPSG:4326")
                bbox = temp.boundingBox()
                # modify uid and zone_id for the complex buildings
                uid, zone_id = "TDT_" + str(feat["id"]), feat["zone_id"]
                if len(feat.geometry().asMultiPolygon()) > 1:
                    uid += "_" + str(n + 1)
                    zone_id = self.zone_matcher.match(geom)
                # update the attributes and geometry
                attrs.append({
                    "uid": uid,
                    "source": "tianditu",
                    "district": d,
                    "zone_id": zone_id,
                    "lon": np.round(pt.x(), 8),
                    "lat": np.round(pt.y(), 8),
                    "bbox_height": np.round(bbox.height(), 4),  # m
                    "bbox_width": np.round(bbox.width(), 4),  # m
                    "area": np.round(qda.measureArea(geom), 4),  # m^2
                    "use_type": "",
                    "construction_year": "",
                    "height": ""
                })
                geoms.append(geom)
        
        # output
        if len(attrs) > 0 and len(geoms) > 0:
            self.pqt.layer_to_geopackage(
                self.pqt.create_layer_from_attr_geom(attrs, geoms),
                fp_out, crs = "EPSG:4326"
            )


# ----------------------------------------------------------------------- #
# building data from Microsoft Bing (MSB)
class building_msb(object):

    def __init__(self, config, args, pqt):
        # get the arguments
        city = args.city
        # set the path
        fp_dir = os.path.join(config.get("path", "data"), city)
        fp_bnd = os.path.join(fp_dir, "collection", "boundary")
        fp_msb = os.path.join(fp_dir, "collection", "bing")
        fp_bld = os.path.join(fp_msb, "building")
        # set the attributes
        self.zone_matcher = zone_matcher(config, args)
        self.fp_bnd, self.fp_bld = fp_bnd, fp_bld
        self.pqt = pqt
    
    def retrieve(self, d, fp_out):

        # set the path
        fp_bld = self.fp_bld
        fp_pkg = os.path.join(fp_bld, f"{d}.gpkg")
        fp_bnd = os.path.join(self.fp_bnd, "district", f"{d}.geojson")
        if os.path.exists(fp_out) or not os.path.exists(fp_pkg):
            return
        if not os.path.exists(os.path.dirname(fp_out)):
            os.makedirs(os.path.dirname(fp_out))
        
        # distance-area measurement
        qda = QgsDistanceArea()
        qda.setEllipsoid("WGS84")  # for EPSG:4326

        # administrative boundary
        layer_bnd = QgsVectorLayer(fp_bnd, "temporary", "ogr")
        admin_boundary = layer_bnd.getFeature(0).geometry()

        # get the data
        layer_pkg = QgsVectorLayer(fp_pkg, "temporary", "ogr")
        feats_pkg = [f for f in layer_pkg.getFeatures()]
        attrs, geoms = [], []
        for feat in tqdm(feats_pkg, desc = "MSB"):
            # iterate the geometry
            for n, polygon in enumerate(feat.geometry().asMultiPolygon()):
                geom = QgsGeometry.fromMultiPolygonXY([polygon])
                # check for confidence
                if float(feat["confidence"]) != -1:  # valid confidence
                    if 0 <= float(feat["confidence"]) <= 0.5:  # low confidence
                        continue
                # get the height
                height = np.round(float(feat["height"]), 2)
                # check the administrative boundary
                pt = geom.centroid().asPoint()
                if not admin_boundary.contains(pt):
                    continue
                # get the bounding box
                temp = self.pqt.convert_to_crs3857(geom, "EPSG:4326")
                bbox = temp.boundingBox()
                # modify uid and zone_id for the complex buildings
                uid, zone_id = "MSB_" + str(feat["id"]), feat["zone_id"]
                if len(feat.geometry().asMultiPolygon()) > 1:
                    uid += "_" + str(n + 1)
                    zone_id = self.zone_matcher.match(geom)
                # update the attributes and geometry
                attrs.append({
                    "uid": uid,
                    "source": "bing",
                    "district": d,
                    "zone_id": zone_id,
                    "lon": np.round(pt.x(), 8),
                    "lat": np.round(pt.y(), 8),
                    "bbox_height": np.round(bbox.height(), 4),  # m
                    "bbox_width": np.round(bbox.width(), 4),  # m
                    "area": np.round(qda.measureArea(geom), 4),  # m^2
                    "use_type": "",
                    "construction_year": "",
                    "height": "" if height <= 0 else height
                })
                geoms.append(geom)
        
        # output
        if len(attrs) > 0 and len(geoms) > 0:
            self.pqt.layer_to_geopackage(
                self.pqt.create_layer_from_attr_geom(attrs, geoms),
                fp_out, crs = "EPSG:4326"
            )


# ----------------------------------------------------------------------- #
# zone matcher for the geometry
class zone_matcher(object):

    def __init__(self, config, args):
        # get the arguments
        city = args.city
        hv = f"{args.spacing}x{args.spacing}_crs4326"
        # set the path
        fp_dir = os.path.join(config.get("path", "data"), city)
        fp_bnd = os.path.join(fp_dir, "collection", "boundary")
        fp_net = os.path.join(fp_bnd, "fishnet", f"fishnet_{hv}.gpkg")

        # distance-area measurement
        qda = QgsDistanceArea()
        qda.setEllipsoid("WGS84")  # for EPSG:4326
        self.qda = qda

        # zone's bounding boxes
        layer_net = QgsVectorLayer(fp_net, "temporary", "ogr")
        zone_bbox = {
            f.attributeMap()["zone_id"]: 
            QgsGeometry.fromRect(f.geometry().boundingBox())
            for f in layer_net.getFeatures()
        }
        self.zone_bbox = zone_bbox
    
    def match(self, geom):
        pool = {}
        for k, v in self.zone_bbox.items():
            if v.intersects(geom):
                if not v.contains(geom.centroid().asPoint()):
                    pool[k] = self.qda.measureArea(v.intersection(geom))
                else:
                    pool[k] = 1e8
                    break
        if len(pool) == 0:
            raise Exception("No zone found!")
        key = max(pool, key = pool.get)
        return key