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
import sys
import configparser
import argparse
import json
import re
import math
import traceback
import numpy as np

from tqdm import tqdm
from datetime import date
from qgis.core import *
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout, redirect_stderr
from functools import partial
from multiprocessing import get_context


# ----------------------------------------------------------------------- #
# main function
def create_building(config, args, processing, pqt):

    # get the argument
    city = args.city
    num_workers = args.num_workers
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "preparation", "building", city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_bnd = os.path.join(fp_dir, "collection", "boundary", "district")
    fp_dmp = os.path.join(fp_dir, "preparation", "geopackage")
    fp_out = os.path.join(fp_dmp, "building.gpkg")
    for f in [fp_tmp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print("Geopackage data for building have already been prepared.")
        return

    # determine the maximum number of workers
    assert num_workers >= 0, "Number of workers must be non-negative."
    if num_workers == 0:
        max_workers = 2 ** max(int(np.log2(os.cpu_count() / 2)), 0)
    if num_workers >= 1:
        max_workers = min(os.cpu_count() - 1, num_workers)

    # retrieve city-level land-cover layers
    retrieve_land_cover(config, args, processing, pqt)

    # process each district
    districts = sorted([os.path.splitext(i)[0] for i in os.listdir(fp_bnd)
                        if i.endswith(".geojson")])
    layers = []
    if max_workers == 1:
        for n, d in enumerate(districts):
            print(f"[{n + 1}/{len(districts)}] Processing district - {d}:")
            refactor_osm_vectors(config, args, processing, pqt, d)
            refactor_aux_vectors(config, args, processing, pqt, d)
            proc_vector_overlaps(config, args, processing, pqt, d)
            fp = os.path.join(fp_tmp, "district", d, f"{d}.gpkg")
            assert os.path.exists(fp), "File not found!"
            layers.append(fp)
    else:
        print(f"Processing {len(districts)} districts in parallel "
              f"using {max_workers} workers ...")
        # Each process owns one QGIS application for exactly one district.
        if sys.version_info >= (3, 11):
            with ProcessPoolExecutor(
                max_workers = max_workers, max_tasks_per_child = 1
            ) as e:
                f = [e.submit(process_district, config, args, d)
                     for d in districts]
                for future in tqdm(as_completed(f), total = len(f)):
                    layers.append(future.result())
        else:
            # Python 3.10 does not support max_tasks_per_child on executors.
            # Spawn avoids inheriting the parent's initialized QGIS/Qt state.
            with get_context("spawn").Pool(
                processes = max_workers, maxtasksperchild = 1
            ) as pool:
                try:
                    task = partial(process_district, config, args)
                    results = pool.imap_unordered(task, districts, chunksize = 1)
                    layers.extend(tqdm(results, total = len(districts)))
                finally:
                    # Let submitted workers finish cleanup even if one fails.
                    pool.close()
                    pool.join()
        layers.sort()

    # package the data into a single geopackage file
    print("Packaging the data into a single geopackage file ...")
    feedback = pqt.setup_progress_bar_feedback()
    tool = "native:package"
    para = {"LAYERS": layers, "OUTPUT": fp_out, "OVERWRITE": True,
            "SAVE_STYLES": False, "SAVE_METADATA": False}
    processing.run(tool, para, feedback = feedback)


# ----------------------------------------------------------------------- #
# worker function for parallel processing
def process_district(config, args, d):

    from pyqgistool import shutdown_qgis

    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "preparation", "building", args.city)
    fp_dmp = os.path.join(config.get("path", ".tmp"), "logging",
                          "preparation", "building", args.city)
    fp_log = os.path.join(fp_dmp, f"{d}.log")
    fp_out = os.path.join(fp_tmp, "district", d, f"{d}.gpkg")
    os.makedirs(fp_dmp, exist_ok = True)

    # store worker output in a separate log file
    with open(fp_log, "w", encoding = "utf-8") as f, \
            redirect_stdout(f), redirect_stderr(f):
        # keep native Qt output in the log until the worker exits
        os.dup2(f.fileno(), 1)
        os.dup2(f.fileno(), 2)
        qgis_app = None
        try:
            # initialize QGIS in the child process
            QgsApplication.setPrefixPath(config.get("qgis", "app"), True)
            qgis_app = QgsApplication([], False)
            qgis_app.initQgis()
            import processing
            from processing.core.Processing import Processing
            Processing.initialize()
            import pyqgistool as pqt
            # import pandas after QGIS initialization
            global pd
            import pandas as pd

            print(f"Processing district - {d}:")
            refactor_osm_vectors(config, args, processing, pqt, d)
            refactor_aux_vectors(config, args, processing, pqt, d)
            proc_vector_overlaps(config, args, processing, pqt, d)
            assert os.path.exists(fp_out), "File not found!"
        except Exception:
            traceback.print_exc()
            raise
        finally:
            shutdown_qgis(qgis_app)
    return fp_out


# ----------------------------------------------------------------------- #
# retrieve the city-level land-cover layers
def retrieve_land_cover(config, args, processing, pqt):
    # get the argument
    city = args.city
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "preparation", "building", city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_cog = os.path.join(fp_dir, "collection", "osm", "geopackage")
    fp_coo = os.path.join(fp_dir, "collection", "osm", "osmium")
    fp_est = os.path.join(fp_dir, "collection", "estate")
    fp_dmp = os.path.join(fp_tmp, "city")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # iterate over the layers and refactor the attributes
    filenames = ["area_of_interest", "land_use", "place_of_worship", 
                 "traffic", "transport"]
    for fn in filenames:
        # set the path
        fp_jsn = os.path.join(fp_coo, f"{fn}.json")
        fp_pkg = os.path.join(fp_cog, f"{fn}.gpkg")
        fp_out = os.path.join(fp_dmp, f"{fn}.gpkg")
        if os.path.exists(fp_out):
            continue

        # load the osmium information
        info = {}
        with open(fp_jsn, "r", encoding = "utf-8") as f:
            temp = json.load(f)
            for k, v in temp.items():
                assert "tags" in v.keys(), "Error: tags not found."
                if "start_date" in v["tags"].keys():
                    x = v["tags"]["start_date"]
                    v["tags"]["start_date"] = _parse_construction_year(x)
                # merge the tags and type information
                info.update({k: v["tags"]})
        # update with the estate information
        for i in ["anjuke.json", "baidu.json"]:
            fp = os.path.join(fp_est, i)
            if not os.path.exists(fp):
                continue
            with open(fp, "r", encoding = "utf-8") as f:
                temp = json.load(f)
                for k, v in temp.items():
                    if k in info and "start_date" not in info[k]:
                        info[k]["start_date"] = _parse_construction_year(v)
        
        # refactor the information
        vlayer = QgsVectorLayer(fp_pkg, "temporary", "ogr")
        attrs, geoms = [], []
        fields = vlayer.fields().names()[1:]
        for f in tqdm(vlayer.getFeatures(), total = vlayer.featureCount()):
            attr = {k: f[k] if f[k] is not None else "" for k in fields}
            tags = info[attr["osm_id"]]
            attrs.append(attr | {"start_date": tags.get("start_date", "")})
            geoms.append(f.geometry())
        # export
        pqt.layer_to_geopackage(
            pqt.create_layer_from_attr_geom(attrs, geoms),
            fp_out, crs = "EPSG:4326"
        )


# ----------------------------------------------------------------------- #
# refactor the OSM vector layers
def refactor_osm_vectors(config, args, processing, pqt, d):

    # get the argument
    city = args.city
    hv = f"{args.spacing}x{args.spacing}"
    area_threshold = args.area_threshold
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "preparation", "building", city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_cog = os.path.join(fp_dir, "collection", "osm", "geopackage")
    fp_coo = os.path.join(fp_dir, "collection", "osm", "osmium")
    fp_cow = os.path.join(fp_dir, "collection", "osm", "wikipedia")
    fp_bdy = os.path.join(fp_dir, "collection", "boundary")
    fp_bnd = os.path.join(fp_bdy, "district", f"{d}.geojson")
    fp_net = os.path.join(fp_bdy, "fishnet", f"fishnet_{hv}_crs4326.gpkg")
    fp_bld = os.path.join(fp_cog, "building.gpkg")
    fp_pla = os.path.join(fp_coo, "building.json")
    fp_wik = os.path.join(fp_cow, "building_confident.json")
    fp_dmp = os.path.join(fp_tmp, "district", d, "building")
    fp_out = os.path.join(fp_dmp, "building_osm.gpkg")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        return
    
    # distance-area measurement
    qda = QgsDistanceArea()
    qda.setEllipsoid("WGS84")  # for EPSG:4326

    # administrative boundary
    layer_bnd = QgsVectorLayer(fp_bnd, "temporary", "ogr")
    admin_bnd = layer_bnd.getFeature(0).geometry()

    # load the fishnet and create a spatial index for efficient querying
    layer_net = QgsVectorLayer(fp_net, "temporary", "ogr")
    index_net = QgsSpatialIndex(layer_net.getFeatures())

    # load the information from the JSON files
    with open(fp_pla, "r", encoding = 'utf-8') as f:
        info_pla = json.load(f)
    with open(fp_wik, "r", encoding = 'utf-8') as f:
        info_wik = json.load(f)

    # iterate over the building features
    layer_bld = QgsVectorLayer(fp_bld, "temporary", "ogr")
    total_bld = layer_bld.featureCount()
    attrs, geoms = [], []
    for f in tqdm(
        layer_bld.getFeatures(), total = total_bld, desc = "OSM"
    ):
        osm_id = f["osm_id"]
        osm_tp = info_pla[f["osm_id"]]["type"][0].upper()
        # filter the invalid buildings
        if "construction" in info_pla[osm_id]["tags"]:
            continue
        if info_pla[osm_id]["tags"].get("building", "") in [
            "no", "construction", "ruins"
        ]:
            continue
        if info_pla[osm_id]["tags"].get("location", "") in ["underground"]:
            continue
        if info_pla[osm_id]["tags"].get("layer", "") in [
            "-1", "-2", "-3", "-4", "-5"
        ]:
            continue
        # iterate the polygon
        for n, polygon in enumerate(f.geometry().asMultiPolygon()):
            uid = f"OSM_{osm_tp}{osm_id}"
            if len(f.geometry().asMultiPolygon()) > 1:
                uid += "_" + str(n + 1)
            # get the attributes and geometry
            attr = f.attributeMap()
            geom = QgsGeometry.fromMultiPolygonXY([polygon])
            # check the extent
            pt = geom.centroid().asPoint()
            if not admin_bnd.contains(pt):
                continue
            # skip the building if its area is below the threshold
            if qda.measureArea(geom) < area_threshold:
                continue
            # get the bounding box
            temp = pqt.convert_to_crs3857(geom, "EPSG:4326")
            bbox = temp.boundingBox()
            # update the attributes and geometry
            attrs.append({
                "uid": uid,
                "source": "osm",
                "district": d,
                "zone_id": match_zone(layer_net, index_net, qda, geom),
                "lon": np.round(pt.x(), 8),
                "lat": np.round(pt.y(), 8),
                "bbox_height": np.round(bbox.height(), 4),  # m
                "bbox_width": np.round(bbox.width(), 4),  # m
                "area": np.round(qda.measureArea(geom), 4),  # m^2
                "use_type": get_use_type(osm_id, info_pla, info_wik),
                "construction_year": get_construction_year(
                    osm_id, info_pla, info_wik
                ),
                "height": get_height(osm_id, info_pla, info_wik),
            })
            geoms.append(geom)
    # output
    if len(attrs) > 0 and len(geoms) > 0:
        pqt.layer_to_geopackage(
            pqt.create_layer_from_attr_geom(attrs, geoms),
            fp_out, crs = "EPSG:4326"
        )


# ----------------------------------------------------------------------- #
# refactor the AUX vector layers
def refactor_aux_vectors(config, args, processing, pqt, d):

    # get the argument
    city = args.city
    hv = f"{args.spacing}x{args.spacing}"
    area_threshold = args.area_threshold
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "preparation", "building", city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_bdy = os.path.join(fp_dir, "collection", "boundary")
    fp_net = os.path.join(fp_bdy, "fishnet", f"fishnet_{hv}_crs4326.gpkg")
    fp_bnd = os.path.join(fp_bdy, "district", f"{d}.geojson")
    fp_pkg = os.path.join(fp_dir, "collection", "auxiliary", f"{d}.gpkg")
    fp_dmp = os.path.join(fp_tmp, "district", d, "building")
    fp_out = os.path.join(fp_dmp, "building_aux.gpkg")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        return

    # distance-area measurement
    qda = QgsDistanceArea()
    qda.setEllipsoid("WGS84")  # for EPSG:4326

    # administrative boundary
    layer_bnd = QgsVectorLayer(fp_bnd, "temporary", "ogr")
    admin_bnd = layer_bnd.getFeature(0).geometry()

    # load the fishnet and create a spatial index for efficient querying
    layer_net = QgsVectorLayer(fp_net, "temporary", "ogr")
    index_net = QgsSpatialIndex(layer_net.getFeatures())

    # get the data
    layer_pkg = QgsVectorLayer(fp_pkg, "temporary", "ogr")
    total_pkg = layer_pkg.featureCount()
    attrs, geoms = [], []
    for f in tqdm(
        layer_pkg.getFeatures(), total = total_pkg, desc = "AUX"
    ):
        # iterate the geometry
        total_geoms = len(f.geometry().asMultiPolygon())
        for n, polygon in enumerate(f.geometry().asMultiPolygon()):
            attr = f.attributeMap()
            geom = QgsGeometry.fromMultiPolygonXY([polygon])
            # check the extent
            pt = geom.centroid().asPoint()
            if not admin_bnd.contains(pt):
                continue
            # skip the building if its area is below the threshold
            if qda.measureArea(geom) < area_threshold:
                continue
            # modify the uid and zone_id if there are multiple geometries
            uid = f["uid"] if total_geoms == 1 else f"{f['uid']}_{n + 1}"
            zone_id = f["zone_id"] if total_geoms == 1 else match_zone(
                layer_net, index_net, qda, geom
            )
            # get the bounding box
            temp = pqt.convert_to_crs3857(geom, "EPSG:4326")
            bbox = temp.boundingBox()
            # update the attributes and geometry
            attrs.append({
                "uid": uid,
                "source": "aux",
                "district": d,
                "zone_id": zone_id,
                "lon": np.round(pt.x(), 8),
                "lat": np.round(pt.y(), 8),
                "bbox_height": np.round(bbox.height(), 4),  # m
                "bbox_width": np.round(bbox.width(), 4),  # m
                "area": np.round(qda.measureArea(geom), 4),  # m^2
                "use_type": attr["type"],
                "construction_year": attr["year"],
                "height": attr["height"]
            })
            geoms.append(geom)
    # output
    if len(attrs) > 0 and len(geoms) > 0:
        pqt.layer_to_geopackage(
            pqt.create_layer_from_attr_geom(attrs, geoms),
            fp_out, crs = "EPSG:4326"
        )


# ----------------------------------------------------------------------- #
# process the vector overlaps
def proc_vector_overlaps(config, args, processing, pqt, d):

    # get the argument
    city = args.city
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "preparation", "building", city)
    fp_csv = os.path.join(config.get("path", "misc"), "geocode", 
                          "osm_features", "building.csv")
    fp_lcd = os.path.join(fp_tmp, "city")
    fp_wsp = os.path.join(fp_tmp, "district", d)
    fp_raw = os.path.join(fp_wsp, "building")
    fp_dmp = os.path.join(fp_wsp, "processing")
    fp_osm = os.path.join(fp_raw, "building_osm.gpkg")
    fp_aux = os.path.join(fp_raw, "building_aux.gpkg")
    fp_int = os.path.join(fp_dmp, "intersection_osm_aux.gpkg")
    fp_bld = os.path.join(fp_dmp, "building.gpkg")
    fp_out = os.path.join(fp_wsp, f"{d}.gpkg")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        return

    # read the CSV file for osm features
    df = pd.read_csv(fp_csv)
    osm_features = list(df["value"].values)
    
    # process the overlaps
    if not os.path.exists(fp_int):
        print("Intersecting the OSM and AUX building layers ...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:intersection"
        para = {"INPUT": fp_aux, "OVERLAY": fp_osm, "OUTPUT": fp_int,
                "OVERLAY_FIELDS_PREFIX": "osm_"}
        processing.run(tool, para, feedback = feedback)

    # load the layers
    layer_osm = QgsVectorLayer(fp_osm, "temporary", "ogr")
    layer_aux = QgsVectorLayer(fp_aux, "temporary", "ogr")
    layer_int = QgsVectorLayer(fp_int, "temporary", "ogr")
    origin_ids = set(f["uid"] for f in layer_aux.getFeatures())
    common_ids = set(f["uid"] for f in layer_int.getFeatures()
                     if f.geometry().area() > 0)
    diff = origin_ids - common_ids

    # iterate over the features and collect the attributes and geometries
    attrs, geoms = [], []
    fields = layer_osm.fields().names()[1:]
    for f in layer_osm.getFeatures():
        attrs.append(dict(zip(fields, f.attributes()[1:])))
        geoms.append(f.geometry())
    for f in layer_aux.getFeatures():
        if f["uid"] in diff:
            attrs.append(dict(zip(fields, f.attributes()[1:])))
            geoms.append(f.geometry())
    # output the building layer
    pqt.layer_to_geopackage(
        pqt.create_layer_from_attr_geom(attrs, geoms),
        fp_bld, crs = "EPSG:4326"
    )

    # load the building layer
    layer_bld = QgsVectorLayer(fp_bld, "temporary", "ogr")
    feats_bld = {}
    fields = layer_bld.fields().names()[1:]
    for f in layer_bld.getFeatures():
        feats_bld[f["uid"]] = {
            "attr": dict(zip(fields, f.attributes()[1:])),
            "geom": f.geometry()
        }
    merge_aux_fields(feats_bld, layer_aux, layer_int)

    # iterate over the layers and intersect with building
    overlays = ["area_of_interest", "land_use", "place_of_worship", 
                "traffic", "transport"]
    mappings = {"use_type": "fclass", "construction_year": "start_date"}
    for n, fn in enumerate(overlays):
        print(f"Intersecting {n + 1}/{len(overlays)}: {fn} ...")
        # set the path
        fp_ovl = os.path.join(fp_lcd, f"{fn}.gpkg")
        fp_exp = os.path.join(fp_dmp, f"building & {fn}.gpkg")
        # intersect the building layer with the place layer
        if not os.path.exists(fp_exp):
            feedback = pqt.setup_progress_bar_feedback()
            tool = "native:intersection"
            para = {'INPUT': fp_bld, 'OVERLAY': fp_ovl, 'OUTPUT': fp_exp}
            processing.run(tool, para, feedback = feedback)
        layer = QgsVectorLayer(fp_exp, "temporary", "ogr")
        for f in layer.getFeatures():
            if f["fclass"].lower() not in osm_features:
                continue
            attr = feats_bld[f["uid"]]["attr"]
            for k, v in mappings.items():
                if attr[k] == "" and f[v] != "":
                    feats_bld[f["uid"]]["attr"][k] = f[v]

    # final output
    attrs, geoms = [], []
    for k in feats_bld.keys():
        attrs.append(feats_bld[k]["attr"])
        geoms.append(feats_bld[k]["geom"])
    pqt.layer_to_geopackage(
        pqt.create_layer_from_attr_geom(attrs, geoms),
        fp_out, crs = "EPSG:4326"
    )


# ----------------------------------------------------------------------- #
# merge AUX attributes into matching OSM buildings
def merge_aux_fields(feats_bld, layer_aux, layer_int):
    qda = QgsDistanceArea()
    qda.setEllipsoid("WGS84")
    feats_aux = {f["uid"]: f for f in layer_aux.getFeatures()}
    # sum all intersection parts for each OSM-AUX pair
    areas = {}
    for f in layer_int.getFeatures():
        pair = (f["osm_uid"], f["uid"])
        areas[pair] = areas.get(pair, 0) + qda.measureArea(f.geometry())
    # select the best qualifying AUX, breaking IoU ties by UID
    best = {}
    for (uid, aid), area in areas.items():
        osm_area = qda.measureArea(feats_bld[uid]["geom"])
        aux_area = qda.measureArea(feats_aux[aid].geometry())
        if area <= 0 or area < 0.8 * max(osm_area, aux_area):
            continue
        rank = (-area / (osm_area + aux_area - area), aid)
        if uid not in best or rank < best[uid]:
            best[uid] = rank
    for uid, (_, aid) in best.items():
        attr = feats_bld[uid]["attr"]
        for k in ["use_type", "construction_year", "height"]:
            value = feats_aux[aid][k]
            if (not _valid_building_value(k, attr[k])
                    and _valid_building_value(k, value)):
                attr[k] = value


# ----------------------------------------------------------------------- #
# check whether a building attribute is available and valid
def _valid_building_value(key, value):
    text = _attribute_text(value)
    if text.lower() in {
        "", "none", "null", "nan", "n/a", "unknown", "yes"
    }:
        return False
    if key == "construction_year":
        return bool(_parse_construction_year(value))
    if key == "height":
        return _parse_building_measurement(value) is not None
    return "*" not in text


# ----------------------------------------------------------------------- #
# match the building with the corresponding zone
def match_zone(layer_net, index_net, qda, geom):
    pool = {}
    neighbors = index_net.nearestNeighbor(geom.centroid().asPoint(), 4)
    for i in neighbors:
        zid = layer_net.getFeature(i).attributeMap()["zone_id"]
        zgm = layer_net.getFeature(i).geometry()
        if zgm.intersects(geom):
            if not zgm.contains(geom.centroid().asPoint()):
                pool[zid] = qda.measureArea(zgm.intersection(geom))
            else:
                pool[zid] = 1e8
                break
    if len(pool) == 0:
        raise Exception("No zone found!")
    zone_id = max(pool, key = pool.get)
    return zone_id


# ----------------------------------------------------------------------- #
# get the use type
def get_use_type(osm_id, info_pla, info_wik):
    tags = _building_attributes(info_pla, osm_id, "tags")
    for k in ["building", "building:use"]:
        value = tags.get(k)
        if isinstance(value, str):
            for candidate in value.split(";"):
                candidate = candidate.strip()
                if (candidate
                        and candidate.lower() not in {"yes", "unknown"}
                        and "*" not in candidate):
                    return candidate
    wiki = _building_attributes(info_wik, osm_id, "use_type")
    for k in ["primary_use", "secondary_use", "tertiary_use"]:
        value = wiki.get(k)
        if isinstance(value, str):
            value = value.strip()
            if (value and value.lower() not in {"yes", "unknown"}
                    and "*" not in value):
                return value
    return ""


# ----------------------------------------------------------------------- #
# get the construction year
def get_construction_year(osm_id, info_pla, info_wik):
    tags = _building_attributes(info_pla, osm_id, "tags")
    for k in ["start_date", "construction_date", "year_of_construction",
              "opening_date", "open_date"]:
        year = _parse_construction_year(tags.get(k))
        if year:
            return year
    # Renovation does not establish the original completion year.
    wiki = _building_attributes(info_wik, osm_id, "construction_year")
    return _parse_construction_year(wiki.get("completed"))


# ----------------------------------------------------------------------- #
# get the height from the info
def get_height(osm_id, info_pla, info_wik):
    tags = _building_attributes(info_pla, osm_id, "tags")
    wiki = _building_attributes(info_wik, osm_id, "height")
    # Keep the existing source priority, including OSM floor estimates.
    candidates = [
        (tags.get("height"), False, True),
        (tags.get("building:levels"), True, True),
        (wiki.get("height_above_ground_in_meters"), False, False),
        (wiki.get("floors_above_ground"), True, False),
    ]
    for value, levels, multiple in candidates:
        height = _parse_building_measurement(value, levels, multiple)
        if height is not None:
            return height
    return ""


# ----------------------------------------------------------------------- #
# get the available building attributes from a source record
def _building_attributes(info, osm_id, section):
    """Treat missing or malformed records/sections as unavailable."""
    record = info.get(osm_id) if isinstance(info, dict) else None
    values = record.get(section) if isinstance(record, dict) else None
    return values if isinstance(values, dict) else {}


# ----------------------------------------------------------------------- #
# normalize a scalar attribute to stripped text
def _attribute_text(value):
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return ""
    return str(value).strip()


# ----------------------------------------------------------------------- #
# parse construction years or an ISO date
def _parse_construction_year(value):
    """Accept a year/ISO date, or the latest of years spanning
    at most five years.
    """
    if (isinstance(value, float) and math.isfinite(value)
            and value.is_integer()):
        value = int(value)
    text = _attribute_text(value)
    match = re.fullmatch(
        r"([0-9]{4})(?:-([0-9]{2})(?:-([0-9]{2}))?)?", text
    )
    if match is None:
        if re.fullmatch(
            r"[0-9]{4}(?:[\s,;~/|–—、，；至到-]+[0-9]{4})+", text
        ) is None:
            return ""
        years = [int(year) for year in re.findall(r"[0-9]{4}", text)]
        earliest, latest = min(years), max(years)
        if (1000 <= earliest <= latest <= date.today().year
                and latest - earliest <= 5):
            return str(latest)
        return ""
    year = int(match[1])
    # Restrict construction years to the dataset's supported period.
    if not 1000 <= year <= date.today().year:
        return ""
    try:
        date(year, int(match[2] or 1), int(match[3] or 1))
    except ValueError:
        return ""
    return str(year)


# ----------------------------------------------------------------------- #
# parse and validate building height or floor measurements
def _parse_building_measurement(value, levels = False, multiple = True):
    """Parse an entire candidate; invalid values leave other sources
    available.
    """
    text = _attribute_text(value).lower()
    if multiple:
        text = re.sub(r"^~\s*", "", text)
        if not levels and text.startswith("mi:"):
            # Preserve the existing legacy prefix handling.
            text = text[3:].strip()
        parts = re.split(r"[,;~:/`|]" if levels else r"[,;~|]", text)
    else:
        parts = [text]
    number = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:e[+-]?[0-9]+)?"
    values = []
    for part in parts:
        part = part.strip()
        feet_inches = None if levels else re.fullmatch(
            rf"({number})\s*'\s*({number})\s*\"", part
        )
        if feet_inches:
            feet, inches = map(float, feet_inches.groups())
            if feet < 0 or not 0 <= inches < 12:
                return None
            result = feet * 0.3048 + inches * 0.0254
        else:
            units = r"(f)?" if levels else r"(m|ft|yd|')?"
            match = re.fullmatch(rf"({number})\s*{units}", part)
            if match is None:
                return None
            factor = {None: 1.0, "f": 1.0, "m": 1.0,
                      "ft": 0.3048, "'": 0.3048, "yd": 0.9144}[match[2]]
            result = float(match[1]) * factor
        limit = 250 if levels else 1000
        if not math.isfinite(result) or not 0 < result <= limit:
            return None
        values.append(result)
    # Every item must be valid; do not silently average a partial list.
    mean = sum(values) / len(values)
    return mean * 3.0 if levels else mean


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--num_workers", type = int, default = 0,
                        help = "number of workers (0 for auto-detect)")
    parser.add_argument("--spacing", type = int, default = 1000,
                        help = "H/V spacing of each cell in meters")
    parser.add_argument("--area_threshold", type = float, default = 10,
                        help = "area threshold of building footprints")
    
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
        create_building(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
