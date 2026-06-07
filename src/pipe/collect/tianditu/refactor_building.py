# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script extract buildings from the vector tile data of the TianDiTu 
database for Chinese cities.
"""

import os
import configparser
import argparse
import pathlib
import shutil
import numpy as np
import cv2 as cv

from qgis.core import *
from tqdm import tqdm
from itertools import product
from concurrent.futures import ThreadPoolExecutor, as_completed


# ----------------------------------------------------------------------- #
# extract the building data from the vector tile data
def refactor_building(config, args, processing, pqt):

    # get the arguments
    city = args.city
    hv = f"{args.spacing}x{args.spacing}"
    num_workers = args.num_workers
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "tianditu", city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_csv = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_bnd = os.path.join(fp_dir, "collection", "boundary")
    fp_net = os.path.join(fp_bnd, "fishnet", f"fishnet_{hv}_crs3857.gpkg")
    fp_map = os.path.join(fp_dir, "collection", "tianditu")
    for f in [fp_tmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # read the city info
    df_csv = pd.read_csv(fp_csv)
    df_row = df_csv[df_csv["city_ascii"] == args.city].iloc[0]
    if df_row["country/region"] not in ["China", "Hong Kong"]:
        print(f"{city} is not in China, skip TianDiTu data collection.")
        return
    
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
        fp_out = os.path.join(fp_map, "building", f"{d}.gpkg")
        os.makedirs(fp_exp, exist_ok = True)
        print(f"District: {d} ({n + 1}/{len(dist_zone)}) - Building")
        if os.path.exists(fp_out):
            print(f"Building data for {d} has already been collected.")
            continue  # skip if the data has been collected
        prefix = df_row["airport"] + "_D" + str(n + 1).zfill(2)
        retrieve_data(
            processing, pqt, num_workers, zone_feat, prefix, d, 
            fp_cnt, fp_exp, fp_vec, fp_map
        )


# ----------------------------------------------------------------------- #
# retrieve the building data from the vector tile data
def retrieve_data(processing, pqt, num_workers, zone_feat, prefix, d, 
                  fp_cnt, fp_exp, fp_vec, fp_map):

    # set the path
    fp_arc = os.path.join(fp_map, "archive")
    fp_dmp = os.path.join(fp_map, "building")
    for f in [fp_arc, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # extraction (identify the building pixels and convert to polygons)
    get_extracted_layer(processing, pqt, num_workers, zone_feat, d,
                        fp_exp, fp_dmp, fp_vec, fp_cnt)
    # optimization (modify the building pixels)
    get_optimized_layer(processing, pqt, num_workers, zone_feat, d,
                        fp_exp, fp_dmp, fp_vec)
    # post-processing (simplify and filter the building polygons)
    get_processed_layer(processing, pqt, num_workers, prefix, d,
                        fp_exp, fp_dmp)
    
    # archive
    fp_zip = os.path.join(fp_arc, f"{d}.zip")
    if not os.path.exists(fp_zip):
        print("Archiving the intermediate files...")
        shutil.make_archive(os.path.join(fp_arc, d), "zip", fp_exp)


# ----------------------------------------------------------------------- #
# get extracted polygon
def get_extracted_layer(processing, pqt, num_workers, zone_feat, d,
                        fp_exp, fp_dmp, fp_vec, fp_cnt):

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
        para = {'LAYERS': layers, 
                'CRS': QgsCoordinateReferenceSystem('EPSG:3857'), 
                'OUTPUT': fp_mer}
        processing.run(tool, para, feedback = feedback)

    # dissolve the merged layer
    fp_dis = os.path.join(fp_ext, "step2_dissolved.gpkg")
    if not os.path.exists(fp_dis):
        print("Dissolving layers...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:dissolve"
        para = {'INPUT':fp_mer, 'FIELD':[], 'SEPARATE_DISJOINT': False, 
                'OUTPUT': fp_dis}
        processing.run(tool, para, feedback = feedback)

    # multi-part to single-parts
    fp_sin = os.path.join(fp_ext, "step3_separated.gpkg")
    if not os.path.exists(fp_sin):
        print("Converting multi-part to single-parts...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:multiparttosingleparts"
        para = {'INPUT':fp_dis, 'OUTPUT': fp_sin}
        processing.run(tool, para, feedback = feedback)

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
    a_ullr = f"{x_min} {y_max} {x_max} {y_min}"
    # run gdal_translate to geo-reference the raster
    cmd = 'gdal_translate -a_srs EPSG:3857 -of GTiff ' \
          '-a_ullr {} {} {} > NUL'.format(a_ullr, fp_png, fp_tif)
    os.system(cmd)
    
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
    processing.run("native:rastercalc", {
        'LAYERS': [fp_tif],
        'EXPRESSION': expression,
        'EXTENT': None,
        'CELL_SIZE': None,
        'CRS': None,
        'OUTPUT': fp_bin
    })

    # covert raster to vector
    fp_pol = os.path.join(fp_zid, "polygon.gpkg")
    cmd = f'gdal_polygonize -f GPKG {fp_bin} {fp_pol} -b 1 -q > NUL'
    os.system(cmd)
    os.remove(fp_bin)

    # filter out invalid buildings
    layer_tif = QgsRasterLayer(fp_tif, "temporary")
    layer_pol = QgsVectorLayer(fp_pol, "temporary", "ogr")
    layer_cnt = QgsVectorLayer(fp_cnt, "temporary", "ogr")
    admin_boundary = pqt.convert_to_crs3857(
        layer_cnt.getFeature(0).geometry(), layer_cnt.crs().authid()
    )
    feats_original = [f for f in layer_pol.getFeatures()]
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
            pqt.create_layer_from_features(feats_filtered, crs = "EPSG:3857"), 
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

    # check the output layer
    if not os.path.exists(fp_lyr):
        raise Exception("Failed to identify building pixels!")


# ----------------------------------------------------------------------- #
# get optimized polygon
def get_optimized_layer(processing, pqt, num_workers, zone_feat, d,
                        fp_exp, fp_dmp, fp_vec, group_size = 500):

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
    for n, f in enumerate(layer_ext.getFeatures()):
        i = f"Group-{n // group_size}"
        if i not in group_ext:
            group_ext[i] = []
        group_ext[i].append(f)
    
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
        para = {'LAYERS': layers, 
                'CRS': QgsCoordinateReferenceSystem('EPSG:3857'),
                'OUTPUT': fp_mer}
        processing.run(tool, para, feedback = feedback)
    
    # fix geometries for the merged layer
    fp_fix = os.path.join(fp_opt, "step2_fixed.gpkg")
    if not os.path.exists(fp_fix):
        print("Fixing geometries...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:fixgeometries"
        para = {'INPUT': fp_mer, 'METHOD': 1, 'OUTPUT': fp_fix}
        processing.run(tool, para, feedback = feedback)

    # dissolve the fixed layer
    fp_dis = os.path.join(fp_opt, "step3_dissolved.gpkg")
    if not os.path.exists(fp_dis):
        print("Dissolving layers...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:dissolve"
        para = {'INPUT': fp_fix, 'FIELD': [], 'SEPARATE_DISJOINT': False,
                'OUTPUT': fp_dis}
        processing.run(tool, para, feedback = feedback)

    # multi-part to single-parts
    fp_sin = os.path.join(fp_opt, "step4_separated.gpkg")
    if not os.path.exists(fp_sin):
        print("Converting multi-part to single-parts...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:multiparttosingleparts"
        para = {'INPUT': fp_dis, 'OUTPUT': fp_sin}
        processing.run(tool, para, feedback = feedback)
    
    # refactor the layer fields
    fp_ref = os.path.join(fp_opt, "step5_refactored.gpkg")
    if not os.path.exists(fp_ref):
        print("Refactoring layer fields...")
        info = {k: v.geometry() for k, v in zone_feat.items()}
        layer_sin = QgsVectorLayer(fp_sin, "temporary", "ogr")
        feats_sin = [f for f in layer_sin.getFeatures() 
                     if not f.geometry().isNull()]
        zfill_num = len(str(layer_sin.featureCount()))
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
# post-processing (simplify and filter the building polygons)
def get_processed_layer(processing, pqt, num_workers, prefix, d,
                        fp_exp, fp_dmp, min_area = 8.0):
    
    # set the path
    fp_opt = os.path.join(fp_exp, "optimized")
    fp_pro = os.path.join(fp_exp, "processed")
    for f in [fp_pro]:
        if not os.path.exists(f):
            os.makedirs(f)

    # set the distance area calculator
    qda = QgsDistanceArea()

    # simplify the building polygons
    fp_inp = os.path.join(fp_opt, "step5_refactored.gpkg")
    fp_smp = os.path.join(fp_pro, "step1_simplified.gpkg")
    if not os.path.exists(fp_smp):
        print("Simplifying building polygons...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:simplifygeometries"
        para = {'INPUT': fp_inp, 'METHOD': 0, 'TOLERANCE': 0.35, 
                'OUTPUT': fp_smp}
        processing.run(tool, para, feedback = feedback)
    
    # refactor by filtering the building polygons
    fp_ref = os.path.join(fp_pro, "step2_refactored.gpkg")
    if not os.path.exists(fp_ref):
        print("Refactoring layer fields...")
        layer_smp = QgsVectorLayer(fp_smp, "temporary", "ogr")
        feats_smp = [f for f in layer_smp.getFeatures()
                     if not f.geometry().isNull()]
        areas_sts = [qda.measureArea(f.geometry()) >= min_area 
                     for f in feats_smp]
        zfill_num = len(str(sum(areas_sts)))
        attrs, geoms = [], []
        for n, f in enumerate(tqdm(feats_smp, leave = False)):
            if not areas_sts[n]:
                continue
            attrs.append({
                "id": prefix + "_T" + str(len(attrs) + 1).zfill(zfill_num),
                "zone_id": f.attributeMap()["zone_id"],
                "district": d
            })
            geoms.append(f.geometry())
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
    
    # re-project the processed layer
    fp_out = os.path.join(fp_dmp, f"{d}.gpkg")
    if not os.path.exists(fp_out):
        print("Reprojecting layer to EPSG:4326...")
        processing.run("native:reprojectlayer", {
            'INPUT': fp_ref,
            'TARGET_CRS': QgsCoordinateReferenceSystem('EPSG:4326'),
            'OUTPUT': fp_out
        })


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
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
    refactor_building(config, args, processing, pqt)

    # remove the provider and layer registries from memory
    qgis_app.exitQgis()