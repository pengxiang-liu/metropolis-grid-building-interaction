# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script collects the global building dataset from Microsoft Bing Maps 
for each city.
"""

import os
import configparser
import argparse

from qgis.core import *
from tqdm import tqdm


# ----------------------------------------------------------------------- #
# refactor building from Microsoft Bing Maps
def refactor_building(config, args, processing, pqt, min_area = 8.0):
    
    # get the argument
    city = args.city
    spacing = args.spacing  # spacing of the fishnet
    hv = f"{spacing}x{spacing}"
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "collection", "bing", city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_csv = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_bnd = os.path.join(fp_dir, "collection", "boundary")
    fp_net = os.path.join(fp_bnd, "fishnet", f"fishnet_{hv}_crs4326.gpkg")
    fp_dmp = os.path.join(fp_dir, "collection", "bing")
    fp_reg = os.path.join(fp_dmp, "region")
    fp_exp = os.path.join(fp_dmp, "building")
    for f in [fp_tmp, fp_exp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # load the .csv files
    df_csv = pd.read_csv(fp_csv)
    df_row = df_csv[df_csv["city_ascii"] == city].iloc[0]

    # check the location
    if df_row["country/region"] in ["China", "Hong Kong"]:
        print(f"{city} is in China, skip MS-Buildings data collection.")
        return
    
    # check if the refactored building data already exists
    error = 0
    for i in os.listdir(os.path.join(fp_bnd, "district")):
        fp = os.path.join(fp_exp, f"{i.split(".")[0]}.gpkg")
        if not os.path.exists(fp):
            error += 1
    if error == 0:
        print("Bing building data have already been collected.")
        return

    # merge the clipped layers
    fp_mer = os.path.join(fp_tmp, "step1_merged.gpkg")
    layers = [os.path.join(fp_reg, i) for i in os.listdir(fp_reg)
              if i.endswith(".gpkg")]
    if not os.path.exists(fp_mer):
        print("Merging layers...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:mergevectorlayers"
        para = {"LAYERS": layers, "CRS": "EPSG:4326", "OUTPUT": fp_mer}
        processing.run(tool, para, feedback = feedback)
    
    # fix the geometry
    fp_fix = os.path.join(fp_tmp, "step2_fixed.gpkg")
    if not os.path.exists(fp_fix):
        print("Fixing geometries...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:fixgeometries"
        para = {"INPUT": fp_mer, "METHOD": 1, "OUTPUT": fp_fix}
        processing.run(tool, para, feedback = feedback)
    
    # check the validity
    fp_val = os.path.join(fp_tmp, "step3_validated.gpkg")
    if not os.path.exists(fp_val):
        print("Validating geometries...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:checkvalidity"
        para = {"INPUT_LAYER": fp_fix, "METHOD": 2, 
                'IGNORE_RING_SELF_INTERSECTION': False, 
                "VALID_OUTPUT": fp_val}
        processing.run(tool, para, feedback = feedback)
    
    # process the building layer by district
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
    # iterate districts
    for n, (d, zone_feat) in enumerate(dist_zone.items()):
        print(f"Processing buildings in {d}...")
        prefix = df_row["airport"] + "_D" + str(n + 1).zfill(2)
        process_by_district(processing, pqt, zone_feat, prefix, d, fp_tmp, 
                            fp_val, fp_bnd, fp_exp, min_area)


# ----------------------------------------------------------------------- #
# process the building layer by district
def process_by_district(processing, pqt, zone_feat, prefix, d, fp_tmp, 
                        fp_val, fp_bnd, fp_exp, min_area = 8.0):
    
    # set the distance area calculator
    qda = QgsDistanceArea()
    qda.setEllipsoid("WGS84")

    # load the original layer
    layer_val = QgsVectorLayer(fp_val, "temporary", "ogr")

    # clip the building layer by district
    fp_clp = os.path.join(fp_tmp, f"step4_clipped_{d}.gpkg")
    if not os.path.exists(fp_clp):
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:clip"
        para = {'INPUT': fp_val, 
                'OVERLAY': os.path.join(fp_bnd, "district", f"{d}.geojson"), 
                'OUTPUT': fp_clp}
        processing.run(tool, para, feedback = feedback)
    
    # refactor the building features
    fp_out = os.path.join(fp_exp, f"{d}.gpkg")
    if not os.path.exists(fp_out):
        info = {k: v.geometry() for k, v in zone_feat.items()}
        layer_clp = QgsVectorLayer(fp_clp, "temporary", "ogr")
        feats_clp = [f for f in layer_clp.getFeatures()]
        areas_sts = [qda.measureArea(f.geometry()) >= min_area 
                     for f in feats_clp]
        zfill_num = len(str(sum(areas_sts)))
        attrs, geoms = [], []
        for n, f_clp in enumerate(tqdm(feats_clp, leave = False)):
            if not areas_sts[n]:
                continue
            # find the corresponding feature in the validated layer by ID
            f_val = layer_val.getFeature(f_clp.id())
            assert f_val.id() == f_clp.id(), "Feature ID mismatch!"
            # get the geometry and attributes
            geom = f_clp.geometry()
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
            attrs.append({
                "id": prefix + "_B" + str(len(attrs) + 1).zfill(zfill_num),
                "zone_id": zone_id,
                "district": d,
                "height": str(eval(f_val["properties"])["height"]),
                "confidence": str(eval(f_val["properties"])["confidence"])
            })
            geoms.append(f_clp.geometry())
        # save the features to a new GeoPackage file
        pqt.layer_to_geopackage(
            pqt.create_layer_from_attr_geom(
                attrs, geoms, wkb = "MultiPolygon", crs = "EPSG:4326"
            ), output_path = fp_out, crs = "EPSG:4326"
        )


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Singapore",
                        help = "city name")
    parser.add_argument("--spacing", type = int, default = 1000,
                        help = "H/V spacing of each cell in meters")
    parser.add_argument("--num_workers", type = int, default = 4,
                        help = "number of workers for parallel processing")
    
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