# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script calculates the precise boundary for each city.
"""

import os
import configparser
import argparse
import shutil

from qgis.core import *
from unidecode import unidecode


# ----------------------------------------------------------------------- #
# main function
def cal_precise_boundary(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "collection", "boundary", city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_csv = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_src = os.path.join(fp_tmp, "output")
    fp_dst = os.path.join(fp_dir, "collection", "boundary")
    fp_out = os.path.join(fp_dst, f"{city}.geojson")
    for f in [fp_dst]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print("Precise boundary data have already been collected.")
        return
    
    # read the city info
    df_csv = pd.read_csv(fp_csv)
    df_row = df_csv[df_csv["city_ascii"] == city].iloc[0]

    # extract the precise boundary by city
    extract_boundary_by_city(config, processing, pqt, df_row, fp_tmp)
    # move the final output to the destination folder
    for f in os.listdir(fp_src):
        src_path = os.path.join(fp_src, f)
        dst_path = os.path.join(fp_dst, f)
        shutil.move(src_path, dst_path)


# ----------------------------------------------------------------------- #
# extract the precise boundary by city
def extract_boundary_by_city(config, processing, pqt, df_row, fp_tmp):

    # get info
    city = df_row["city_ascii"]
    admin_level = df_row["admin_level"]
    # set path
    fp_bro = os.path.join(fp_tmp, "boundary_remove_ocean_area.gpkg")
    fp_brm = os.path.join(fp_tmp, "boundary_retain_major_area.gpkg")
    fp_out = os.path.join(fp_tmp, "output")
    for f in [fp_out]:
        if not os.path.exists(f):
            os.makedirs(f)

    # measurement tool
    qda = QgsDistanceArea()
    qda.setEllipsoid("WGS84")

    # measure the area of the source boundary
    ref = {"fp_bro": 0, "fp_brm": 0}
    for k in ref.keys():
        layer = QgsVectorLayer(eval(k), "temporary", "ogr")
        assert layer.isValid(), f"Failed to load layer."
        for f in layer.getFeatures():
            geom = f.geometry()
            ref[k] += qda.measureArea(geom)
    
    # determine the appropriate boundary extraction method based on city
    match city:
        # extract from political boundary (for Paris only)
        case _ if city in ["Paris"]:
            fn = "boundary_local_authority"
            layer = filter_boundary(processing, pqt, qda, fn, fp_tmp, fp_bro)
            feats = {n: [] for n in ["local_authority"]}
            for f in layer.getFeatures():
                c1 = f.attributeMap()["osm_type"] == "relation"
                c2 = f.attributeMap()["local_authority:FR"] == "EPT"
                if c1 == True and c2 == True:
                    feats["local_authority"].append(f)
            # get the feature of city of Paris (osm_id = 7444)
            fn = "boundary_administrative"
            tp = "multipolygons"
            fp_bax = os.path.join(fp_tmp, f"{fn}.gpkg|layername={fn}_{tp}")
            layer = QgsVectorLayer(fp_bax, "temporary", "ogr")
            for f in layer.getFeatures():
                if str(f["osm_id"]) == "7444":
                    feats["local_authority"].append(f)
                    break
            # get the district boundary with the smallest coverage error
            success = iterate_features(
                processing, feats, city, ref, qda, pqt, 
                fp_bro, fp_tmp, fp_out
            )
            if success == True:
                return
        
        # extract from political boundary (for Los Angeles only)
        case _ if city in ["Los_Angeles"]:
            fn = "boundary_political"
            layer = filter_boundary(processing, pqt, qda, fn, fp_tmp, fp_bro)
            feats = {n: [] for n in ["political"]}
            for f in layer.getFeatures():
                i = f.attributeMap()["boundary"]
                if i in feats:
                    feats[i].append(f)
            # get the district boundary with the smallest coverage error
            success = iterate_features(
                processing, feats, city, ref, qda, pqt, 
                fp_bro, fp_tmp, fp_out
            )
            if success == True:
                return
            
        # extract from admin boundary (for other cities)
        case _:
            fn = "boundary_administrative"
            layer = filter_boundary(processing, pqt, qda, fn, fp_tmp, fp_bro)
            feats = {f"admin_level_{n}": [] for n in range(1, 13)}  # 1 to 12
            for f in layer.getFeatures():
                i = f.attributeMap()["admin_level"]
                if i == None or i == "None":
                    continue
                if i.isnumeric() and int(i) <= admin_level:
                    continue
                feats[f"admin_level_{i}"].append(f)
            # get the district boundary with the smallest coverage error
            success = iterate_features(
                processing, feats, city, ref, qda, pqt, 
                fp_bro, fp_tmp, fp_out
            )
            if success == True:
                return
    
    # raise an exception if no suitable district boundary found
    raise Exception("Failed to extract district boundary.")


# ----------------------------------------------------------------------- #
# filter the boundary features based on the coverage error
def filter_boundary(processing, pqt, qda, fn, fp_tmp, fp_bro):
    
    # intersection
    suffix = "|layername=" + fn + "_multipolygons"
    fp_pkg = os.path.join(fp_tmp, fn + ".gpkg")
    fp_int = os.path.join(fp_tmp, f"{fn}_intersection.gpkg")
    processing.run("native:intersection", {
        'INPUT': fp_pkg + suffix,
        'OVERLAY': fp_bro,
        'INPUT_FIELDS': [],
        'OVERLAY_FIELDS': [],
        'OVERLAY_FIELDS_PREFIX': '',
        'GRID_SIZE': None,
        'OUTPUT': fp_int,
    })

    # filter features
    fp_bif = os.path.join(fp_tmp, f"{fn}_intersection_filtered.gpkg")
    layer_int = QgsVectorLayer(fp_int, "temporary", "ogr")
    layer_pkg = QgsVectorLayer(fp_pkg + suffix, "temporary", "ogr")
    feats_int = {f["full_id"]: f for f in layer_int.getFeatures()}
    feats_pkg = {f["full_id"]: f for f in layer_pkg.getFeatures()}
    attrs, geoms = [], []
    for full_id, f_int in feats_int.items():
        f_pkg = feats_pkg[full_id]
        attr_int, geom_int = f_int.attributeMap(), f_int.geometry()
        attr_pkg, geom_pkg = f_pkg.attributeMap(), f_pkg.geometry()
        area_int = qda.measureArea(geom_int)
        area_pkg = qda.measureArea(geom_pkg)
        if area_int / area_pkg >= 0.1:
            attrs.append(attr_pkg)
            geoms.append(geom_pkg)
    pqt.layer_to_geopackage(
        pqt.create_layer_from_attr_geom(attrs, geoms),
        output_path = fp_bif, crs = "EPSG:4326"
    )

    # return the filtered layer
    layer_bif = QgsVectorLayer(fp_bif, "temporary", "ogr")
    return layer_bif


# ----------------------------------------------------------------------- #
# iterate features to find the best district boundary
def iterate_features(processing, feats, city, ref, qda, pqt, 
                     fp_bro, fp_tmp, fp_out):
    
    # special case for London
    v_sc = []
    if city == "London" and "admin_level_6" in feats:
        f = feats["admin_level_6"][0]
        attr, geom = f.attributeMap(), f.geometry()
        name = get_district_name(city, attr)
        assert name == "City_Of_London", "District name is incorrect."
        v_sc = [f]
    # iterate features
    for k, v in feats.items():
        if len(v + v_sc) < 5:  # skip if too few districts
            continue
        fp_dmp = os.path.join(fp_tmp, k)
        shutil.rmtree(fp_dmp, ignore_errors = True)
        if not os.path.exists(fp_dmp):
            os.makedirs(fp_dmp)
        area_dst = 0
        for f in v + v_sc:
            attr = f.attributeMap()
            geom = f.geometry()
            name = get_district_name(city, attr)
            if qda.measureArea(geom) < 1e3:  # skip small area
                continue
            fp_dis = os.path.join(fp_dmp, f"{name}.geojson")
            assert not os.path.exists(fp_dis), "File already exists."
            pqt.layer_to_geojson(create_boundary_layer(f, pqt), fp_dis)
            area_dst += qda.measureArea(geom)
        error = min([abs(x - area_dst) / x for x in ref.values()])
        if error < 2.5e-2:
            print(f"Found district boundaries with error {error:.4f}")
            shutil.rmtree(fp_out, ignore_errors = True)
            if city in ["Melbourne"]:
                process_city_using_district(
                    processing, city, pqt, qda, fp_bro, fp_tmp, 
                    fp_dmp, fp_out
                )
            else:
                process_district_using_city(
                    processing, city, pqt, qda, fp_bro, fp_tmp, 
                    fp_dmp, fp_out
                )
            return True
    # return False if no suitable district boundary found
    return False


# ----------------------------------------------------------------------- #
# get district name
def get_district_name(city, attr):

    import qgis.core
    name = str(unidecode(attr["name"]))
    if "name:en" in attr:  # prefer English name if available
        c1 = attr["name:en"] != qgis.core.NULL
        c2 = str(attr["name:en"]) != city
        c3 = str(attr["name:en"]) != "NULL"
        c4 = str(attr["name:en"]) != "None"
        if all([c1, c2, c3, c4]):
            name = str(attr["name:en"])

    name = name.title()
    for x in [" - ", "--", " ", "-", "/"]:
        if x in name:
            name = name.replace(x, "_")
    for x in ["District_", "_District"]:
        if x in name and "Council_District" not in name:
            name = name.replace(x, "")
    if name == "Paris":
        name = "City_Of_Paris"
    return name


# ----------------------------------------------------------------------- #
# process city-level boundary using district boundary
def process_city_using_district(processing, city, pqt, qda, fp_bro, 
                                fp_tmp, fp_dmp, fp_out):
    # set path
    fp_dis = os.path.join(fp_out, "district")
    for f in [fp_dis]:
        if not os.path.exists(f):
            os.makedirs(f)
    # merge all district boundaries
    fp_cme = os.path.join(fp_tmp, "city_merged.gpkg")
    processing.run("native:mergevectorlayers", {
        'LAYERS': [os.path.join(fp_dmp, f) for f in os.listdir(fp_dmp)],
        'OUTPUT': fp_cme
    })
    # dissolve the merged layer
    fp_cdi = os.path.join(fp_tmp, "city_dissolved.gpkg")
    processing.run("native:dissolve", {
        'INPUT': fp_cme,
        'OUTPUT': fp_cdi
    })
    # export
    export_original_boundary(
        processing, city, qda, pqt, fp_cdi, fp_tmp, fp_dmp, fp_out
    )


# ----------------------------------------------------------------------- #
# process district boundary using city-level boundary
def process_district_using_city(processing, city, pqt, qda, fp_bro, 
                                fp_tmp, fp_dmp, fp_out):
    # set path
    fp_dis = os.path.join(fp_out, "district")
    for f in [fp_dis]:
        if not os.path.exists(f):
            os.makedirs(f)

    # convert multi-part to single-parts
    fp_dsp = os.path.join(fp_tmp, "district_single_parts.gpkg")
    processing.run("native:multiparttosingleparts", {
        'INPUT': fp_bro,
        'OUTPUT': fp_dsp
    })
    # label the single-part layer
    fp_dgl = os.path.join(fp_tmp, "district_geometry_labeled.gpkg")
    layer_bsp = QgsVectorLayer(fp_dsp, "temporary", "ogr")
    feats_bsp = [f for f in layer_bsp.getFeatures()]
    attrs, geoms = [], []
    for i, f in enumerate(feats_bsp):
        attrs.append({"geom_id": str(i + 1)})  # start from 1
        geoms.append(f.geometry())
    pqt.layer_to_geopackage(
        pqt.create_layer_from_attr_geom(attrs, geoms),
        output_path = fp_dgl, crs = "EPSG:4326"
    )

    # determine the main district affiliation for each single-part geometry
    fp_dga = os.path.join(fp_tmp, "district_geometry_assigned.gpkg")
    layer_bgi = QgsVectorLayer(fp_dgl, "temporary", "ogr")
    feats_bgi = [f for f in layer_bgi.getFeatures()]
    # get the features of district boundaries
    feats_dis = {}
    for i in os.listdir(fp_dmp):
        layer = QgsVectorLayer(os.path.join(fp_dmp, i), "temporary", "ogr")
        feats_dis[i.split(".")[0]] = [f for f in layer.getFeatures()]
    # assign the district with the largest intersection area to the geometry
    attrs, geoms = [], []
    for f_bgi in feats_bgi:
        intersects = {k: 0 for k in feats_dis.keys()}
        for k, v in feats_dis.items():
            for f_dis in v:
                if f_bgi.geometry().intersects(f_dis.geometry()):
                    # calculate the intersection area
                    geom_bgi = f_bgi.geometry()
                    geom_dis = f_dis.geometry()
                    area = qda.measureArea(geom_bgi.intersection(geom_dis))
                    intersects[k] += area
        # find the district with the largest intersection area
        main_district = max(intersects, key = intersects.get)
        # update the attributes and geometries
        attrs.append({"geom_id": f_bgi["geom_id"], "district": main_district})
        geoms.append(f_bgi.geometry())
    pqt.layer_to_geopackage(
        pqt.create_layer_from_attr_geom(attrs, geoms),
        output_path = fp_dga, crs = "EPSG:4326"
    )

    # merge geometries by district
    fp_dgm = os.path.join(fp_tmp, "district_geometry_merged.gpkg")
    processing.run("native:mergevectorlayers", {
        'LAYERS': [os.path.join(fp_dmp, f) for f in os.listdir(fp_dmp)], 
        'OUTPUT': fp_dgm
    })
    # intersect the broken geometries with the assigned geometries
    fp_dgi = os.path.join(fp_tmp, "district_geometry_intersected.gpkg")
    processing.run("native:intersection", {
        'INPUT': fp_dgm, 
        'OVERLAY': fp_dga, 
        'INPUT_FIELDS': ['full_id', 'layer'], 
        'OVERLAY_FIELDS': ['geom_id', 'district'], 
        'OVERLAY_FIELDS_PREFIX': '',
        'GRID_SIZE': None,
        'OUTPUT': fp_dgi,
    })
    # break up into single-part geometries
    fp_dgb = os.path.join(fp_tmp, "district_geometry_broken.gpkg")
    processing.run("native:multiparttosingleparts", {
        'INPUT': fp_dgi, 
        'OUTPUT': fp_dgb
    })

    # re-assign the district affiliation for each single-part geometry
    layer_dgb = QgsVectorLayer(fp_dgb, "temporary", "ogr")
    feats_dgb = [f for f in layer_dgb.getFeatures()]
    districts = {}
    for f in feats_dgb:
        attr, geom = f.attributeMap(), f.geometry()
        name = attr["layer"]
        if attr["layer"] != attr["district"]:
            if qda.measureArea(geom) <= 2e4:
                name = attr["district"]
        if name not in districts:
            districts[name] = {"attrs": [], "geoms": [], "full_id": None}
        districts[name]["attrs"].append(attr)
        districts[name]["geoms"].append(geom)
        if districts[name]["full_id"] is None:
            if qda.measureArea(geom) >= 2e4:
                districts[name]["full_id"] = attr["full_id"]
    fp_mod = fp_dmp + "_modified"
    if not os.path.exists(fp_mod):
        os.makedirs(fp_mod)
    for k, v in districts.items():
        assert v["full_id"] is not None, "Full ID is missing."
        pqt.layer_to_geojson(
            pqt.create_layer_from_attr_geom(
                [{"full_id": v["full_id"]}], 
                [QgsGeometry.unaryUnion(v["geoms"])]
            ),
            os.path.join(fp_mod, f"{k}.geojson")
        )

    # merge all district boundaries
    fp_cme = os.path.join(fp_tmp, "city_merged.gpkg")
    processing.run("native:mergevectorlayers", {
        'LAYERS': [os.path.join(fp_mod, f) for f in os.listdir(fp_mod)], 
        'OUTPUT': fp_cme
    })
    # difference the merged layer
    fp_cdi = os.path.join(fp_tmp, "city_difference.gpkg")
    processing.run("native:symmetricaldifference", {
        'INPUT': fp_bro,
        'OVERLAY': fp_cme,
        'OUTPUT':fp_cdi,
    })

    # check if the difference layer is empty
    layer_cdi = QgsVectorLayer(fp_cdi, "temporary", "ogr")
    assert layer_cdi.isValid(), "Failed to load the difference layer."
    if layer_cdi.featureCount() == 0:  # perfect match
        export_original_boundary(
            processing, city, qda, pqt, fp_bro, fp_tmp, fp_mod, fp_out
        )
    else:
        export_modified_boundary(
            processing, city, qda, pqt, fp_bro, fp_tmp, fp_mod, fp_out
        )


# ----------------------------------------------------------------------- #
# export original boundary
def export_original_boundary(processing, city, qda, pqt, fp_bro, fp_tmp, 
                             fp_mod, fp_out):
    # set path
    fp_dis = os.path.join(fp_out, "district")
    for f in [fp_dis]:
        if not os.path.exists(f):
            os.makedirs(f)
    # copy the original boundary to the folder
    shutil.copytree(fp_mod, fp_dis, dirs_exist_ok = True)
    layer = QgsVectorLayer(fp_bro, "temporary", "ogr")
    pqt.layer_to_geojson(
        create_boundary_layer(layer.getFeature(1), pqt),
        os.path.join(fp_out, f"{city}.geojson")
    )


# ----------------------------------------------------------------------- #
# export modified boundary
def export_modified_boundary(processing, city, qda, pqt, fp_bro, fp_tmp, 
                             fp_mod, fp_out):
    # set path
    fp_dis = os.path.join(fp_out, "district")
    for f in [fp_dis]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # intersection
    fp_cme = os.path.join(fp_tmp, "city_merged.gpkg")
    fp_cbs = os.path.join(fp_tmp, "city_boundary_intersection.gpkg")
    processing.run("native:intersection", {
        'INPUT': fp_cme, 
        'OVERLAY': fp_bro,
        'INPUT_FIELDS': [],
        'OVERLAY_FIELDS': [],
        'OVERLAY_FIELDS_PREFIX': '',
        'GRID_SIZE': None,
        'OUTPUT': fp_cbs,
    })

    # dissolve the intersected layer
    fp_cdi = os.path.join(fp_tmp, "city_boundary_dissolved.gpkg")
    processing.run("native:dissolve", {
        'INPUT': fp_cbs,
        'OUTPUT': fp_cdi
    })

    # output district boundaries
    layer_cbs = QgsVectorLayer(fp_cbs, "temporary", "ogr")
    feats_cbs = [f for f in layer_cbs.getFeatures()]
    for f in feats_cbs:
        attr, geom = f.attributeMap(), f.geometry()
        name = attr["layer"]
        pqt.layer_to_geojson(
            pqt.create_layer_from_attr_geom(
                [{"full_id": attr["full_id"]}], [geom]
            ),
            os.path.join(fp_dis, f"{name}.geojson")
        )
    # output city boundary
    layer_cdi = QgsVectorLayer(fp_cdi, "temporary", "ogr")
    pqt.layer_to_geojson(
        create_boundary_layer(layer_cdi.getFeature(1), pqt),
        os.path.join(fp_out, f"{city}.geojson")
    )


# ----------------------------------------------------------------------- #
# create boundary layer
def create_boundary_layer(feature, pqt):
    layer = pqt.create_layer_from_attr_geom(
        [{"full_id": feature.attributeMap()["full_id"]}], 
        [feature.geometry()]
    )
    return layer


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--spacing", type = int, default = 1000,
                        help = "H/V spacing of each cell in meters")
    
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
        cal_precise_boundary(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
