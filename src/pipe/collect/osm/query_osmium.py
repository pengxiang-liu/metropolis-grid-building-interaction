# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script queries the PBF data from Geofabrik archive for each city 
based on the boundary.
"""

import os
import configparser
import argparse
import osmium
import json

from qgis.core import *
from tqdm import tqdm


# ----------------------------------------------------------------------- #
# query the PBF from the Geofabrik archive
def query_osmium(config, args, processing, pqt):

    # get the argument
    city = args.city
    # get the Geofabrik download link for the city
    fp_csv = os.path.join(config.get("path", "misc"), "cities.csv")
    df_csv = pd.read_csv(fp_csv)
    df_row = df_csv[df_csv["city_ascii"] == city].iloc[0]
    link = df_row["geofabrik_links"]
    link_split = link.split("/")
    continent, country_or_region = link_split[0], link_split[1]
    file_name = link_split[-1]
    # set the path
    fp_cor = os.path.join(
        config.get("path", ".tmp"), "download",
        "geofabrik", continent, country_or_region
    )
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_pbf = os.path.join(fp_cor, f"{file_name}-latest.osm.pbf")
    fp_col = os.path.join(fp_dir, "collection")
    fp_bnd = os.path.join(fp_col, "boundary", f"{city}.geojson")
    fp_osm = os.path.join(fp_col, "osm")
    for f in [fp_cor, fp_osm]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # define the extraction pipeline
    pipeline = {
        "buildings_a": "building",  # building
        "landuse_a": "land_use",  # land use
        "pois_a": "area_of_interest",  # area of interest
        "pofw_a": "place_of_worship",  # place of worship
        "pois": "point_of_interest",  # point of interest
        "traffic_a": "traffic",  # traffic
        "transport_a": "transport",  # transport
        "roads": "road",  # road
    }

    # run the extraction pipeline for each feature
    for k, v in pipeline.items():
        extract_features(processing, fp_pbf, fp_bnd, fp_osm, k, v)


# ----------------------------------------------------------------------- #
# extract features from the raw data
def extract_features(processing, fp_pbf, fp_bnd, fp_osm, k, v):

    # set the path
    fp_pkg = os.path.join(fp_osm, "geopackage", f"{v}.gpkg")
    fp_out = os.path.join(fp_osm, "osmium", f"{v}.json")
    if os.path.exists(fp_out):
        print(f"{v} already exists, skip extraction.")
        return

    # load the vector layer
    layer = QgsVectorLayer(fp_pkg, "temporary", "ogr")
    if not layer.isValid():
        raise ValueError(f"Unable to load GeoPackage layer: {fp_pkg}")
    if "osm_id" not in layer.fields().names():
        raise ValueError(f"Field 'osm_id' not found in: {fp_pkg}")

    # guess the OSM type for each feature
    osm_id_to_pred_type = {}
    ambiguous_ids = set()
    geometry_type = QgsWkbTypes.geometryType(layer.wkbType())
    for f in layer.getFeatures():
        osm_id = str(f["osm_id"])
        try:
            int(osm_id)
        except (TypeError, ValueError):
            raise ValueError(f"Invalid OSM ID in {fp_pkg}: {osm_id}")

        match geometry_type:
            case QgsWkbTypes.PolygonGeometry:
                # A polygon with multiple parts/rings must be a relation. A
                # single-ring polygon is usually a way, but may still be a
                # relation, so both types are queried below.
                geometry = f.geometry()
                polygons = (geometry.asMultiPolygon()
                            if geometry.isMultipart()
                            else [geometry.asPolygon()])
                if len(polygons) == 1 and len(polygons[0]) == 1:
                    osm_id_to_pred_type[osm_id] = "way"
                else:
                    osm_id_to_pred_type[osm_id] = "relation"
                ambiguous_ids.add(osm_id)
            case QgsWkbTypes.LineGeometry:
                osm_id_to_pred_type[osm_id] = "way"
            case QgsWkbTypes.PointGeometry:
                osm_id_to_pred_type[osm_id] = "node"
            case _:
                raise ValueError(
                    f"Unsupported geometry type in layer: {layer.wkbType()}")

    # Read the PBF once. OSM IDs are only unique inside an entity type, so
    # point/line IDs are matched exactly while polygon IDs are allowed to
    # match either a way or a relation.
    entity_bits = osmium.osm.NODE | osmium.osm.WAY | osmium.osm.RELATION
    id_filter = osmium.filter.IdFilter(
        int(osm_id) for osm_id in osm_id_to_pred_type
    )
    id_filter.enable_for(entity_bits)
    processor = osmium.FileProcessor(
        fp_pbf, entities = entity_bits
    ).with_filter(id_filter)

    type_names = {"n": "node", "w": "way", "r": "relation"}
    candidates = {osm_id: {} for osm_id in osm_id_to_pred_type}
    matched_ids = set()
    with tqdm(total = len(osm_id_to_pred_type),
              desc = f"Reading {v} from PBF", unit = "object") as progress:
        for obj in processor:
            osm_id = str(obj.id)
            if osm_id not in osm_id_to_pred_type:
                continue

            osm_type = type_names.get(obj.type_str())
            predicted_type = osm_id_to_pred_type[osm_id]
            allowed_types = ({"way", "relation"}
                             if osm_id in ambiguous_ids
                             else {predicted_type})
            if osm_type not in allowed_types:
                continue

            data = serialize_osm_object(obj, osm_type)
            previous = candidates[osm_id].get(osm_type)
            if previous is None or data["version"] > previous["version"]:
                candidates[osm_id][osm_type] = data
            if osm_id not in matched_ids:
                matched_ids.add(osm_id)
                progress.update()

    # Resolve ambiguous polygon IDs. Prefer the geometry-based prediction,
    # then fall back to the other possible polygon type when needed.
    result, missing_ids = {}, []
    for osm_id, predicted_type in osm_id_to_pred_type.items():
        matches = candidates[osm_id]
        data = matches.get(predicted_type)
        if data is None and osm_id in ambiguous_ids:
            fallback_type = ("relation" if predicted_type == "way" else "way")
            data = matches.get(fallback_type)
        if data is None:
            missing_ids.append(osm_id)
        else:
            result[osm_id] = data

    if missing_ids:
        preview = ", ".join(missing_ids[:10])
        suffix = "..." if len(missing_ids) > 10 else ""
        print(
            f"Warning: {len(missing_ids)} OSM objects were not found in "
            f"{fp_pbf}: {preview}{suffix}"
        )

    os.makedirs(os.path.dirname(fp_out), exist_ok = True)
    fp_tmp = fp_out + ".tmp"
    with open(fp_tmp, "w", encoding = "utf-8") as f:
        json.dump(result, f, indent = 4, ensure_ascii = False)
    os.replace(fp_tmp, fp_out)
    return result


# ----------------------------------------------------------------------- #
# serialize the non-geometric information of an OSM object
def serialize_osm_object(obj, osm_type):

    timestamp = obj.timestamp.isoformat()
    if timestamp.endswith("+00:00"):
        timestamp = timestamp[:-6] + "Z"

    data = {
        "type": osm_type,
        "id": obj.id,
        "version": obj.version,
        "changeset": obj.changeset,
        "timestamp": timestamp,
        "uid": obj.uid,
        "user": obj.user,
        "visible": obj.visible,
        "tags": dict(obj.tags),
    }

    if osm_type == "way":
        data["nodes"] = [node.ref for node in obj.nodes]
    elif osm_type == "relation":
        member_type_names = {"n": "node", "w": "way", "r": "relation"}
        data["members"] = [
            {
                "type": member_type_names.get(member.type, member.type),
                "ref": member.ref,
                "role": member.role,
            }
            for member in obj.members
        ]

    return data


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    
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
        query_osmium(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
