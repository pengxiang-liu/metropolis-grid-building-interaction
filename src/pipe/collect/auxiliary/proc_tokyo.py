# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script collects the auxiliary building data for Tokyo, Japan, 
- PLATEAU project
- Land Use Status Survey GIS data
"""

import os
import configparser
import argparse
import requests
import subprocess
import unidecode
import zipfile
import shutil
import json
import re

from qgis.core import *
from qgis.PyQt import sip
from tqdm import tqdm
from pathlib import Path
from xml.etree import ElementTree as et
from html.parser import HTMLParser
from urllib.parse import urlparse, unquote
from util_download import tqdm_downloader
from util_format import align_format


# ----------------------------------------------------------------------- #
# download the building footprint data from the PLATEAU dataset
def download_building_footprints(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_dld = os.path.join(config.get("path", ".tmp"), "download",
                          "municipality", city, "PLATEAU")
    fp_wsp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "auxiliary", city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_bnd = os.path.join(fp_dir, "collection", "boundary")
    fp_dis = os.path.join(fp_bnd, "district")
    fp_dmp = os.path.join(fp_wsp, "inputs")
    fp_out = os.path.join(fp_dmp, "building_footprints.gpkg")
    for f in [fp_dld, fp_wsp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    # skip the process if the output file already exists
    if os.path.exists(fp_out):
        return

    # get the district names from the boundary data
    districts = []
    for fn in os.listdir(fp_dis):
        if fn.endswith(".geojson"):
            district = unidecode.unidecode(fn.split(".")[0].lower())
            districts.append(district)

    # download the building footprint data for each district
    for n, district in enumerate(districts):
        print(f"[{n + 1}/{len(districts)}] Processing {district}...")
        # the path
        fp_exp = os.path.join(fp_dld, district)
        fp_zip = os.path.join(fp_exp, "archive.zip")
        fp_gfs = os.path.join(fp_exp, "building_level_of_detail.gfs")
        fp_gml = os.path.join(fp_exp, "building_citygml")
        fp_pkg = os.path.join(fp_exp, "building_geopackage")
        fp_bld = os.path.join(fp_exp, "building.gpkg")
        for f in [fp_exp, fp_gml, fp_pkg]:
            if not os.path.exists(f):
                os.makedirs(f)
        # download the raw data if it does not exist
        if not os.path.exists(fp_zip):
            tqdm_downloader(get_plateau_url(district), fp_zip)

        # post-process the downloaded data
        if not os.path.exists(fp_bld):
            write_gfs_schema(fp_gfs)
            unzip_building_archives(fp_zip, fp_gfs, fp_gml, fp_pkg)
            merge_building_by_lod(fp_pkg, fp_bld)

    # merge the buildings for all districts into a single geopackage
    if not os.path.exists(fp_out):
        print(f"Merging building footprints for all districts...")
        attrs, geoms, bid = [], [], set()
        for d in tqdm(districts):
            fp = os.path.join(fp_dld, d, "building.gpkg")
            vl = QgsVectorLayer(fp, "temporary", "ogr")
            fields = vl.fields().names()
            for f in tqdm(vl.getFeatures(), total = vl.featureCount(),
                          leave = False):
                attr, geom = f.attributes(), f.geometry()
                if f["buildingID"] in bid:
                    continue
                attrs.append(dict(zip(fields, attr)))
                geoms.append(geom.makeValid())
                bid.add(f["buildingID"])
        pqt.layer_to_geopackage(
            pqt.create_layer_from_attr_geom(attrs, geoms),
            fp_out, crs = "EPSG:4326"
        )


# ----------------------------------------------------------------------- #
# download building attributes from the Land Use Status Survey GIS data
def download_building_attributes(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_dld = os.path.join(config.get("path", ".tmp"), "download",
                          "municipality", city, "Land Use Status Survey")
    fp_wsp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "auxiliary", city)
    fp_jsn = os.path.join(fp_dld, "metadata.json")
    fp_dmp = os.path.join(fp_wsp, "inputs")
    fp_out = os.path.join(fp_dmp, "building_attributes.gpkg")
    for f in [fp_dld, fp_wsp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    # skip the process if the output file already exists
    if os.path.exists(fp_out):
        return

    # download the Land Use Status Survey GIS data
    meta = get_luss_url(fp_jsn)
    print("Downloading the Land Use Status Survey GIS data...")
    for n, (name, url) in enumerate(meta):
        print(f"[{n + 1}/{len(meta)}] Processing {name}...")
        # set the path
        fp_exp = os.path.join(fp_dld, name)
        fp_zip = os.path.join(fp_exp, "archive.zip")
        fp_shp = os.path.join(fp_exp, "shapefile")
        fp_pkg = os.path.join(fp_exp, "geopackage")
        fp_stk = os.path.join(fp_pkg, "building_stock.gpkg")
        fp_add = os.path.join(fp_pkg, "building_added.gpkg")
        for f in [fp_exp, fp_shp, fp_pkg]:
            if not os.path.exists(f):
                os.makedirs(f)
        # download the raw data
        if not os.path.exists(fp_zip):
            tqdm_downloader(url, fp_zip)
        # post-process the downloaded data
        unpack_building_stock(processing, pqt, fp_zip, fp_shp, fp_stk)
        filter_building_stock(processing, pqt, fp_stk, fp_add)

    # compare the added buildings with the existing building footprints
    print("Verifying the building data...")
    sorted_name = [n for n, _ in sorted(meta, key = lambda x: x[0])][::-1]
    sorted_kubu = [n for n in sorted_name if n.startswith("Kubu")]
    sorted_tama = [n for n in sorted_name if n.startswith("Tama")]
    comparisons = []
    for lst in [sorted_kubu, sorted_tama]:
        for a, b in zip(lst, lst[1:]):
            comparisons.append((a, b))
    for n, (a, b) in enumerate(comparisons):
        print(f"[{n + 1}/{len(comparisons)}] Comparing {a} and {b}...")
        # set the path
        fp_new = os.path.join(fp_dld, a, "new_construction.gpkg")
        verify_building_increment(processing, pqt, a, b, fp_dld, fp_new)

    # merge by priority
    dataset = sorted(
        [i[0] for i in comparisons], 
        key = lambda s: (-int(s.rsplit('_', 1)[1]), s[0])
    )
    merge_by_priority(processing, pqt, dataset, fp_dld, fp_out)


# ----------------------------------------------------------------------- #
# match the coordinates of footprints and attributes geographically
def match_coordinates(config, args, processing, pqt):

    # get the argument
    city = args.city
    threshold = args.threshold
    # set the path
    fp_wsp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "collection", "auxiliary", city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_bnd = os.path.join(fp_dir, "collection", "boundary")
    fp_cit = os.path.join(fp_bnd, f"{city}.geojson")
    fp_pkg = os.path.join(fp_wsp, "inputs", "building_footprints.gpkg")
    fp_atr = os.path.join(fp_wsp, "inputs", "building_attributes.gpkg")
    fp_dmp = os.path.join(fp_wsp, "intermediates")
    fp_val = os.path.join(fp_dmp, "step1_validation.gpkg")
    fp_ext = os.path.join(fp_dmp, "step2_extraction.gpkg")
    fp_ctr = os.path.join(fp_dmp, "step3_centroid.gpkg")
    fp_mat = os.path.join(fp_dmp, "step4_matching.gpkg")
    fp_out = os.path.join(fp_wsp, "building.gpkg")
    for f in [fp_wsp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    # skip the process if the file already exists
    if os.path.exists(fp_out):
        print("Building footprint-attribute matching completed.")
        return

    # define distance-area measurement
    qda = QgsDistanceArea()
    qda.setEllipsoid("WGS84")

    plateau_usage = {
        "401": "Office",
        "402": "Commercial",
        "403": "Accommodation",
        "404": "Commercial Mixed-use",
        "411": "Residential",
        "412": "Apartments",
        "413": "Residential with Retail",
        "414": "Apartments with Retail",
        "415": "Residential with Workshop",
        "421": "Government",
        "422": "Education & Welfare",
        "431": "Transport & Storage",
        "441": "Industrial",
        "451": "Agriculture, Forestry & Fishery",
        "452": "Utilities",
        "453": "Defense",
        "454": "Other",
        "461": "Unknown",
    }

    # validation
    if not os.path.exists(fp_val):
        print("Step [1/4]: Validating building geometries...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:checkvalidity"
        para = {"INPUT_LAYER": fp_pkg, "METHOD": 2, "VALID_OUTPUT": fp_val}
        processing.run(tool, para, feedback = feedback)

    # extract the building footprints based on city boundary
    if not os.path.exists(fp_ext):
        print("Step [2/4]: Extracting buildings from city boundary...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:extractbylocation"
        para = {"INPUT": fp_val, "PREDICATE": [6], "INTERSECT": fp_cit,
                "OUTPUT": fp_ext}
        processing.run(tool, para, feedback = feedback)

    # create centroid layer for buildings
    if not os.path.exists(fp_ctr):
        print("Step [3/4]: Creating centroids for buildings...")
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:centroids"
        para = {"INPUT": fp_ext, "ALL_PARTS": False, "OUTPUT": fp_ctr}
        processing.run(tool, para, feedback = feedback)

    # match the coordinates of building footprints and attributes
    if not os.path.exists(fp_mat):
        print("Step [4/4]: Matching building footprints and attributes...")
        layer_ext = QgsVectorLayer(fp_ext, "temporary", "ogr")
        layer_atr = QgsVectorLayer(fp_atr, "temporary", "ogr")
        layer_ctr = QgsVectorLayer(fp_ctr, "temporary", "ogr")
        index_atr = QgsSpatialIndex(layer_atr.getFeatures())
        count_ctr = layer_ctr.featureCount()
        attrs, geoms = [], []
        for f_ctr in tqdm(layer_ctr.getFeatures(), total = count_ctr):
            attr_ctr, geom_ctr = f_ctr.attributeMap(), f_ctr.geometry()
            temp = {"type": "", "year": "", "height": ""}
            # type mapping
            ut = attr_ctr["usage"]
            if ut in plateau_usage:
                temp["type"] = plateau_usage[ut]
            # height
            ht = float(attr_ctr["measuredHeight"])
            if ht is not None and ht > 0:
                assert attr_ctr["measuredHeight_uom"] == "m", "Error!"
                temp["height"] = round(ht, 1)
            # nearest neighbor search
            pt_ctr = geom_ctr.asPoint()
            neighbors = index_atr.nearestNeighbor(pt_ctr, 1)
            if neighbors != []:
                f_atr = layer_atr.getFeature(neighbors[0])
                attr_atr, geom_atr = f_atr.attributeMap(), f_atr.geometry()
                pt_atr = geom_atr.asPoint()
                if qda.measureLine(pt_ctr, pt_atr) <= threshold:
                    y_min, y_max = attr_atr["year"].split("-")
                    year = str(int((float(y_min) + float(y_max)) // 2))
                    temp["year"] = year
            # append the attributes and geometries
            attrs.append(temp)
            geoms.append(layer_ext.getFeature(f_ctr.id()).geometry())
        pqt.layer_to_geopackage(
            pqt.create_layer_from_attr_geom(attrs, geoms),
            fp_mat, crs = "EPSG:4326"
        )

    # copy the final output to the target folder
    shutil.copy(fp_mat, fp_out)


# ----------------------------------------------------------------------- #
# resolve download URL through the PLATEAU catalogue and CKAN metadata
def get_plateau_url(district, year = 2025):
    
    if not isinstance(district, str) or not district:
        raise ValueError("district must be a non-empty district name")

    class CatalogueParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.datasets = set()

        def handle_starttag(self, tag, attrs):
            if tag == "a":
                href = dict(attrs).get("href", "")
                parsed = urlparse(href)
                if parsed.hostname == "www.geospatial.jp":
                    match = re.fullmatch(
                        r"/ckan/dataset/(plateau-(13\d{3})-"
                        r"([a-z]+)-(?:ku|shi|machi|mura)-(\d{4}))/?",
                        parsed.path
                    )
                    if match:
                        self.datasets.add(match.groups())

    with requests.Session() as session:
        response = session.get(
            "https://www.mlit.go.jp/plateau/open-data/", timeout = (10, 60)
        )
        response.raise_for_status()
        parser = CatalogueParser()
        parser.feed(response.text)
        datasets = [d for d in parser.datasets if d[2] == district
                    and (year is None or d[3] == str(year))]
        if year is None and datasets:
            newest = max(d[3] for d in datasets)
            datasets = [d for d in datasets if d[3] == newest]
        if len(datasets) != 1:
            raise ValueError(
                f"Expected one PLATEAU dataset for {district!r}, "
                f"year={year}; found {len(datasets)}"
            )
        dataset, code, _, dataset_year = datasets[0]
        response = session.get(
            "https://www.geospatial.jp/ckan/api/3/action/package_show",
            params = {"id": dataset}, timeout = (10, 60)
        )
        response.raise_for_status()
        payload = response.json()
        if not payload.get("success"):
            raise ValueError(f"CKAN lookup failed for {dataset}")
        resources = set()
        for resource in payload["result"].get("resources", []):
            url = resource.get("url", "")
            parsed = urlparse(url)
            match = re.fullmatch(
                r"/assets/([0-9a-f]{2}/[0-9a-f-]+)/"
                + re.escape(code + "_" + district)
                + r"-(?:ku|shi|machi|mura)_(?:pref|city)_"
                + dataset_year + r"_citygml_\d+_op\.zip",
                unquote(parsed.path)
            )
            if (parsed.scheme == "https"
                    and parsed.hostname == "assets.cms.plateau.reearth.io"
                    and match):
                resources.add(url)
        if len(resources) != 1:
            raise ValueError(
                f"Expected one CityGML archive for {dataset}; "
                f"found {len(resources)}"
            )
        return next(iter(resources))


# ----------------------------------------------------------------------- #
# write the schema used to expose every building LOD as a geometry field
def write_gfs_schema(filename):

    def add_element(parent, name, text):
        element = et.SubElement(parent, name)
        element.text = text
        return element

    if os.path.exists(filename):
        return

    root = et.Element("GMLFeatureClassList")
    add_element(root, "SequentialLayers", "true")
    feature = et.SubElement(root, "GMLFeatureClass")
    add_element(feature, "Name", "Building")
    add_element(feature, "ElementPath", "Building")

    for lod in range(1, 5):
        geometry_name = f"lod{lod}Solid"
        geometry = et.SubElement(feature, "GeomPropertyDefn")
        add_element(geometry, "Name", geometry_name)
        add_element(geometry, "ElementPath", geometry_name)
        add_element(geometry, "Type", "PolyhedralSurfaceZ")

    add_element(
        feature, "SRSName",
        "http://www.opengis.net/def/crs/EPSG/0/6697"
    )
    properties = (
        ("buildingID",
         "buildingIDAttribute|BuildingIDAttribute|buildingID", "String"),
        ("usage", "usage", "Integer"),
        ("landUseType",
         "buildingDetailAttribute|BuildingDetailAttribute|landUseType",
         "Integer"),
        ("measuredHeight", "measuredHeight", "Real"),
        ("measuredHeight_uom", "measuredHeight@uom", "String")
    )
    for name, element_path, field_type in properties:
        field = et.SubElement(feature, "PropertyDefn")
        add_element(field, "Name", name)
        add_element(field, "ElementPath", element_path)
        add_element(field, "Type", field_type)

    tree = et.ElementTree(root)
    et.indent(tree, space = "  ")
    tree.write(filename, encoding = "utf-8", xml_declaration = False)


# ----------------------------------------------------------------------- #
# unzip the building archives
def unzip_building_archives(fp_zip, fp_gfs, fp_gml, fp_pkg):

    def get_building_level_of_detail(filename):
        level_of_detail = set()
        with open(filename, "rb") as f:
            for _, element in et.iterparse(f, events = ("end",)):
                local_name = element.tag.rsplit("}", 1)[-1]
                match = re.fullmatch(r"lod([1-4])Solid", local_name)
                if match:
                    level_of_detail.add(int(match.group(1)))
                element.clear()
        return sorted(level_of_detail)

    # extract the GFS and GML files from the downloaded ZIP archive
    with zipfile.ZipFile(fp_zip, "r") as zip_ref:
        namelist = []
        for i in zip_ref.namelist():
            if i.startswith("udx/bldg") and i.endswith(".gml"):
                namelist.append(i)
        for i in tqdm(namelist):
            fn = os.path.basename(i)
            fp_src = os.path.join(fp_gml, fn)
            fp_aux = os.path.join(fp_gml, fn.replace(".gml", ".gfs"))
            if not os.path.exists(fp_src):
                with open(fp_src, "wb") as f:
                    f.write(zip_ref.read(i))
            for lod in get_building_level_of_detail(fp_src):
                geometry = f"lod{lod}Solid"
                basename = os.path.splitext(fn)[0]
                fp_dst = os.path.join(
                    fp_pkg, f"{basename}_lod{lod}.gpkg"
                )
                if os.path.exists(fp_dst):
                    continue
                sql = (
                    f"SELECT {geometry}, buildingID, usage, landUseType, "
                    "measuredHeight, measuredHeight_uom "
                    f"FROM Building WHERE {geometry} IS NOT NULL"
                )
                cmd = [
                    "ogr2ogr", "-f", "GPKG", fp_dst, fp_src,
                    "-oo", f"GFS_TEMPLATE={fp_gfs}",
                    "-overwrite", "-forceNullable",
                    "-fieldTypeToString", "IntegerList,RealList,StringList",
                    "-nln", "Building",
                    "-lco", "GEOMETRY_NAME=geometry",
                    "-nlt", "MULTIPOLYGONZ",
                    "-sql", sql
                ]
                subprocess.run(cmd, check = True)
            if os.path.exists(fp_aux):
                os.remove(fp_aux)


# ----------------------------------------------------------------------- #
# unzip the building archives
def merge_building_by_lod(fp_pkg, fp_bld):

    # set the path
    fp_exp = os.path.abspath(os.path.dirname(fp_pkg))

    # initialize the list of building layers
    building_layers = []

    # merge the geopackage files separately for each LOD
    for lod in range(1, 5):
        suffix = f"_lod{lod}.gpkg"
        layers = [
            os.path.join(fp_pkg, f) for f in os.listdir(fp_pkg)
            if f.endswith(suffix)
        ]
        if not layers:
            continue
        fp_mer = os.path.join(fp_exp, f"building_lod{lod}.gpkg")
        building_layers.append(fp_mer)
        if os.path.exists(fp_mer):
            continue
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:mergevectorlayers"
        para = {"LAYERS": layers,
                "CRS": QgsCoordinateReferenceSystem("EPSG:4326"),
                "OUTPUT": fp_mer,
                "ADD_SOURCE_FIELDS": False}
        processing.run(tool, para, feedback = feedback)

    # merge the geopackage files for all LODs into a single geopackage
    if not os.path.exists(fp_bld):
        assert len(building_layers) > 0, "No building layers found!"
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:mergevectorlayers"
        para = {"LAYERS": building_layers,
                "CRS": QgsCoordinateReferenceSystem("EPSG:4326"),
                "OUTPUT": fp_bld,
                "ADD_SOURCE_FIELDS": False}
        processing.run(tool, para, feedback = feedback)


# ----------------------------------------------------------------------- #
# get the download URL for the Land Use Status Survey GIS data
def get_luss_url(fp_jsn):
    if not os.path.exists(fp_jsn):
        domain = "https://catalog.data.metro.tokyo.lg.jp"
        target = "t000008d2000000019"
        url = f"{domain}/api/3/action/package_show?id={target}"
        with requests.get(url, timeout = 30) as response:
            response.raise_for_status()
            resource = response.json()["result"]["resources"]
        with open(fp_jsn, "w", encoding = "utf-8") as f:
            json.dump(resource, f, ensure_ascii = False, indent = 4)
    else:
        with open(fp_jsn, "r", encoding = "utf-8") as f:
            resource = json.load(f)
    data = []
    for x in resource:
        name = x["name"]
        area = ("Tama" if "多摩" in name else 
                "Kubu" if "区部" in name else "All")
        eras = re.findall(r"(?:昭和|平成|令和)\s*(?:\d+|元)\s*年", name)
        if not eras:
            raise ValueError(f"No Japanese era found in {name!r}")
        year = "_".join(
            str(japanese_era_to_year(
                re.sub(r"\s+", "", era).replace("元", "1")
            )) for era in eras
        )
        if any(int(y) <= 1995 for y in year.split("_")):
            continue
        data.append((f"{area}_{year}", x["url"]))
    assert len(data) > 0, "No valid data found!"
    return data


# ----------------------------------------------------------------------- #
# convert Japanese era to year
def japanese_era_to_year(s):
    if s.startswith("平成"):
        return int(s.replace("平成", "").replace("年", "")) + 1988
    elif s.startswith("昭和"):
        return int(s.replace("昭和", "").replace("年", "")) + 1925
    elif s.startswith("令和"):
        return int(s.replace("令和", "").replace("年", "")) + 2018
    else:
        return None


# ----------------------------------------------------------------------- #
# unpack the survey archives
def unpack_building_stock(processing, pqt, fp_zip, fp_shp, fp_stk):

    # skip if the output file already exists
    if os.path.exists(fp_stk):
        return
    # extract the building data
    with zipfile.ZipFile(fp_zip, 'r') as zip_ref:
        namelist = []
        for i in zip_ref.namelist():
            if "建物" in i or "bv" in i.lower():
                namelist.append(i)
        for i in namelist:
            fp_dst = os.path.join(fp_shp, os.path.basename(i))
            if not os.path.exists(fp_dst):
                with open(fp_dst, "wb") as f:
                    f.write(zip_ref.read(i))

    # re-project the building data to EPSG:4326
    fp_tmp = fp_stk.replace(".gpkg", "_tmp.gpkg")
    layers = []
    for i in os.listdir(fp_shp):
        if i.endswith(".shp"):
            layers.append(os.path.join(fp_shp, i))
    assert len(layers) > 0, "No valid layers found!"
    feedback = pqt.setup_progress_bar_feedback()
    tool = "native:mergevectorlayers"
    para = {"LAYERS": layers,
            "CRS": QgsCoordinateReferenceSystem("EPSG:4326"),
            "OUTPUT": fp_tmp,
            "ADD_SOURCE_FIELDS": False}
    processing.run(tool, para, feedback = feedback)

    # validate
    layer = QgsVectorLayer(fp_tmp, "temporary", "ogr")
    feedback = pqt.setup_progress_bar_feedback()
    tool = "native:checkvalidity"
    para = {"INPUT_LAYER": layer, "METHOD": 2, "VALID_OUTPUT": fp_stk}
    try:
        processing.run(tool, para, feedback = feedback)
    finally:
        try:
            layer.dataProvider().reloadData()
        finally:
            sip.delete(layer)

    # remove the temporary file
    if os.path.exists(fp_tmp):
        os.remove(fp_tmp)


# ----------------------------------------------------------------------- #
# filter the survey data by building condition
def filter_building_stock(processing, pqt, fp_stk, fp_add):
    # skip if the output file already exists
    if os.path.exists(fp_add):
        return
    # skip if the year is before 2000
    name = Path(fp_stk).resolve().parents[1].stem
    year = int(name.split("_")[-1])
    if year <= 2000:
        return
    # filter out the new construction
    attrs, geoms = [], []
    vlayer = QgsVectorLayer(fp_stk, "temporary", "ogr")
    choice = {
        "BV_9": ["CODE2", "CODE3", "CODE4", "CODE5"],
        "DBVI9": ["TGI2", "TGI3", "TGI4", "TGI5"]
    }
    column, fields = None, None
    for k, v in choice.items():
        if all(x in vlayer.fields().names() for x in [k] + v):
            column = k
            fields = v
            break
    assert column is not None, "No valid column found!"
    assert fields is not None, "No valid fields found!"
    for f in tqdm(vlayer.getFeatures(), total = vlayer.featureCount()):
        attr, geom = f.attributeMap(), f.geometry()
        if attr[column] == 2:  # new construction
            if geom.isNull() or geom.isEmpty():
                continue
            if not geom.isGeosValid():
                continue
            attrs.append({"fid_1": len(attrs) + 1} | {k: f[k] for k in fields})
            geoms.append(geom)
    # check validity
    assert len(attrs) > 0 and len(geoms) > 0, "No features found!"
    # save the filtered data to a new geopackage
    pqt.layer_to_geopackage(
        pqt.create_layer_from_attr_geom(attrs, geoms),
        fp_add, crs = "EPSG:4326"
    )


# ----------------------------------------------------------------------- #
# verify newly added buildings via comparison with previous survey data
def verify_building_increment(processing, pqt, a, b, fp_dld, fp_new):

    # set the path
    fp_add = os.path.join(fp_dld, a, "geopackage", "building_added.gpkg")
    fp_stk = os.path.join(fp_dld, b, "geopackage", "building_stock.gpkg")
    fp_int = os.path.join(fp_dld, a, "geopackage", f"{a}_&_{b}.gpkg")
    assert os.path.exists(fp_add), f"{fp_add} does not exist!"
    assert os.path.exists(fp_stk), f"{fp_stk} does not exist!"
    if os.path.exists(fp_new):
        return

    # define the measurement tool
    qda = QgsDistanceArea()
    qda.setEllipsoid("WGS84")

    # year range
    year_a = int(a.split("_")[-1])
    year_b = int(b.split("_")[-1])
    year = f"{year_b + 1}-{year_a}"

    # intersect
    if not os.path.exists(fp_int):
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:intersection"
        para = {"INPUT": fp_add, "OVERLAY": fp_stk, "OUTPUT": fp_int}
        processing.run(tool, para, feedback = feedback)

    # load the layers
    layer_int = QgsVectorLayer(fp_int, "temporary", "ogr")
    layer_add = QgsVectorLayer(fp_add, "temporary", "ogr")
    layer_stk = QgsVectorLayer(fp_stk, "temporary", "ogr")
    total_int = layer_int.featureCount()
    total_add = layer_add.featureCount()

    # measure the overlapping area
    overlaps = {}
    for f in tqdm(layer_int.getFeatures(), total = total_int):
        fid_1, fid_2 = int(f["fid_1"]), int(f["fid_2"])
        if fid_1 not in overlaps:
            overlaps[fid_1] = {}
        if fid_2 not in overlaps[fid_1]:
            overlaps[fid_1][fid_2] = 0
        overlaps[fid_1][fid_2] += qda.measureArea(f.geometry())
    fid_1_intersected = set(list(overlaps.keys()))

    # compute the Dice coefficient
    features = {}
    for f in tqdm(layer_add.getFeatures(), total = total_add):
        if f.id() not in fid_1_intersected:
            attr, geom = {"year": year, "dice": 0.0}, f.geometry()
            features[f.id()] = {"attr": attr, "geom": geom}
    for fid_1, info in tqdm(overlaps.items()):
        f1 = layer_add.getFeature(fid_1)
        area_add = qda.measureArea(f1.geometry())
        area_int = sum(info.values())
        area_stk = 0
        for fid_2 in info.keys():
            f2 = layer_stk.getFeature(fid_2)
            area_stk += qda.measureArea(f2.geometry())
        dice = 2 * area_int / (area_add + area_stk)
        if dice <= 0.25:
            assert fid_1 not in features, f"{fid_1} already exists!"
            features[fid_1] = {
                "attr": {"year": year, "dice": dice},
                "geom": f1.geometry()
            }

    # save as a new geopackage
    attrs = [v["attr"] for v in features.values()]
    geoms = [v["geom"] for v in features.values()]
    pqt.layer_to_geopackage(
        pqt.create_layer_from_attr_geom(attrs, geoms),
        fp_new, crs = "EPSG:4326"
    )


# ----------------------------------------------------------------------- #
# merge the layers by priority
def merge_by_priority(processing, pqt, dataset, fp_dld, fp_out):
    # skip if the output file already exists
    if os.path.exists(fp_out):
        return
    # initialize the attributes and geometries
    attrs, geoms = [], []
    # create a spatial index to store the geometries
    index = QgsSpatialIndex()
    # iterate through the datasets in order of priority
    for d in tqdm(dataset):
        fp = os.path.join(fp_dld, d, "new_construction.gpkg")
        layer = QgsVectorLayer(fp, "temporary", "ogr")
        if not layer.isValid():
            raise ValueError(f"Invalid layer: {fp}")
        for f in tqdm(layer.getFeatures(), total = layer.featureCount(),
                      leave = False):
            geom = f.geometry()
            if geom.isNull() or geom.isEmpty():
                continue
            # keep touching buildings, but discard any area overlap.
            if any(geom.intersection(geoms[i]).area() > 0
                   for i in index.intersects(geom.boundingBox())):
                continue
            feature = QgsFeature()
            feature.setId(len(geoms))
            feature.setGeometry(geom)
            index.addFeature(feature)
            attrs.append(f.attributeMap())
            geoms.append(geom)
    if not attrs:
        raise ValueError("No features found!")
    # get the centroid of each geometry and save as a new geopackage
    pqt.layer_to_geopackage(
        pqt.create_layer_from_attr_geom(
            attrs, [g.centroid() for g in geoms], wkb = "Point"
        ),
        fp_out, crs = "EPSG:4326"
    )


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Tokyo",
                        help = "city name")
    parser.add_argument("--spacing", type = int, default = 1000,
                        help = "H/V spacing of each cell in meters")
    parser.add_argument("--threshold", type = int, default = 20,
                        help = "threshold for location matching (m)")
    parser.add_argument("--num_workers", type = int, default = 4,
                        help = "number of workers for parallel processing")
    
    # parse the arguments and return
    args = parser.parse_args()
    return args


# ----------------------------------------------------------------------- #
# main function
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
        if args.city in ["Tokyo"]:
            download_building_footprints(config, args, processing, pqt)
            download_building_attributes(config, args, processing, pqt)
            match_coordinates(config, args, processing, pqt)
            align_format(config, args, processing, pqt)
        else:
            print(f"{args.city} is not supported.")
    finally:
        shutdown_qgis(qgis_app)
