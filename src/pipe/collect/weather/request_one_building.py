# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script downloads the weather data from the Climate.OneBuilding.Org
repository.
"""

import os
import configparser
import argparse
import requests
import shutil
import json
import csv
import numpy as np

from qgis.core import *
from zipfile import ZipFile, BadZipFile
from datetime import datetime
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed


# ----------------------------------------------------------------------- #
# main function
def request_one_building(config, args, processing, pqt):

    # get info
    city = args.city
    num_workers = args.num_workers
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "collection", "weather", city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_csv = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_bnd = os.path.join(fp_dir, "collection", "boundary", f"{city}.geojson")
    fp_web = os.path.join(fp_dir, "collection", "osm", "website")
    fp_dmp = os.path.join(fp_dir, "collection", "weather")
    fp_ext = os.path.join(fp_dmp, "one_building")
    fp_out = os.path.join(fp_dmp, f"{city}.epw")
    for f in [fp_tmp, fp_ext]:
        if not os.path.exists(f):
            os.makedirs(f)

    # determine the maximum number of workers
    assert num_workers >= 0, "Number of workers must be non-negative."
    cpu_count = os.cpu_count() or 1
    if num_workers == 0:
        max_workers = 2 ** max(int(np.log2(cpu_count / 2)), 0)
    if num_workers >= 1:
        max_workers = min(max(cpu_count - 1, 1), num_workers)
    
    # read the city info
    df_csv = pd.read_csv(fp_csv)
    df_row = df_csv[df_csv["city_ascii"] == city]
    if len(df_row) != 1:
        raise ValueError(f"Expected one city record for {city} in {fp_csv}.")
    df_row = df_row.iloc[0]

    # load the boundary and CBDs
    city_bnd = get_city_bnd(fp_bnd)
    city_ctr = get_city_ctr(fp_web)
    # download the weather data for stations inside the city
    links, stations = get_weather_links(df_row), []
    with ThreadPoolExecutor(max_workers = max_workers) as executor:
        futures = [
            executor.submit(download_weather_data, url, fp_tmp, fp_ext,
                            QgsGeometry(city_bnd))
            for url in links
        ]
        for future in tqdm(as_completed(futures), total = len(futures)):
            stations += future.result()
    if len(stations) == 0:
        raise ValueError(f"No weather stations found in {city}.")
    
    # select and copy the weather file
    fp_epw, _ = select_weather_station(stations, city_ctr)
    shutil.copyfile(fp_epw, fp_out + ".part")
    os.replace(fp_out + ".part", fp_out)


# ----------------------------------------------------------------------- #
# load the city boundary in WGS84
def get_city_bnd(fp_bnd):

    layer = QgsVectorLayer(fp_bnd, "boundary", "ogr")
    if not layer.isValid() or not layer.crs().isValid():
        raise ValueError(f"Failed to load city boundary: {fp_bnd}.")
    if layer.geometryType() != QgsWkbTypes.PolygonGeometry:
        raise ValueError(f"City boundary must contain polygons: {fp_bnd}.")
    tr = QgsCoordinateTransform(
        layer.crs(), QgsCoordinateReferenceSystem("EPSG:4326"),
        QgsProject.instance()
    )
    geoms = []
    for f in layer.getFeatures():
        geom = f.geometry()
        geom.transform(tr)
        geoms.append(geom)
    boundary = QgsGeometry.unaryUnion(geoms)
    if boundary.isEmpty() or not boundary.isGeosValid():
        raise ValueError(f"Empty or invalid city boundary: {fp_bnd}.")
    return boundary


# ----------------------------------------------------------------------- #
# calculate the center coordinates for each CBD
def get_city_ctr(fp_web):

    # read the CBD coordinates
    centers = []
    filenames = sorted([f for f in os.listdir(fp_web) if f.endswith(".json")])
    for filename in filenames:
        fp_json = os.path.join(fp_web, filename)
        with open(fp_json, "r", encoding = "utf-8") as f:
            coords = get_coordinates(json.load(f))
        if len(coords) == 0:
            raise ValueError(f"No CBD coordinates found in {fp_json}.")
        x = sum(c[0] for c in coords) / len(coords)
        y = sum(c[1] for c in coords) / len(coords)
        centers.append(QgsPointXY(x, y))
    if len(centers) == 0:
        raise ValueError(f"No CBD data found in {fp_web}.")
    return centers


# ----------------------------------------------------------------------- #
# get the weather links for the latest available 15-year period
def get_weather_links(df_row):

    # get the links from the country index
    city = df_row["city_ascii"]
    path = "WMO_" + df_row["weather"].strip("/")
    url_base = "https://climate.onebuilding.org/"
    url_dir = urljoin(url_base, path + "/")
    url_index = urljoin(url_base, "/".join(path.split("/")[:2]) + "/index.html")
    with requests.get(url_index, timeout = 120) as resp:
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        urls = sorted({urljoin(resp.url, a["href"])
                       for a in soup.find_all("a", href = True)})
    urls = [url for url in urls if url.startswith(url_dir)]

    # select a single 15-year period for all stations
    year = datetime.now().year
    for end_year in [year - 1, year - 2]:
        period = f"{end_year - 14}-{end_year}"
        links = [url for url in urls
                 if urlparse(url).path.endswith(f"_TMYx.{period}.zip")]
        if len(links) > 0:
            break
    if len(links) == 0:
        raise ValueError(
            f"No 15-year TMYx weather data for {city}: "
            f"{year - 15}-{year - 1} or {year - 16}-{year - 2}."
        )
    return links


# ----------------------------------------------------------------------- #
# download the archives and extract only EPW files inside the city
def download_weather_data(url, fp_tmp, fp_ext, boundary):

    stations = []
    filename = os.path.basename(urlparse(url).path)
    fp_zip = os.path.join(fp_tmp, filename)
    if not os.path.exists(fp_zip):
        fp_part = fp_zip + ".part"
        with requests.get(url, stream = True, timeout = 120) as resp:
            resp.raise_for_status()
            with open(fp_part, "wb") as f:
                for chunk in resp.iter_content(chunk_size = 8192):
                    f.write(chunk)
        os.replace(fp_part, fp_zip)
    try:
        with ZipFile(fp_zip, "r") as zf:
            files = [n for n in zf.namelist()
                        if n.lower().endswith(".epw")]
            if len(files) == 0:
                raise ValueError(f"No EPW file found in {fp_zip}.")
            inside = {}
            for name in files:
                with zf.open(name) as f:
                    line = f.readline().decode("utf-8-sig")
                point = get_epw_coordinates(line, name)
                if boundary.contains(point):
                    inside[name] = point
            for name, point in inside.items():
                fp = zf.extract(name, fp_ext)
                stations.append((fp, point))
    except BadZipFile as e:
        raise ValueError(f"Invalid weather archive: {fp_zip}.") from e
    return stations


# ----------------------------------------------------------------------- #
# read the station coordinates from the EPW LOCATION header
def get_epw_coordinates(line, filename):

    row = next(csv.reader([line]))
    try:
        if row[0] != "LOCATION":
            raise ValueError("Missing LOCATION header.")
        x, y = float(row[7]), float(row[6])
        if not (-180 <= x <= 180 and -90 <= y <= 90):
            raise ValueError("Coordinates out of range.")
    except (IndexError, ValueError) as e:
        raise ValueError(f"Invalid EPW coordinates in {filename}.") from e
    return QgsPointXY(x, y)


# ----------------------------------------------------------------------- #
# select the station with the smallest mean distance to all CBDs
def select_weather_station(stations, centers):

    qda = QgsDistanceArea()
    qda.setSourceCrs(QgsCoordinateReferenceSystem("EPSG:4326"),
                     QgsProject.instance().transformContext())
    qda.setEllipsoid("WGS84")
    best_distance = float("inf")
    for fp, point in sorted(stations, key = lambda s: os.path.basename(s[0])):
        distance = sum(qda.measureLine(point, c) for c in centers) / len(centers)
        if distance < best_distance:
            best_distance = distance
            fp_epw = fp
    return fp_epw, best_distance


# ----------------------------------------------------------------------- #
# extract the coordinates from OSM node, way and relation data
def get_coordinates(data):

    if isinstance(data, dict):
        if "@lon" in data or "@lat" in data:
            try:
                x, y = float(data["@lon"]), float(data["@lat"])
                if not (-180 <= x <= 180 and -90 <= y <= 90):
                    raise ValueError("Coordinates out of range.")
            except (KeyError, TypeError, ValueError) as e:
                raise ValueError("Invalid CBD coordinates.") from e
            return [(x, y)]
        values = data.values()
    elif isinstance(data, list):
        values = data
    else:
        return []
    coords = []
    for value in values:
        coords.extend(get_coordinates(value))
    return coords


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--num_workers", type = int, default = 8,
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
        request_one_building(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
