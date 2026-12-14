# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script collects the auxiliary building data for Singapore, Singapore:
- HDB (Housing & Development Board) dataset
"""

import os
import configparser
import argparse
import requests
import subprocess
import threading
import shutil
import time
import json
import math

from qgis.core import *
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from util_download import tqdm_downloader
from util_format import align_format


# ----------------------------------------------------------------------- #
# download building footprint data
def download_building_footprints(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_dld = os.path.join(config.get("path", ".tmp"), "download",
                          "municipality", city, "HDB Existing Building")
    fp_dmp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "auxiliary", city, "inputs")
    fp_raw = os.path.join(fp_dld, "building_footprints.geojson")
    fp_out = os.path.join(fp_dmp, "building_footprints.gpkg")
    if os.path.exists(fp_out):
        return
    for f in [fp_dld, fp_dmp]:
        os.makedirs(f, exist_ok = True)

    # download the raw data if it does not exist
    if not os.path.exists(fp_raw):
        domain = "https://api-open.data.gov.sg"
        target = "d_16b157c52ed637edd6ba1232e026258d"
        url = f"{domain}/v1/public/api/datasets/{target}/poll-download"
        with requests.get(url, timeout = (10, 60)) as response:
            response.raise_for_status()
            payload = response.json()
        download_url = payload.get("data", {}).get("url")
        if not download_url:
            raise RuntimeError(
                f"No download URL returned for HDB dataset {target}: "
                f"{payload}"
            )
        fp_part = fp_raw + ".part"
        try:
            tqdm_downloader(download_url, fp_part)
            os.replace(fp_part, fp_raw)
        finally:
            if os.path.exists(fp_part):
                os.remove(fp_part)

    cmd = ["ogr2ogr", "-progress", "-f", "GPKG", "-t_srs", "EPSG:4326",
           fp_out, fp_raw]
    subprocess.run(cmd, check = True)


# ----------------------------------------------------------------------- #
# download building attributes data
def download_building_attributes(config, args, processing, pqt):

    # get the argument
    city = args.city
    num_workers = args.num_workers
    # set the path
    fp_dld = os.path.join(config.get("path", ".tmp"), "download",
                          "municipality", city, "HDB Property Information")
    fp_key = os.path.join(config.get("path", "res"), "private", 
                          "portal.json")
    fp_dmp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "auxiliary", city, "inputs")
    fp_raw = os.path.join(fp_dld, "building_attributes.csv")
    fp_tmp = os.path.join(fp_dld, "building_attributes_coordinates.jsonl")
    fp_out = os.path.join(fp_dmp, "building_attributes.gpkg")
    if os.path.exists(fp_out):
        return
    for f in [fp_dld, fp_dmp]:
        os.makedirs(f, exist_ok = True)

    # download the raw data if it does not exist
    if not os.path.exists(fp_raw):
        print("Downloading HDB property information...")
        get_original_tabular_data(fp_raw)

    # geocode the addresses and georeference the attributes
    if not os.path.exists(fp_out):
        print("Geocoding HDB addresses...")
        geocode_addresses(fp_raw, fp_key, fp_tmp, num_workers)
        print("Georeferencing HDB attributes...")
        georeference_attributes(fp_raw, fp_tmp, fp_out, pqt)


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
    fp_pts = os.path.join(fp_wsp, "inputs", "building_attributes.gpkg")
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
        ut_keys = [
            "residential", "commercial", "market_hawker", 
            "miscellaneous", "multistorey_carpark", "precinct_pavilion"
        ]
        layer_ext = QgsVectorLayer(fp_ext, "temporary", "ogr")
        layer_pts = QgsVectorLayer(fp_pts, "temporary", "ogr")
        layer_ctr = QgsVectorLayer(fp_ctr, "temporary", "ogr")
        index_pts = QgsSpatialIndex(layer_pts.getFeatures())
        count_ctr = layer_ctr.featureCount()
        attrs, geoms = [], []
        for f_ctr in tqdm(layer_ctr.getFeatures(), total = count_ctr):
            attr_ctr, geom_ctr = f_ctr.attributeMap(), f_ctr.geometry()
            temp = {"type": "", "year": "", "height": ""}
            # nearest neighbor search for records
            pt_bld = geom_ctr.asPoint()
            neighbors = index_pts.nearestNeighbor(pt_bld, 1)
            if neighbors != []:
                f_pts = layer_pts.getFeature(neighbors[0])
                attr_pts, geom_pts = f_pts.attributeMap(), f_pts.geometry()
                pt_ref = geom_pts.asPoint()
                if qda.measureLine(pt_bld, pt_ref) <= threshold:
                    if any(attr_pts[k] == "Y" for k in ut_keys):
                        v = [k for k in ut_keys if attr_pts[k] == "Y"]
                        temp["type"] = ", ".join(v)
                    if 1000 <= int(attr_pts["year_completed"]) <= 2030:
                        v = str(int(attr_pts["year_completed"]))
                        temp["year"] = v
                    if int(attr_pts["max_floor_lvl"]) > 0:
                        v = round(float(attr_pts["max_floor_lvl"]) * 3, 1)
                        temp["height"] = v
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
# share OneMap authentication across geocoding workers
class OneMapToken:

    def __init__(self, email, password):
        if not isinstance(email, str) or not email.strip() or \
                not isinstance(password, str) or not password:
            raise ValueError("OneMap email and password must be non-empty strings.")
        self.email = email.strip()
        self.password = password
        self.access_token = None
        self.expiry_timestamp = 0
        self.lock = threading.Lock()

    def get_token(self, rejected_token = None):
        with self.lock:
            if (self.access_token is None or
                    time.time() >= self.expiry_timestamp - 60 or
                    self.access_token == rejected_token):
                with requests.post(
                    "https://www.onemap.gov.sg/api/auth/post/getToken",
                    json = {"email": self.email, "password": self.password},
                    timeout = (10, 60)
                ) as response:
                    response.raise_for_status()
                    try:
                        payload = response.json()
                        token = payload["access_token"]
                        expiry = float(payload["expiry_timestamp"])
                    except (KeyError, TypeError, ValueError) as exc:
                        raise RuntimeError(
                            "OneMap authentication returned invalid token data."
                        ) from exc
                if (not isinstance(token, str) or not token.strip() or
                        not math.isfinite(expiry) or expiry <= time.time()):
                    raise RuntimeError(
                        "OneMap authentication returned an empty or expired token."
                    )
                self.access_token = token
                self.expiry_timestamp = expiry
            return self.access_token


# ----------------------------------------------------------------------- #
# download an HDB CSV export through data.gov.sg
def get_original_tabular_data(fp_raw):

    # create the download URL for the HDB dataset
    domain = "https://api-open.data.gov.sg"
    target = "d_17f5382f26140b1fdae0ba2ef6239d2f"
    url_base = f"{domain}/v1/public/api/datasets/{target}"
    url_init = f"{url_base}/initiate-download"
    url_poll = f"{url_base}/poll-download"

    # initiate download for HDB dataset
    with requests.get(url_init, timeout = (10, 60)) as response:
        response.raise_for_status()
        payload = response.json()
    if payload.get("code") != 0:
        raise RuntimeError(
            f"Failed to initiate download for HDB dataset: {payload}"
        )

    # the export is normally already cached, but poll while data.gov.sg
    # prepares it when necessary.
    for attempt in range(5):
        with requests.get(url_poll, timeout = (10, 60)) as response:
            response.raise_for_status()
            poll_payload = response.json()
        poll_data = poll_payload.get("data", {})
        status = poll_data.get("status")
        download_url = poll_data.get("url")
        if status == "DOWNLOAD_SUCCESS" and download_url:
            break
        if poll_payload.get("code") != 0 or status == "DOWNLOAD_FAILED":
            raise RuntimeError(
                f"Failed to prepare HDB dataset: {poll_payload}"
            )
        if attempt < 4:
            time.sleep(15)
    else:
        raise TimeoutError(
            f"Timed out waiting for HDB dataset: {poll_payload}"
        )

    fp_part = fp_raw + ".part"
    try:
        tqdm_downloader(download_url, fp_part)
        os.replace(fp_part, fp_raw)
    finally:
        if os.path.exists(fp_part):
            os.remove(fp_part)


# ----------------------------------------------------------------------- #
# read caches, tolerating incomplete records from interrupted runs
def read_cached_coordinates(fp_tmp):

    coordinate_cache = {}
    needs_separator = False
    if os.path.exists(fp_tmp):
        with open(fp_tmp, "r", encoding = "utf-8") as f:
            for line in f:
                needs_separator = not line.endswith("\n")
                try:
                    item = json.loads(line)
                    address = (item["blk_no"], item["street"])
                    coordinate_cache[address] = (
                        float(item["longitude"]), float(item["latitude"])
                    )
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    continue

    return coordinate_cache, needs_separator


# ----------------------------------------------------------------------- #
# geocode unique HDB addresses with a resumable coordinate cache
def geocode_addresses(fp_raw, fp_key, fp_tmp, num_workers):

    df = pd.read_csv(fp_raw, dtype = str, keep_default_na = False,
                     encoding = "utf-8-sig")
    addresses = list(zip(
        df["blk_no"].str.strip(), df["street"].str.strip()
    ))
    coordinate_cache, needs_separator = read_cached_coordinates(fp_tmp)

    pending = [
        address for address in dict.fromkeys(addresses)
        if address not in coordinate_cache
    ]
    failures = []
    if pending:
        with open(fp_key, "r", encoding = "utf-8") as f:
            credentials = json.load(f)["onemap"]
        token_provider = OneMapToken(
            credentials["email"], credentials["password"]
        )
        token_provider.get_token()

        with open(fp_tmp, "a", encoding = "utf-8") as cache_file, tqdm(
                total = len(pending), desc = "OneMap geocoding") as bar:
            if needs_separator:
                cache_file.write("\n")

            def save_coordinate(address, coordinate):
                coordinate_cache[address] = coordinate
                cache_file.write(json.dumps({
                    "blk_no": address[0],
                    "street": address[1],
                    "longitude": coordinate[0],
                    "latitude": coordinate[1]
                }, ensure_ascii = False) + "\n")
                cache_file.flush()

            # Validate the token before submitting the remaining requests.
            first_address = pending[0]
            with requests.Session() as session:
                try:
                    coordinate = geocode_onemap_address(
                        session, *first_address, token_provider = token_provider
                    )
                except LookupError as exc:
                    failures.append((first_address, exc))
                else:
                    save_coordinate(first_address, coordinate)
                bar.update()

            remaining = pending[1:]
            if remaining:
                worker_state = threading.local()

                def query_address(address):
                    if not hasattr(worker_state, "session"):
                        worker_state.session = requests.Session()
                    return geocode_onemap_address(
                        worker_state.session, *address,
                        token_provider = token_provider
                    )

                executor = ThreadPoolExecutor(
                    max_workers = max(num_workers, 1)
                )
                try:
                    futures = {
                        executor.submit(query_address, address): address
                        for address in remaining
                    }
                    for future in as_completed(futures):
                        address = futures[future]
                        try:
                            coordinate = future.result()
                        except (LookupError, RuntimeError,
                                requests.RequestException) as exc:
                            failures.append((address, exc))
                        else:
                            save_coordinate(address, coordinate)
                        bar.update()
                finally:
                    executor.shutdown(cancel_futures = True)

    if failures:
        examples = "; ".join(
            f"{' '.join(address)!r}: {error}"
            for address, error in failures[:10]
        )
        raise RuntimeError(
            f"OneMap could not geocode {len(failures)} unique HDB "
            f"addresses. Completed coordinates remain in {fp_tmp}. "
            f"Examples: {examples}"
        )
    # Ensure the stage produces a cache even when the source is empty.
    with open(fp_tmp, "a", encoding = "utf-8"):
        pass


# ----------------------------------------------------------------------- #
# write and validate the HDB point layer before replacing the final output
def georeference_attributes(fp_raw, fp_tmp, fp_out, pqt):

    if os.path.exists(fp_out):
        return
    df = pd.read_csv(fp_raw, dtype = str, keep_default_na = False,
                     encoding = "utf-8-sig")
    addresses = list(zip(
        df["blk_no"].str.strip(), df["street"].str.strip()
    ))
    coordinate_cache, _ = read_cached_coordinates(fp_tmp)
    missing = set(addresses) - coordinate_cache.keys()
    if missing:
        raise RuntimeError(
            f"HDB coordinate cache {fp_tmp} is missing {len(missing)} "
            "unique addresses. Run geocode_addresses first."
        )

    geoms = [
        QgsGeometry.fromPointXY(QgsPointXY(*coordinate_cache[address]))
        for address in addresses
    ]

    fp_part = fp_out + ".part.gpkg"
    if os.path.exists(fp_part):
        os.remove(fp_part)
    try:
        layer = pqt.create_layer_from_attr_geom(
            df.to_dict("records"), geoms, wkb = "Point", crs = "EPSG:4326"
        )
        layer.setName("building_attributes")
        pqt.layer_to_geopackage(layer, fp_part, crs = "EPSG:4326")
        output_layer = QgsVectorLayer(fp_part, "building_attributes", "ogr")
        if (not output_layer.isValid() or
                output_layer.featureCount() != df.shape[0]):
            raise RuntimeError(
                "The generated HDB GeoPackage failed validation: "
                f"expected {df.shape[0]} features."
            )
        del output_layer
        os.replace(fp_part, fp_out)
    finally:
        if os.path.exists(fp_part):
            os.remove(fp_part)


# ----------------------------------------------------------------------- #
# get the WGS84 coordinate of an HDB address from OneMap
def geocode_onemap_address(session, blk_no, street, max_attempts = 5,
                           token_provider = None):
    """Return the ``(longitude, latitude)`` of an HDB address."""

    blk_no = str(blk_no).strip()
    street = str(street).strip()
    search_value = " ".join(x for x in [blk_no, street] if x)
    if not blk_no or not street:
        raise LookupError(f"Incomplete HDB address: {search_value!r}")

    params = {
        "searchVal": search_value,
        "returnGeom": "Y",
        "getAddrDetails": "Y",
        "pageNum": 1
    }
    for attempt in range(max_attempts):
        if token_provider is not None:
            access_token = token_provider.get_token()
            session.headers.update({"Authorization": access_token})
        try:
            response = session.get(
                "https://www.onemap.gov.sg/api/common/elastic/search",
                params = params, timeout = (10, 60)
            )
            if response.status_code == 401 and token_provider is not None:
                response.close()
                session.headers.update({
                    "Authorization": token_provider.get_token(
                        rejected_token = access_token
                    )
                })
                response = session.get(
                    "https://www.onemap.gov.sg/api/common/elastic/search",
                    params = params, timeout = (10, 60)
                )
        except requests.RequestException as exc:
            if attempt == max_attempts - 1:
                raise RuntimeError(
                    f"OneMap request failed for {search_value!r}."
                ) from exc
            time.sleep(2 ** attempt)
            continue

        # Rate limiting and transient server failures are safe to retry.
        if response.status_code == 429 or response.status_code >= 500:
            if attempt == max_attempts - 1:
                response.raise_for_status()
            retry_after = response.headers.get("Retry-After", "")
            try:
                delay = max(float(retry_after), 0)
            except (TypeError, ValueError):
                delay = 2 ** attempt
            time.sleep(min(delay, 60))
            continue

        response.raise_for_status()
        try:
            payload = response.json()
        except requests.exceptions.JSONDecodeError as exc:
            raise RuntimeError(
                f"OneMap returned invalid JSON for {search_value!r}."
            ) from exc
        if payload.get("error"):
            raise RuntimeError(
                f"OneMap rejected {search_value!r}: {payload['error']}"
            )
        break

    results = payload.get("results", [])
    if not results:
        raise LookupError(f"No OneMap result for {search_value!r}")

    # The full address is used as the search term. If several candidates are
    # returned, prefer the candidate whose block number also matches.
    blk_key = blk_no.casefold()
    result = next(
        (item for item in results
         if str(item.get("BLK_NO", "")).strip().casefold() == blk_key),
        results[0]
    )
    try:
        longitude = float(result["LONGITUDE"])
        latitude = float(result["LATITUDE"])
    except (KeyError, TypeError, ValueError) as exc:
        raise LookupError(
            f"OneMap result has no valid coordinate for {search_value!r}"
        ) from exc
    if not math.isfinite(longitude) or not math.isfinite(latitude):
        raise LookupError(
            f"OneMap result has no finite coordinate for {search_value!r}"
        )
    return longitude, latitude


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Singapore",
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
        if args.city in ["Singapore"]:
            download_building_footprints(config, args, processing, pqt)
            download_building_attributes(config, args, processing, pqt)
            match_coordinates(config, args, processing, pqt)
            align_format(config, args, processing, pqt)
        else:
            print(f"{args.city} is not supported.")
    finally:
        shutdown_qgis(qgis_app)
