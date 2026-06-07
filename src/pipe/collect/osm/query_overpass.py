# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script downloads the OpenStreetMap data using the Overpass API
based on specific queries.
"""

import os
import configparser
import argparse
import datetime
import requests
import xmltodict
import json
import time

from qgis.core import *
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm


# ----------------------------------------------------------------------- #
# proxy crawler
class proxy_crawler(object):
    
    # initialization
    def __init__(self, config, args):

        # set the path
        fp_dir = os.path.join(config.get("path", "res"), "private")
        fp_jsn = os.path.join(fp_dir, "proxy.json")
        # add the attributes
        self.time_stamp = config.get("info", "geofabrik_freeze")
        # set proxies
        with open(fp_jsn, "r") as f:
            info = json.load(f)
        tunnel = info["tunnel"]
        username = info["username"]
        password = info["password"]
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                          'AppleWebKit/537.36 (KHTML, like Gecko) '
                          'Chrome/125.0.0.0 Safari/537.36'
        }
        self.proxies = {
            "http":  "http://%(user)s:%(pwd)s@%(proxy)s/" % {
                "user": username, "pwd": password, "proxy": tunnel
            },
            "https": "http://%(user)s:%(pwd)s@%(proxy)s/" % {
                "user": username, "pwd": password, "proxy": tunnel
            }
        }
    
    # get the data from the url with retry mechanism
    def get(self, url, use_proxies = True, check_status = True):
        headers = self.headers
        proxies = self.proxies if use_proxies else None
        counter = 1  # retry times
        while True:
            try:
                ret = requests.get(
                    url, headers = headers, proxies = proxies, timeout = 30
                )
                if check_status == True:
                    if ret.status_code == 200:
                        if "runtime error" not in ret.text:
                            return ret
                    counter += 1
                    if counter % 10 == 0:
                        print("Retrying... ({} times)".format(counter))
                else:
                    return ret
            except:
                time.sleep(1)


# ----------------------------------------------------------------------- #
# main function
def query_overpass(config, args):

    # get the argument
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dmp = os.path.join(fp_dir, "collection", "osm", "overpass")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # set the proxy crawler
    crawler = proxy_crawler(config, args)

    # run the crawler
    tasks = [
        "building", "land_use", "area_of_interest", "point_of_interest",
        "place_of_worship", "traffic", "transport"
    ]
    for task in tasks:
        print(f"Downloading the {task} data using Overpass API...")
        process_specific_task(config, args, crawler, task)


# ----------------------------------------------------------------------- #
# crawl the data using Overpass API for a specific task
def process_specific_task(config, args, crawler, task):

    # get the argument
    city = args.city
    num_workers = args.num_workers
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_col = os.path.join(fp_dir, "collection")
    fp_bnd = os.path.join(fp_col, "boundary", f"{city}.geojson")
    fp_src = os.path.join(fp_col, "osm", "geofabrik", f"{task}.gpkg")
    fp_dmp = os.path.join(fp_col, "osm", "overpass", f"{task}")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # get the city boundary
    layer = QgsVectorLayer(fp_bnd, "temporary", "ogr")
    bound = {
        "x_min": layer.extent().xMinimum(),
        "x_max": layer.extent().xMaximum(),
        "y_min": layer.extent().yMinimum(),
        "y_max": layer.extent().yMaximum(),
    }
    
    # load the vector layer
    layer = QgsVectorLayer(fp_src, "temporary", "ogr")
    # determine the osm type
    query = []
    match layer.wkbType():
        case QgsWkbTypes.MultiPolygon:
            for f in layer.getFeatures():
                geom = f.geometry().asMultiPolygon()
                if len(geom) == 1 and len(geom[0]) == 1:
                    query.append(f"w{f["osm_id"]}")
                else:
                    query.append(f"r{f["osm_id"]}")
        case QgsWkbTypes.Point:
            for f in layer.getFeatures():
                query.append(f"n{f["osm_id"]}")
        case _:
            raise ValueError("Error!")

    # partition the index into groups
    group_info, group_size = {}, 100
    for i in range(0, len(query), group_size):
        group_name = "Group-" + str(i // group_size)
        group_info[group_name] = query[i:i + group_size]
    # determine the groups that need to be downloaded
    group_todo = {}
    for key, full_ids in group_info.items():
        fp_grp = os.path.join(fp_dmp, key + ".json")
        if not os.path.exists(fp_grp):
            group_todo[key] = full_ids
    
    # if no data needs to be downloaded, return
    if len(group_todo) == 0:
        print("Overpass data have already been collected.")
        return
    
    # download the data from Overpass API
    if num_workers <= 1:
        for key, full_ids in tqdm(group_todo.items()):
            fp_grp = os.path.join(fp_dmp, key + ".json")
            result = api_query(crawler, bound, full_ids)
            with open(fp_grp, "w") as f:
                json.dump(result, f, indent = 4)
    else:
        with ThreadPoolExecutor(max_workers = num_workers) as e:
            total = len(group_todo)
            future_to_key = {
                e.submit(api_query, crawler, bound, full_ids): k 
                for k, full_ids in group_todo.items()
            }
            for future in tqdm(as_completed(future_to_key), total = total):
                key = future_to_key[future]
                fp_grp = os.path.join(fp_dmp, key + ".json")
                result = future.result()
                with open(fp_grp, "w") as f:
                    json.dump(result, f, indent = 4)


# ----------------------------------------------------------------------- #
# query the data using Overpass API with specific osm ids and types
def api_query(crawler, bound, full_ids):
    
    url = create_query_url(full_ids)
    ret = crawler.get(url, use_proxies = True)
    content = json.loads(ret.text)
    # get the data
    result = {}
    for full_id in full_ids:
        try:
            pick = get_current_data(full_id, crawler, content)
        except:
            pick = get_history_data(full_id, crawler)
        result[full_id] = pick
    # return
    return result


# ----------------------------------------------------------------------- #
# get the current data from the query result
def get_current_data(full_id, crawler, content):
    # try to find the data in the current query result
    for x in content["elements"]:
        if str(x["id"]) == full_id[1:]:
            if "tags" in x.keys():
                return x
    # try different types if not found
    if full_id[0] == "w":  # set the type to "relation" and re-try
        url = "https://www.openstreetmap.org/api/0.6"
        url = url + "/relation/{}".format(full_id[1:])
        ret = crawler.get(url, use_proxies = False, check_status = False)
        if ret.status_code == 200:
            xml = xmltodict.parse(ret.text)
            res = xml["osm"]["relation"]
            tag = res["tag"]
            tag = tag if type(tag) == list else [tag]
            mem = res["member"]
            mem = mem if type(mem) == list else [mem]
            return {
                "type": "relation", 
                "id": full_id[1:], 
                "members": [x["@ref"] for x in mem],
                "tags": {x["@k"]: x["@v"] for x in tag},
            }
    if full_id[0] == "r":  # set the type to "way" and re-try
        url = "https://www.openstreetmap.org/api/0.6"
        url = url + "/way/{}".format(full_id[1:])
        ret = crawler.get(url, use_proxies = False, check_status = False)
        if ret.status_code == 200:
            xml = xmltodict.parse(ret.text)
            res = xml["osm"]["way"]
            tag = res["tag"]
            tag = tag if type(tag) == list else [tag]
            mem = res["nd"]
            mem = mem if type(mem) == list else [mem]
            return {
                "type": "way", 
                "id": full_id[1:], 
                "nodes": [x["@ref"] for x in mem],
                "tags": {x["@k"]: x["@v"] for x in tag},
            }

    # if not found, raise error
    raise ValueError("Invalid ID: {}".format(full_id))


# ----------------------------------------------------------------------- #
# get the history data from the OSM historical database
def get_history_data(full_id, crawler):
    
    mapper = {"n": ["node"], 
              "w": ["way", "relation"], 
              "r": ["relation", "way"]}
    for osm_type in mapper.get(full_id[0]):
        base_url = "https://www.openstreetmap.org/api/0.6"
        url = base_url + "/{}/{}/history".format(osm_type, full_id[1:])
        ret = crawler.get(url, use_proxies = False, check_status = False)
        if not ret.status_code == 200:
            continue
        xml = xmltodict.parse(ret.text)
        elm = xml["osm"][osm_type]
        elm = [elm] if type(elm) is not list else elm
        if len(elm) == 1:
            continue  # no history data
        for ver in reversed(elm[:-1]):
            t_0 = crawler.time_stamp
            t_0 = datetime.datetime.strptime(t_0, "%Y-%m-%dT%H:%M:%SZ")
            t_1 = ver["@timestamp"]
            t_1 = datetime.datetime.strptime(t_1, "%Y-%m-%dT%H:%M:%SZ")
            if not t_0 >= t_1 or "tag" not in ver.keys():
                continue
            tag = ver["tag"]
            tag = tag if type(tag) == list else [tag]
            match osm_type:
                case "node":
                    osm_data = {
                        "type": osm_type, 
                        "id": full_id[1:], 
                        "lat": ver["@lat"],
                        "lon": ver["@lon"],
                        "tags": {x["@k"]: x["@v"] for x in tag},
                    }
                    return osm_data
                case "way":
                    sub = ver["nd"]
                    sub = sub if type(sub) == list else [sub]
                    osm_data = {
                        "type": osm_type, 
                        "id": full_id[1:], 
                        "nodes": [int(x["@ref"]) for x in sub],
                        "tags": {x["@k"]: x["@v"] for x in tag},
                    }
                    return osm_data
                case "relation":
                    sub = ver["member"]
                    sub = sub if type(sub) == list else [sub]
                    osm_data = {
                        "type": osm_type, 
                        "id": full_id[1:], 
                        "members": [x["@ref"] for x in sub],
                        "tags": {x["@k"]: x["@v"] for x in tag},
                    }
                    return osm_data
    # if not found, raise error
    raise ValueError("Invalid ID: {}".format(full_id))


# ----------------------------------------------------------------------- #
# create the url for Overpass API query
def create_query_url(full_ids):
    mapper = {"n": "node", "w": "way", "r": "relation"}
    xml = "<osm-script output='json'>"
    for full_id in full_ids:
        xml = xml + '<id-query ref="{}" '.format(full_id[1:])
        xml = xml + 'type="{}"/>'.format(mapper.get(full_id[0]))
        xml = xml + '<print/>'
    xml = xml + "</osm-script>"
    url = "https://overpass-api.de/api/interpreter?data=" + xml
    return url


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
    query_overpass(config, args)

    # remove the provider and layer registries from memory
    qgis_app.exitQgis()