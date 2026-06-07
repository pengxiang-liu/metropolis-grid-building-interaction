# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script downloads the OpenStreetMap data using the main API for 
position information.
"""

import os
import configparser
import argparse
import requests
import xmltodict
import json
import re

from qgis.core import *
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed


# ----------------------------------------------------------------------- #
# main function
def query_position(config, args):

    # get the argument
    city = args.city
    num_workers = args.num_workers
    # set the path
    fp_csv = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dmp = os.path.join(fp_dir, "collection", "osm", "position")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # read the city info
    df_csv = pd.read_csv(fp_csv)
    df_row = df_csv[df_csv["city_ascii"] == city].iloc[0]

    # get the position info
    positions = df_row["position"].split(", ")
    for text in positions:
        name_parts = re.split(r'\(.*?\)', text)
        name = "".join(name_parts).strip()
        info_parts = re.findall(r'\((.*?)\)', text)
        info = "".join(info_parts).strip()
        get_position_data(name, info, fp_dmp, num_workers)
        


# ----------------------------------------------------------------------- #
# get the position data
def get_position_data(name, info, fp_dmp, num_workers):

    # set the path
    fp_exp = os.path.join(fp_dmp, name)
    if not os.path.exists(fp_exp):
        os.makedirs(fp_exp)
    if os.path.exists(fp_exp) and len(os.listdir(fp_exp)) > 0:
        print(f"Position data for {name} have already been collected.")
        return

    # determine the OSM type and retrieve the data
    match info[0]:
        case "r":
            data = retrieve_osm_relation(info, num_workers)
        case "w":
            data = retrieve_osm_way(info, num_workers)
        case "n":
            data = retrieve_osm_node(info)
        case _:
            raise ValueError(f"Invalid position info: {info}")
    
    # flatten the data
    def flatten(lst):
        for item in lst:
            if isinstance(item, list):
                yield from flatten(item)
            else:
                yield item
    data = list(flatten(data))
    
    # save the data
    for item in data:
        fp_out = os.path.join(fp_exp, f"{item['@id']}.json")
        with open(fp_out, "w") as f:
            json.dump(item, f, indent = 4)


# ----------------------------------------------------------------------- #
# retrieve the position data for a relation
def retrieve_osm_relation(info, num_workers = 0):
    # query the position data
    ret = api_query("relation", info[1:])
    # iterate through the members and retrieve the data for each member
    members = ret["osm"]["relation"]["member"]
    members = members if isinstance(members, list) else [members]
    data = []
    if num_workers <= 1:
        for member in tqdm(members, leave = False):
            osm_type, osm_id = member["@type"], member["@ref"]
            assert osm_type == "way", "Error!"
            data.append(retrieve_osm_way(f"{osm_type[0]}{osm_id}"))
    else:
        with ThreadPoolExecutor(max_workers = num_workers) as e:
            futures = []
            for member in members:
                osm_type, osm_id = member["@type"], member["@ref"]
                assert osm_type == "way", "Error!"
                futures.append(
                    e.submit(retrieve_osm_way, f"{osm_type[0]}{osm_id}")
                )
            for future in tqdm(as_completed(futures), total = len(futures),
                               leave = False):
                data.append(future.result())
    return data


# ----------------------------------------------------------------------- #
# retrieve the position data for a way
def retrieve_osm_way(info, num_workers = 0):
    # query the position data
    ret = api_query("way", info[1:])
    # iterate through the nodes and retrieve the data for each node
    nds = ret["osm"]["way"]["nd"]
    nds = nds if isinstance(nds, list) else [nds]
    data = []
    if num_workers <= 1:
        for nd in tqdm(nds, leave = False):
            osm_type, osm_id = "node", nd["@ref"]
            data.append(retrieve_osm_node(f"{osm_type[0]}{osm_id}"))
    else:
        with ThreadPoolExecutor(max_workers = num_workers) as e:
            futures = []
            for nd in nds:
                osm_type, osm_id = "node", nd["@ref"]
                futures.append(
                    e.submit(retrieve_osm_node, f"{osm_type[0]}{osm_id}")
                )
            for future in tqdm(as_completed(futures), total = len(futures),
                               leave = False):
                data.append(future.result())
    return data


# ----------------------------------------------------------------------- #
# retrieve the position data for a node
def retrieve_osm_node(info):
    # query the position data
    ret = api_query("node", info[1:])
    return [ret["osm"]["node"]]


# ----------------------------------------------------------------------- #
# api query for osm data
def api_query(osm_type, osm_id, counter = 0):
    url = f"https://www.openstreetmap.org/api/0.6/{osm_type}/{osm_id}"
    while True:
        ret = requests.get(url, headers = {"User-Agent": "Mozilla/5.0"})
        if ret.status_code == 200:
            return xmltodict.parse(ret.text)
        counter += 1
        if counter >= 10:
            raise ValueError(f"Failed to retrieve data for url: {url}")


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
    query_position(config, args)

    # remove the provider and layer registries from memory
    qgis_app.exitQgis()