# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script downloads the OpenStreetMap data using the OSM XML API.
"""

import os
import configparser
import argparse
import requests
import xmltodict
import json
import time
import re

from qgis.core import *
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed


# ----------------------------------------------------------------------- #
# main function
def crawl_website(config, args):

    # get the argument
    city = args.city
    num_workers = args.num_workers
    # set the path
    fp_csv = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dmp = os.path.join(fp_dir, "collection", "osm", "website")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # read the city info
    df_csv = pd.read_csv(fp_csv)
    df_row = df_csv[df_csv["city_ascii"] == city].iloc[0]

    # get the position info
    mapper = {"r": "relation", "w": "way", "n": "node"}
    result = {}
    for text in tqdm(df_row["position"].split(", ")):
        name_parts = re.split(r'\(.*?\)', text)
        name = "".join(name_parts).strip()
        info_parts = re.findall(r'\((.*?)\)', text)
        info = "".join(info_parts).strip()
        function = eval(f"crawl_osm_{mapper[info[0]]}")
        result[name] = function(info[1:], num_workers = num_workers)

    # save the result
    for name, data in result.items():
        fp = os.path.join(fp_dmp, f"{name}.json")
        with open(fp, "w", encoding = "utf-8") as f:
            json.dump(data, f, ensure_ascii = False, indent = 4)


# ----------------------------------------------------------------------- #
# retrieve the position data for a relation
def crawl_osm_relation(osm_id, num_workers = 8):
    # query the position data
    ret = download_xml("relation", osm_id)
    # iterate through the members and retrieve the data for each member
    members = ret["osm"]["relation"]["member"]
    members = members if isinstance(members, list) else [members]
    data = {}
    if num_workers <= 1:
        for member in tqdm(members, leave = False):
            assert member["@type"] == "way", "Error!"
            data.update(crawl_osm_way(f"{member["@ref"]}"))
    else:
        with ThreadPoolExecutor(max_workers = num_workers) as e:
            futures = []
            for member in members:
                assert member["@type"] == "way", "Error!"
                futures.append(
                    e.submit(crawl_osm_way, f"{member["@ref"]}")
                )
            for future in tqdm(as_completed(futures), total = len(futures),
                               leave = False):
                data.update(future.result())
    # put the outer ring first and the inner rings later
    outer_ring_id = []
    for member in members:
        if member["@role"] == "outer":
            outer_ring_id.append(member["@ref"])
    assert len(outer_ring_id) >= 1, "Error: No outer ring!"
    outer_ring = {ref: data[ref] for ref in outer_ring_id}
    inner_ring = {ref: data[ref] for ref in data if ref not in outer_ring_id}
    data = {**outer_ring, **inner_ring}
    return data


# ----------------------------------------------------------------------- #
# retrieve the position data for a way
def crawl_osm_way(osm_id, num_workers = 8):
    # query the position data
    ret = download_xml("way", osm_id)
    # iterate through the nodes and retrieve the data for each node
    nds = ret["osm"]["way"]["nd"]
    nds = nds if isinstance(nds, list) else [nds]
    data = {}
    if num_workers <= 1:
        for nd in tqdm(nds, leave = False):
            data[nd["@ref"]] = crawl_osm_node(f"{nd["@ref"]}")
    else:
        with ThreadPoolExecutor(max_workers = num_workers) as e:
            futures = []
            for nd in nds:
                futures.append(
                    e.submit(crawl_osm_node, f"{nd["@ref"]}")
                )
            for future in tqdm(as_completed(futures), total = len(futures),
                               leave = False):
                data[future.result()["@id"]] = future.result()
    return {osm_id: [data[nd["@ref"]] for nd in nds]}


# ----------------------------------------------------------------------- #
# retrieve the position data for a node
def crawl_osm_node(osm_id, num_workers = 8):
    # query the position data
    ret = download_xml("node", osm_id)
    return ret["osm"]["node"]


# ----------------------------------------------------------------------- #
# download the XML data from OpenStreetMap
def download_xml(osm_type, osm_id, counter = 0):
    url = f"https://www.openstreetmap.org/api/0.6/{osm_type}/{osm_id}"
    while True:
        ret = requests.get(url, headers = {"User-Agent": "Mozilla/5.0"})
        if ret.status_code == 200:
            return xmltodict.parse(ret.text)
        counter += 1
        if counter >= 10:
            raise ValueError(f"Failed to download data for url: {url}")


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
        crawl_website(config, args)
    finally:
        shutdown_qgis(qgis_app)
