# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script replenishes the OpenStreetMap data with the additional property 
information
"""

import os
import configparser
import argparse
import json
import re
import numpy as np

from qgis.core import *
from tqdm import tqdm
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed


# ----------------------------------------------------------------------- #
# main function
def query_property(config, args, processing, pqt):

    # request the building information
    request_building_info(config, args, processing, pqt)
    # request the place information
    for place in ["area_of_interest", "land_use", "place_of_worship"]:
        request_place_info(config, args, processing, pqt, place)


# ----------------------------------------------------------------------- #
# request building information
def request_building_info(config, args, processing, pqt):

    # get the argument
    city = args.city
    batch_size = args.batch_size
    model_name = args.model_name
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "property", model_name, city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_osm = os.path.join(fp_dir, "collection", "osm")
    fp_geo = os.path.join(fp_osm, "geofabrik")
    fp_exp = os.path.join(fp_osm, "property", "building")
    fp_wsp = os.path.join(fp_tmp, "building")
    # create the necessary folders
    for f in [fp_exp, fp_wsp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # check if the data have been retrieved
    tasks = ["construction_year", "height", "use_type"]
    error = 0
    for task in tasks:
        fp_out = os.path.join(fp_exp, f"building - {task}.json")
        if not os.path.exists(fp_out):
            error += 1
    if error == 0:
        print("Property (building) data have already been collected.")
        return
    
    # filter out the features with invalid names
    for i in ["building", "area_of_interest", "land_use"]:
        fp_pkg = os.path.join(fp_geo, f"{i}.gpkg")
        fp_out = os.path.join(fp_wsp, f"{i}.gpkg")
        if not os.path.exists(fp_out):
            layer = QgsVectorLayer(fp_pkg, "temporary", "ogr")
            feats = [f for f in layer.getFeatures() 
                     if f["name"] is not None]
            pqt.layer_to_geopackage(
                pqt.create_layer_from_features(feats), fp_out
            )
    
    # initialize the building information dictionary
    info = {}
    layer_bld = QgsVectorLayer(os.path.join(fp_wsp, "building.gpkg"), 
                               "temporary", "ogr")
    feats_bld = [f for f in layer_bld.getFeatures()]
    for f in feats_bld:
        info[f["osm_id"]] = [f["name"]]
    # building-region intersection
    for i in ["building & area_of_interest", "building & land_use"]:
        fp_inp = os.path.join(fp_wsp, f"{i.split(' & ')[0]}.gpkg")
        fp_ovl = os.path.join(fp_wsp, f"{i.split(' & ')[1]}.gpkg")
        fp_out = os.path.join(fp_wsp, f"{i}.gpkg")
        if not os.path.exists(fp_out):
            feedback = pqt.setup_progress_bar_feedback()
            tool = "native:intersection"
            para = {"INPUT": fp_inp, "OVERLAY": fp_ovl, "OUTPUT": fp_out}
            processing.run(tool, para, feedback = feedback)
        layer = QgsVectorLayer(fp_out, "temporary", "ogr")
        for f in layer.getFeatures():
            if len(info[f["osm_id"]]) == 1:
                info[f["osm_id"]].append(f["name_2"])

    # determine the full name for each building
    full_name = {}
    for k, v in info.items():
        full_name[k] = combine_names(v, city)
    
    # reconstruct the data by batches
    osm_ids = list(full_name.keys())
    batches = []
    for i in range(0, len(osm_ids), batch_size):
        info = {k: full_name[k] for k in osm_ids[i:i + batch_size]}
        batches.append(info)

    # request building information
    for task in tasks:
        print(f"Querying building information - {task}")
        fp_out = os.path.join(fp_exp, f"building - {task}.json")
        query_deepseek(config, args, batches, fp_wsp, fp_out, task)


# ----------------------------------------------------------------------- #
# request place information
def request_place_info(config, args, processing, pqt, place):

    # get the argument
    city = args.city
    batch_size = args.batch_size
    model_name = args.model_name
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "property", model_name, city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_osm = os.path.join(fp_dir, "collection", "osm")
    fp_pkg = os.path.join(fp_osm, "geofabrik", f"{place}.gpkg")
    fp_exp = os.path.join(fp_osm, "property", "place")
    fp_wsp = os.path.join(fp_tmp, "place", place)
    fp_fil = os.path.join(fp_wsp, f"{place}.gpkg")
    # create the necessary folders
    for f in [fp_exp, fp_wsp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # check if the data have been retrieved
    tasks = ["start_date"]
    error = 0
    for task in tasks:
        fp_out = os.path.join(fp_exp, f"{place} - {task}.json")
        if not os.path.exists(fp_out):
            error += 1
    if error == 0:
        print(f"Property ({place}) data have already been collected.")
        return
    
    # filter out the features with invalid names
    info = {}
    if not os.path.exists(fp_fil):
        layer = QgsVectorLayer(fp_pkg, "temporary", "ogr")
        feats = [f for f in layer.getFeatures() 
                 if f["name"] is not None]
        pqt.layer_to_geopackage(
            pqt.create_layer_from_features(feats), fp_fil
        )
    layer = QgsVectorLayer(fp_fil, "temporary", "ogr")
    for f in layer.getFeatures():
        if city == "Hong_Kong":
            info[f["osm_id"]] = proc_hk_i18n(f["name"])
        else:
            info[f["osm_id"]] = f["name"]
    
    # reconstruct the data by batches
    osm_ids = list(info.keys())
    batches = []
    for i in range(0, len(osm_ids), batch_size):
        content = {k: info[k] for k in osm_ids[i:i + batch_size]}
        batches.append(content)

    # request place information
    for task in tasks:
        print(f"Querying {place} information - {task}")
        fp_out = os.path.join(fp_exp, f"{place} - {task}.json")
        query_deepseek(config, args, batches, fp_wsp, fp_out, task)


# ----------------------------------------------------------------------- #
# combine names
def combine_names(term, city):
    # process i18n text
    if city == "Hong_Kong":
        term = [proc_hk_i18n(i) for i in term]
    # return the first term if there is only one term
    if len(term) == 1:
        return term[0]
    # return the longer term if one term is a substring of the other
    if term[0] in term[1] or term[1] in term[0]:
        return term[0] if len(term[0]) >= len(term[1]) else term[1]
    # otherwise, determine the full name
    if city not in ["Beijing", "Shanghai", "Hong_Kong", "Tokyo"]:
        return f"{term[0]}, {term[1]}"
    else:
        match term:
            case _ if term[0].isascii() and term[1].isascii():
                return f"{term[0]}, {term[1]}"
            case _ if not term[0].isascii() and not term[1].isascii():
                return f"{term[1]}{term[0]}"
            case _:
                return term[0]


# ----------------------------------------------------------------------- #
# process i18n text for Hong Kong
def proc_hk_i18n(text):
    # extract Chinese character
    pattern = re.compile(r'[\u4e00-\u9fff]')
    matches = list(pattern.finditer(text))
    # if there is no Chinese character or all characters are Chinese, 
    # return the original text
    if not matches or len(matches) == len(text):
        return text
    # replace non-breaking space with normal space
    text = text.replace("\xa0", " ")
    # if there are both Chinese and non-Chinese characters, 
    # return the Chinese character as the full name
    if " " in text:
        name = ""
        for i in text.split(" "):
            if any(pattern.search(j) for j in i):
                name += i
        return name
    else:
        return text


# ----------------------------------------------------------------------- #
# request building construction year
def query_deepseek(config, args, batches, fp_wsp, fp_out, task):

    # get the arguments
    num_workers = args.num_workers
    # set the path
    fp_api = os.path.join(config.get("path", "res"), "private", "api.json")
    fp_prt = os.path.join(config.get("path", "src"), "prompt", "property")
    fp_con = os.path.join(fp_wsp, task)
    for f in [fp_con]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        return
    
    # determine the maximum number of workers
    assert num_workers >= 0, "Number of workers must be non-negative."
    if num_workers == 0:
        max_workers = 2 ** max(int(np.log2(os.cpu_count())), 0)
    if num_workers >= 1:
        max_workers = min(os.cpu_count() - 1, num_workers)
    
    # load the API key
    with open(fp_api, "r") as f:
        api = json.load(f)["deepseek"]
    client = OpenAI(api_key = api["api_key"], base_url = api["base_url"])
    
    # load the system prompt
    fp = os.path.join(fp_prt, f"{task}.txt")
    with open(fp, "r", encoding = "utf8") as f:
        text = f.read()
        city = args.city.replace("_", " ")
        system_prompt = text.replace("{CITYNAME}", city)
    # create batched massages for the API request
    massage_batch = {}
    for n, batch in enumerate(batches):
        massages = [{"role": "system", "content": system_prompt}]
        for k, v in batch.items():
            massages.append({"role": "user", "content": v})
        massage_batch[n] = massages
    
    # retrieve content
    if max_workers <= 1:
        for batch_id, massages in tqdm(massage_batch.items()):
            retrieve_content(client, batch_id, massages, fp_con)
    else:
        with ThreadPoolExecutor(max_workers = max_workers) as executor:
            futures = []
            for batch_id, massages in massage_batch.items():
                futures.append(executor.submit(
                    retrieve_content, client, batch_id, massages, fp_con
                ))
            for future in tqdm(as_completed(futures), total = len(futures)):
                future.result()
    # check if all content is retrieved
    for batch_id in massage_batch:
        fp_txt = os.path.join(fp_con, "batch_{}.txt".format(batch_id))
        if not os.path.exists(fp_txt):
            print(f"Batch {batch_id} is not retrieved.")
    
    # refactor content
    data = {}
    for batch_id, massages in tqdm(massage_batch.items()):
        data.update(refactor_content(batches, batch_id, fp_con))
    with open(fp_out, "w", encoding = "utf8") as f:
        json.dump(data, f, ensure_ascii = False, indent = 4)


# ----------------------------------------------------------------------- #
# retrieve content
def retrieve_content(client, batch_id, massages, fp_con):
    # set the output file path
    fp_out = os.path.join(fp_con, "batch_{}.txt".format(batch_id))
    if os.path.exists(fp_out):
        return
    # request the information from deepseek
    counter = 0
    while counter <= 2:
        completion = client.chat.completions.create(
            model = "deepseek-v4-flash",
            messages = massages,
            response_format = {'type': 'json_object'}
        )
        content = completion.choices[0].message.content
        missing = []
        for i in massages[1:]:
            if i["content"] not in content:
                missing.append(i["content"])
        if len(missing) != 0:
            counter += 1
            msg = f"\n\nIn request {counter}, " \
                  f"the following terms are missing: {", ".join(missing)}. " \
                  f"Please double-check. " \
                  f"If the terms are indeed missing, " \
                  f"please return 'unknown' for these terms."
            massages[0]["content"] += msg
        else:
            break
    # output the content
    with open(fp_out, "w", encoding = "utf8") as f:
        f.write(content)


# ----------------------------------------------------------------------- #
# refactor content
def refactor_content(batches, batch_id, fp_con):
    # set the output file path
    fp_src = os.path.join(fp_con, "batch_{}.txt".format(batch_id))
    # read the content
    with open(fp_src, "r", encoding = "utf8") as f:
        text = f.read()
    # reconstruct the data
    info, data = {}, {}
    # mofify the text to make it evaluable
    match text:
        case _ if "}\n{" in text:
            text = "[" + text.replace("}\n{", "},{") + "]"
        case _ if "},\n{" in text and "[" not in text and "]" not in text:
            text = "[" + text + "]"
        case _:
            pass
    response = eval(text)
    match response:
        case _ if isinstance(response, dict):
            info = response
        case _ if isinstance(response, (list, tuple)):
            for item in response:
                info.update(item)
        case _:
            raise ValueError("Unexpected response format")
    # filter out the invalid data and save the valid data
    batch = batches[batch_id]
    for osm_id in batch:
        if batch[osm_id] in info:
            if info[batch[osm_id]] != "unknown":
                data[osm_id] = {
                    "name": batch[osm_id],
                    "data": info[batch[osm_id]]
                }
    # return the data
    return data


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--batch_size", type = int, default = 64,
                        help = "batch size")
    parser.add_argument("--model_name", type = str, default = "deepseek-v4-flash",
                        help = "model name for information retrieval")
    parser.add_argument("--num_workers", type = int, default = 0,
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
    query_property(config, args, processing, pqt)

    # remove the provider and layer registries from memory
    qgis_app.exitQgis()