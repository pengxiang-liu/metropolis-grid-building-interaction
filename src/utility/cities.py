# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script is used to get the global city data from wikipedia and 
export them as a .gpkg file for visualization.
"""

import os
import re
import sys
import configparser
import argparse
import matplotlib
import xmltodict
import numpy as np

from tqdm import tqdm
from urllib3 import PoolManager
from qgis.core import *
from qgis.PyQt.QtCore import QMetaType


# ----------------------------------------------------------------------- #
# main function
def main(config, args, processing, pqt):

    # set the path
    fp_dmp = os.path.join(config.get("path", ".tmp"), "download",
                          "wikipedia-cities")
    fp_csv = os.path.join(fp_dmp, "cities_by_socioeconomic_status.csv")
    fp_sel = os.path.join(fp_dmp, "cities_select.gpkg")
    fp_rem = os.path.join(fp_dmp, "cities_remain.gpkg")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    # process the data
    crawl_url(config, args, fp_csv)
    convert_to_geopackage(config, args, fp_csv, fp_sel, fp_rem)


# ----------------------------------------------------------------------- #
# crawl the data from wikipedia and save it to a csv file
def crawl_url(config, args, fp_csv):

    if os.path.exists(fp_csv) and not args.overwrite:
        print("File already exists, setting 'overwrite' to True " \
              "to overwrite the existing file.")
        return

    # http request to get the data
    url = "https://en.wikipedia.org/wiki/List_of_cities_by_GDP"
    ret = pd.read_html(url, header = 0)
    df_ret = ret[2]

    # filter the data
    data = []
    for n in tqdm(df_ret.index):
        # get original data
        city = df_ret.loc[n, "City proper/metropolitan area"]
        country_or_region = df_ret.loc[n, "Country/region"]
        gdp = df_ret.loc[n, "GDP  (billion US$)"]
        ppl = df_ret.loc[n, "Population"]
        # convert the data
        gdp = float(gdp.split("(")[0].strip().replace(",", ""))
        ppl = int(ppl.split("(")[0].strip().replace(",", ""))
        # filter the data
        if gdp <= args.thresh_gdp or ppl <= args.thresh_ppl:
            continue

        # modify the city name
        name = re.sub(r'\[\d+\]', '', city.lower())  # remove numbers
        name = name.replace("the ", "")  # remove "the"
        prefix = [
            "metropolitan area of", "metropolitan city of", "metropolitan", 
            "metropolis of", "european metropolis of", "métropole",
            "trinational eurodistrict of", "urban", "greater", "grand"
        ]
        suffix = [
            "metropolitan area", "metropolitan region", 
            "metropolitan", "metropolis", "métropole",
            "(metropolitan statistical area)", 
            "(metropolitan area)", "(greater manchester)", "(west midlands)", 
            "(west yorkshire)"
        ]
        for i in prefix:
            if i in name and name.startswith(i):
                name = name.split(i + " ")[1]
        for i in suffix:
            if i in name and name.endswith(i):
                name = name.split(" " + i)[0]
        # remove redundant characters
        if "," in name and name != "taizhou, zhejiang":
            name = name.split(",")[0]
        
        # special cases
        case_remove = [
            "central german", "northwest", "rhine-neckar", "rhine-ruhr"
        ]
        case_repeat = [
            "santiago", "saint petersburg", "cairo", "birmingham",
            "columbia", "amsterdam"
        ]
        case_update = {
            "national capital region (delhi)": "delhi",
            "virginia beach-norfolk-newport news": "virginia beach",
            "san diego-carlsbad": "san diego",
            "riverside-san bernardino-ontario": "riverside",
            "nashville-davidson—murfreesboro—franklin": "nashville",
            "aix-marseille-provence": "marseille",
            "hartford-east hartford-middletown": "hartford",
            "charleston-north charleston": "charleston",
            "little rock-north little rock-conway": "little rock",
            "des moines-west des moines": "des moines",
            "north port-sarasota-bradenton": "sarasota",
            "albany-schenectady-troy": "albany, united states",
            "birmingham-hoover": "birmingham, united states",
            "kyoto–osaka–kobe": "osaka"  
        }
        if name in case_remove:
            continue
        if name in case_repeat:
            name = name + ", " + country_or_region.lower()
        if name in case_update.keys():
            name = case_update[name]
        
        # formulate query
        special_patterns = [
            r'\b[a-zA-Z]+(?:[\'-][a-zA-Z]+)*\b', r'\b[a-zA-Z]+\b'
        ]
        special_prefixes = [
            "san", "st", "la", "las", "los", "rhine", "saint"
        ]
        query = [name]
        for pattern in special_patterns:
            words = re.findall(pattern, name)
            for i in range(min(3, len(words))):
                if i == 0 and words[0] in special_prefixes:
                    continue
                query.append(" ".join(words[:i + 1]))
        for name in query:
            coords = get_coordinates(name)
            if coords is not None:
                break
        if coords is None:
            print(f"Coordinates not found for {city}. Skipping...")
            continue
        
        # append the data to the frame
        data.append({
            "city": name,
            "country/region": country_or_region,
            "gdp": gdp,
            "ppl": ppl,
            "lon": float(coords[0]),
            "lat": float(coords[1]),
        })
    
    # create a dataframe
    df = pd.DataFrame(data)
    df = df.sort_values(by = "gdp", ascending = False)
    df = df.reset_index(drop = True)
    df.to_csv(fp_csv, index = True, encoding = "utf-8-sig")


# ----------------------------------------------------------------------- #
# get coordinates from the city name
def get_coordinates(city):
    # create a pool manager for http requests
    pmr = PoolManager()
    url = "https://nominatim.openstreetmap.org/search?q=TBD&format=xml"
    url = url.replace("TBD", city)
    xml = pmr.request("GET", url).data.decode("utf-8")
    xml = xmltodict.parse(xml)
    # get the coordinates
    res = xml["searchresults"]
    if "place" in res.keys():
        p = res["place"]
        places = p if isinstance(p, list) else [p]
        scores = [float(x["@importance"]) for x in places]
        places = [places[i] for i in np.argsort(scores)[::-1]]
        for x in places:
            if x["@class"] == "place":
                if x["@type"] in ["city"]:
                    lon, lat = x["@lon"], x["@lat"]
                    return [float(lon), float(lat)]
            if x["@class"] == "boundary":
                if x["@type"] in ["administrative", "local_authority"]:
                    lon, lat = x["@lon"], x["@lat"]
                    return [float(lon), float(lat)]
    return None


# ----------------------------------------------------------------------- #
# convert the data to a geopackage format
def convert_to_geopackage(config, args, fp_csv, fp_sel, fp_rem):

    # get the selected cities
    fp_cit = os.path.join(config.get("path", "misc"), "cities.csv")
    df_cit = pd.read_csv(fp_cit)
    select = []
    for i in df_cit.index:
        df_row = df_cit.loc[i]
        select.append(df_row["city_ascii"].lower().replace("_", " "))

    # load the data from csv file
    df = pd.read_csv(fp_csv, encoding = "utf-8-sig", index_col = 0)
    header = df.columns.tolist()
    cities = df.to_dict(orient = "records")
    # setup the colors
    cmap = matplotlib.colormaps["tab20c"]
    colors_rgba = cmap(np.linspace(0, 1, 20))

    # categorize the data
    assign_select = {
        "gdp_rgba": [
            [0, 75, 100, 250, 500, 2500], 
            ["255,255,255,255"] + 
            [",".join((colors_rgba[i] * 255).astype(int).astype(str).tolist())
             for i in [7, 6, 5, 4]]
        ],
        "ppl_size": [
            [0, 1e6, 5e6, 1e7, 2e7, 5e7],
            [1, 2, 3, 4, 5]
        ]
    }
    assign_remain = {
        "gdp_rgba": [
            [0, 75, 100, 250, 500, 2500], 
            ["255,255,255,255"] + 
            [",".join((colors_rgba[i] * 255).astype(int).astype(str).tolist())
             for i in [3, 2, 1, 0]]
        ],
        "ppl_size": [
            [0, 1e6, 5e6, 1e7, 2e7, 5e7],
            [1, 2, 3, 4, 5]
        ]
    }
    # assign the data to the cities
    for city in cities:
        assign = assign_select if city["city"].lower() in select \
            else assign_remain
        for k, v in assign.items():
            spot, data, flag = v[0], v[1], False
            for i in range(len(spot) - 1):
                if spot[i] < city[k[:3]] <= spot[i + 1]:
                    city[k] = data[i]
                    flag = True
                    break
            if not flag:
                raise ValueError(f"Value {city[k[:3]]} not in range {spot}. ")

    # create QgsVectorLayer for selected cities
    vl = QgsVectorLayer("Point?crs=EPSG:4326", "cities", "memory")
    vl.startEditing()
    vl.dataProvider().addAttributes([
        QgsField(name = k, type = QMetaType.Type.QString, len = 250)
        for k in header + ["gdp_rgba", "ppl_size"]
    ])
    for f in cities:
        if f["city"].lower() not in select:
            continue
        attr = [str(f[a]) for a in f]
        geom =  QgsGeometry.fromPointXY(QgsPointXY(f["lon"], f["lat"]))
        feat = QgsFeature()
        feat.setAttributes(attr)
        feat.setGeometry(geom)
        vl.dataProvider().addFeature(feat)
    vl.commitChanges()
    pqt.layer_to_geopackage(vl, fp_sel)

    # create QgsVectorLayer for remaining cities
    vl = QgsVectorLayer("Point?crs=EPSG:4326", "cities", "memory")
    vl.startEditing()
    vl.dataProvider().addAttributes([
        QgsField(name = k, type = QMetaType.Type.QString, len = 250)
        for k in header + ["gdp_rgba", "ppl_size"]
    ])
    for f in cities:
        if f["city"].lower() in select:
            continue
        attr = [str(f[a]) for a in f]
        geom =  QgsGeometry.fromPointXY(QgsPointXY(f["lon"], f["lat"]))
        feat = QgsFeature()
        feat.setAttributes(attr)
        feat.setGeometry(geom)
        vl.dataProvider().addFeature(feat)
    vl.commitChanges()
    pqt.layer_to_geopackage(vl, fp_rem)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # set the default values
    thresh_gdp = 50  # in billion USD
    thresh_ppl = 500000  # in people
    overwrite = False  # whether to overwrite the existing file

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--thresh_gdp", type = float, 
                        default = thresh_gdp,
                        help = "Threshold of GDP in billion USD")
    parser.add_argument("--thresh_ppl", type = int,
                        default = thresh_ppl,
                        help = "Threshold of population in people")
    parser.add_argument("--overwrite", action = "store_true",
                        default = overwrite,
                        help = "Whether to overwrite the existing file")
    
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
    main(config, args, processing, pqt)

    # remove the provider and layer registries from memory
    qgis_app.exitQgis()