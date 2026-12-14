# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script retrieves the global city data from Wikipedia and exports them 
to geopackage format for further analysis.
"""

import os
import re
import io
import configparser
import argparse
import requests
import time
import json
import numpy as np

from tqdm import tqdm
from bs4 import BeautifulSoup
from urllib.parse import urlparse, unquote, urljoin
from qgis.core import *
from qgis.PyQt.QtCore import QMetaType


# ----------------------------------------------------------------------- #
# main function
def main(config, args, processing, pqt):

    # set the path
    fp_dir = os.path.join(config.get("path", ".tmp"), "download",
                          "wikipedia", "cities_by_GDP")
    fp_ext = os.path.join(fp_dir, "extracted")
    fp_sel = os.path.join(fp_dir, "cities_selection.gpkg")
    fp_rem = os.path.join(fp_dir, "cities_remaining.gpkg")
    for f in [fp_dir, fp_ext]:
        if not os.path.exists(f):
            os.makedirs(f)
    # process the data
    crawling_wikipedia(config, args, fp_ext)
    convert_to_geopackage(config, args, fp_ext, fp_sel, fp_rem, pqt)


# ----------------------------------------------------------------------- #
# fetch a page without retrying missing pages indefinitely
def fetch_wikipedia_url(url, **kwargs):

    for attempt in range(3):
        try:
            response = requests.get(
                url, headers = {"User-Agent": "Mozilla/5.0"},
                timeout = 30, **kwargs
            )
            response.raise_for_status()
            return response
        except requests.exceptions.RequestException as error:
            status = (error.response.status_code
                      if error.response is not None else None)
            if (status is not None and 400 <= status < 500
                    and status != 429) or attempt == 2:
                print(f"Failed to fetch {url}: {error}")
                return None
            time.sleep(2 ** attempt)


# ----------------------------------------------------------------------- #
# identify the city table by its columns rather than its position
def read_city_table(html):

    import pandas as pd

    required = {
        "City proper/metropolitan area", "Country/region",
        "GDP (billion US$)", "Population"
    }
    for table in pd.read_html(io.StringIO(html), extract_links = "body"):
        if required.issubset(table.columns):
            return table
    raise ValueError("Could not find the Wikipedia city GDP/population table.")


# ----------------------------------------------------------------------- #
# parse numbers with reference markers, dates and thousands separators
def parse_wikipedia_number(cell):

    text = cell[0] if isinstance(cell, tuple) else cell
    if not isinstance(text, str):
        return None
    text = re.sub(r"\[[^\]]*\]", "", text).split("(")[0]
    text = re.sub(r"[\s,]", "", text)
    if not re.fullmatch(r"\d+(?:\.\d+)?", text):
        return None
    value = float(text)
    return value if np.isfinite(value) else None


# ----------------------------------------------------------------------- #
# crawl the data from wikipedia website
def crawling_wikipedia(config, args, fp_ext):

    # http request to get the data
    source_url = "https://en.wikipedia.org/wiki/List_of_cities_by_GDP"
    res = fetch_wikipedia_url(source_url)
    if res is None:
        raise RuntimeError(f"Failed to fetch data from {source_url}.")
    df_ret = read_city_table(res.text)

    # iterate through the dataframe and extract the data
    for n in tqdm(df_ret.index):
        # set the path
        fp_out = os.path.join(fp_ext, f"city_{n:04d}.json")
        # get original data
        city, link = df_ret.loc[n, "City proper/metropolitan area"]
        country_or_region = df_ret.loc[n, "Country/region"][0]
        gdp = parse_wikipedia_number(df_ret.loc[n, "GDP (billion US$)"])
        ppl = parse_wikipedia_number(df_ret.loc[n, "Population"])
        # convert the data
        if gdp is None or ppl is None or not ppl.is_integer():
            tqdm.write(f"Skipping {city}: missing or invalid GDP/population.")
            continue
        ppl = int(ppl)
        # filter the data
        if gdp <= args.thresh_gdp or ppl <= args.thresh_ppl:
            continue
        if os.path.exists(fp_out):
            try:
                with open(fp_out, "r", encoding = "utf-8") as f:
                    cached = json.load(f)
            except (OSError, ValueError):
                cached = None
            if (isinstance(cached, dict) and cached.get("city") == city
                    and cached.get("country/region") == country_or_region
                    and cached.get("gdp") == gdp and cached.get("ppl") == ppl):
                continue

        # modify the city name
        name = re.sub(r'\[\d+\]', '', city.lower())  # remove numbers
        name = name.replace("the ", "")  # remove "the"
        prefix = [
            "metropolitan area of", "metropolitan city of", "metropolitan", 
            "metropolis of", "european metropolis of", "métropole", "mega",
            "trinational eurodistrict of", "urban", "greater", "grand",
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
        query = sorted(list(set(query)))
        query = [f"/wiki/{q.title().replace(' ', '_')}" for q in query]
        query = [link] + query  # add the original link first
        query = dict.fromkeys(
            urljoin(source_url, q)
            for q in query if isinstance(q, str) and q
        )

        # get the coordinates of the city
        ret = None
        for url in query:
            response = fetch_wikipedia_url(url)
            if response is None:
                continue
            ret = get_coordinates_from_wikipedia_url(url, response = response)
            if ret is not None:
                soup = BeautifulSoup(response.text, "html.parser")
                title = soup.title.get_text(strip = True) if soup.title else city
                break
        if ret is None:
            print(f"Failed to get coordinates for {city}.")
            continue
        
        # append the data to the frame
        data = {
            "city": city,
            "country/region": country_or_region,
            "title": title,
            "gdp": gdp,
            "ppl": ppl,
            "lon": ret["longitude"],
            "lat": ret["latitude"],
        }

        # save the data to a json file
        with open(fp_out, "w", encoding = "utf-8") as f:
            json.dump(data, f, ensure_ascii = False, indent = 4)


# ----------------------------------------------------------------------- #
# get the coordinates from a Wikipedia URL using multiple methods
def get_coordinates_from_wikipedia_url(url, allow_fallback = True,
                                       response = None):
    
    # 1. HTML
    result = extract_from_html(url, response = response)
    if result:
        return result
    
    # 2. Wikipedia API
    result = extract_from_wikipedia_api(url)
    if result and "latitude" in result and "longitude" in result:
        return result

    # 3. Wikidata P625 attribute
    if result and "wikidata_id" in result:
        wikidata_id = result["wikidata_id"]
        result = extract_from_wikidata(wikidata_id)
        if result:
            return result
    
    # 4. try the largest or core city in the metropolitan area
    if allow_fallback:
        result = extract_from_largest_city(url, response = response)
        if result:
            return result

    # otherwise, return None
    return None


# ----------------------------------------------------------------------- #
# extract the coordinates from HTML directly
def extract_from_html(url, response = None):
    
    # request the page
    if response is None:
        response = fetch_wikipedia_url(url)
    if response is None:
        return None
    # parse the HTML
    soup = BeautifulSoup(response.text, "html.parser")

    # check if the coordinates elements are present in the HTML
    coord_elem = soup.find(id = "coordinates")
    if coord_elem is None:
        coord_elem = soup.select_one("table.infobox")
    if coord_elem is None:
        coord_elem = soup.select_one(".geo, .geo-dec, .coordinates")
    if coord_elem is None:
        return None

    # machine-readable coordinates do not require a coordinates ID
    geo = coord_elem.select_one(".geo")
    if "geo" in coord_elem.get("class", []):
        geo = coord_elem
    if geo is not None:
        match = re.fullmatch(
            r"\s*([+-]?\d+(?:\.\d+)?)\s*;\s*([+-]?\d+(?:\.\d+)?)\s*",
            geo.get_text(" ", strip = True)
        )
        if match:
            lat, lon = map(float, match.groups())
            if -90 <= lat <= 90 and -180 <= lon <= 180:
                return {"latitude": lat, "longitude": lon, "source": "html"}

    # extract the text content of the coordinates element
    coord_text = coord_elem.get_text(" ", strip = True)
    pattern = (r"(\d+(?:\.\d+)?)\s*°\s*"
               r"(?:(\d+(?:\.\d+)?)\s*[′']\s*)?"
               r"(?:(\d+(?:\.\d+)?)\s*[″\"]\s*)?([NSEW])")
    coordinates = {}
    for match in re.finditer(pattern, coord_text):
        degrees, minutes, seconds, direction = match.groups()
        value = (float(degrees) + float(minutes or 0) / 60
                 + float(seconds or 0) / 3600)
        if direction in "SW":
            value = -value
        axis = "latitude" if direction in "NS" else "longitude"
        coordinates.setdefault(axis, value)
    if ("latitude" not in coordinates or "longitude" not in coordinates
            or not -90 <= coordinates["latitude"] <= 90
            or not -180 <= coordinates["longitude"] <= 180):
        return None
    return {**coordinates, "source": "html"}


# ----------------------------------------------------------------------- #
# extract the coordinates from Wikipedia API
def extract_from_wikipedia_api(url):

    # request the page
    params = {
        "action": "query",
        "format": "json",
        "formatversion": 2,
        "redirects": 1,
        "titles": unquote(urlparse(url).path.split("/wiki/")[-1]),
        "prop": "coordinates|pageprops"
    }
    response = fetch_wikipedia_url(
        "https://en.wikipedia.org/w/api.php", params = params
    )
    if response is None:
        return None
    
    # parse the JSON response
    try:
        data = response.json()
    except ValueError:
        return None
    pages = data.get("query", {}).get("pages", [])
    if not pages:
        return None
    page = pages[0]

    # if the page has coordinates, return them
    if page.get("coordinates"):
        coord = page["coordinates"][0]
        return {
            "latitude": coord["lat"],
            "longitude": coord["lon"],
            "source": "wikipedia_api"
        }
    
    # if the page has a Wikidata ID, try to get the coordinates from Wikidata
    wikidata_id = page.get("pageprops", {}).get("wikibase_item")
    if wikidata_id:
        return {
            "wikidata_id": wikidata_id,
            "source": "wikipedia_pageprops"
        }

    # otherwise, return None
    return None


# ----------------------------------------------------------------------- #
# extract the coordinates from Wikidata P625 attribute
def extract_from_wikidata(wikidata_id):

    # request the page
    params = {
        "action": "wbgetentities",
        "format": "json",
        "ids": wikidata_id,
        "props": "claims"
    }
    response = fetch_wikipedia_url(
        "https://www.wikidata.org/w/api.php", params = params
    )
    if response is None:
        return None

    # parse the JSON response
    try:
        data = response.json()
    except ValueError:
        return None
    entity = data.get("entities", {}).get(wikidata_id, {})
    claims = entity.get("claims", {})

    # P625 = coordinate location
    if "P625" not in claims:
        return None

    # extract the latitude and longitude from the P625 claim
    for claim in claims["P625"]:
        value = claim.get("mainsnak", {}).get("datavalue", {}).get("value", {})
        if "latitude" in value and "longitude" in value:
            return {
                "latitude": value["latitude"],
                "longitude": value["longitude"],
                "source": "wikidata_P625",
            }
    return None


# ----------------------------------------------------------------------- #
# extract coordinates from the largest or core city in the metropolitan area
def extract_from_largest_city(url, response = None):

    # request the page
    if response is None:
        response = fetch_wikipedia_url(url)
    if response is None:
        return None
    # parse the HTML
    soup = BeautifulSoup(response.text, "html.parser")
    infobox = soup.select_one("table.infobox")
    if infobox is None:
        return None
    for row in infobox.select("tr"):
        header = row.find("th")
        if not header:
            continue
        header_text = header.get_text(" ", strip = True).lower()
        if any(label in header_text for label in [
            "largest cities", "largest city", "core city", "core cities",
            "principal city", "principal cities"
        ]):
            data_cell = row.find("td")
            if not data_cell:
                return None
            link = data_cell.find(
                "a", href = re.compile(r"^(?:/wiki/|\./|https?://[^/]+/wiki/)")
            )
            if not link:
                return None
            # re-run with new URL
            return get_coordinates_from_wikipedia_url(
                urljoin(url, link["href"]), allow_fallback = False
            )

    return None


# ----------------------------------------------------------------------- #
# convert the data to a geopackage format
def convert_to_geopackage(config, args, fp_ext, fp_sel, fp_rem, pqt):

    # get the selected cities
    fp_cit = os.path.join(config.get("path", "misc"), "cities.csv")
    df_cit = pd.read_csv(fp_cit)
    select = []
    for i in df_cit.index:
        df_row = df_cit.loc[i]
        select.append(df_row["city_ascii"].replace("_", " "))

    # load the data from csv file
    cities = []
    for f in sorted(os.listdir(fp_ext)):
        with open(os.path.join(fp_ext, f), "r", encoding = "utf-8") as fp:
            cities.append(json.load(fp))
    # setup the colors
    cmap = matplotlib.colormaps["tab20c"]
    colors_rgba = cmap(np.linspace(0, 1, 20))

    # categorize the data
    assign_select = {
        "gdp_rgba": [
            [0, 75, 100, 250, 500, float("inf")],
            ["255,255,255,255"] + 
            [",".join((colors_rgba[i] * 255).astype(int).astype(str).tolist())
             for i in [7, 6, 5, 4]]
        ],
        "ppl_size": [
            [0, 1e6, 5e6, 1e7, 2e7, float("inf")],
            [1, 2, 3, 4, 5]
        ]
    }
    assign_remain = {
        "gdp_rgba": [
            [0, 75, 100, 250, 500, float("inf")],
            ["255,255,255,255"] + 
            [",".join((colors_rgba[i] * 255).astype(int).astype(str).tolist())
             for i in [3, 2, 1, 0]]
        ],
        "ppl_size": [
            [0, 1e6, 5e6, 1e7, 2e7, float("inf")],
            [1, 2, 3, 4, 5]
        ]
    }
    # assign the data to the cities
    for city in cities:
        pick = [x in city["city"] for x in select]
        if any(pick):
            assign = assign_select
            city["city_ascii"] = select[pick.index(True)]
        else:
            assign = assign_remain
            city["city_ascii"] = None
        for k, v in assign.items():
            spot, data, flag = v[0], v[1], False
            for i in range(len(spot) - 1):
                if spot[i] < city[k[:3]] <= spot[i + 1]:
                    city[k] = data[i]
                    flag = True
                    break
            if not flag:
                raise ValueError(f"Value {city[k[:3]]} not in range {spot}. ")
    # convert to pandas dataframe
    df = pd.DataFrame(cities)

    # create QgsVectorLayer for selected cities
    vl = QgsVectorLayer("Point?crs=EPSG:4326", "cities", "memory")
    vl.startEditing()
    vl.dataProvider().addAttributes([
        QgsField(name = k, type = QMetaType.Type.QString, len = 250)
        for k in df.columns.tolist()
    ])
    for f in cities:
        if f["city_ascii"] is None:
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
        for k in df.columns.tolist()
    ])
    for f in cities:
        if f[f"city_ascii"] is not None:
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

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--thresh_gdp", type = float, default = 50,
                        help = "Threshold of GDP (billion USD)")
    parser.add_argument("--thresh_ppl", type = int, default = 500000,
                        help = "Threshold of population")
    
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

    # disable the GUI for remote execution
    if "SSH_CONNECTION" in os.environ:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"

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
        # import matplotlib after QGIS initialization
        import matplotlib

        # main function
        main(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
