# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script crawl the wikipedia website for the information of specific 
OSM features.
"""

import os
import configparser
import argparse
import requests
import json
import re
import numpy as np

from qgis.core import *
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import quote, unquote, urlparse
from openai import BadRequestError, OpenAI
from bs4 import BeautifulSoup


# ----------------------------------------------------------------------- #
# main function
def crawl_wikipedia(config, args, processing, pqt):

    # get the argument
    city = args.city
    num_workers = args.num_workers
    # set the path
    fp_wsp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "wikipedia", city)
    fp_ins = os.path.join(config.get("path", "src"), "prompt", 
                          "wikipedia.txt")
    fp_api = os.path.join(config.get("path", "res"), "private", "api.json")
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_osm = os.path.join(fp_dir, "collection", "osm")
    fp_bld = os.path.join(fp_osm, "geopackage", "building.gpkg")
    fp_wmd = os.path.join(fp_wsp, "wiki_metadata.json")
    fp_web = os.path.join(fp_wsp, "website")
    fp_ana = os.path.join(fp_wsp, "analysis")
    fp_dmp = os.path.join(fp_osm, "wikipedia")
    # create the necessary folders
    for f in [fp_dmp, fp_wsp, fp_web, fp_ana]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # check if the data have been retrieved
    tasks = ["construction_year", "height", "use_type"]
    check = [os.path.exists(os.path.join(fp_dmp, f"{task}.json"))
             for task in tasks]
    if all(check):
        print("Wikipedia data have already been collected.")
        return

    # determine the maximum number of workers
    assert num_workers >= 0, "Number of workers must be non-negative."
    if num_workers == 0:
        max_workers = 2 ** max(int(np.log2(os.cpu_count())), 0)
    if num_workers >= 1:
        max_workers = min(os.cpu_count() - 1, num_workers)

    # metadata preparation
    if not os.path.exists(fp_wmd):
        meta = meta_preparation(processing, pqt, fp_osm, fp_wsp, fp_wmd)
    else:
        with open(fp_wmd, "r", encoding = "utf-8") as f:
            meta = json.load(f)

    # crawl the wikipedia for each building
    pool = {}
    for osm_id, data in meta.items():
        if not os.path.exists(os.path.join(fp_web, f"{osm_id}.txt")):
            temp = {"url": data["url"], "qid": data["qid"]}
            pool[osm_id] = temp
    run_wiki_tasks(wiki_crawler, pool, max_workers, fp_web)

    # analyze the retrieved text
    pool = {}
    for osm_id, data in meta.items():
        if not os.path.exists(os.path.join(fp_ana, f"{osm_id}.json")):
            temp = {"txt": os.path.join(fp_web, f"{osm_id}.txt")}
            pool[osm_id] = temp
    run_wiki_tasks(wiki_analyst, pool, max_workers, fp_ana, fp_api, fp_ins)

    # refactor the crawled data
    pool = {}
    for osm_id, data in meta.items():
        fp = os.path.join(fp_ana, f"{osm_id}.json")
        with open(fp, "r", encoding = "utf-8") as f:
            pool[osm_id] = json.load(f)
    building_confident, building_uncertain = {}, {}
    layer = QgsVectorLayer(fp_bld, "temporary", "ogr")
    total = layer.featureCount()
    for f in tqdm(layer.getFeatures(), total = total):
        if str(f["osm_id"]) in pool:
            building_confident[str(f["osm_id"])] = pool[str(f["osm_id"])]
    for i in ["building & area_of_interest", "building & land_use"]:
        fp = os.path.join(fp_wsp, f"{i}.gpkg")
        layer = QgsVectorLayer(fp, "temporary", "ogr")
        for f in tqdm(layer.getFeatures(), total = layer.featureCount()):
            # osm_id_1: building, osm_id_2: region
            osm_id_1, osm_id_2 = str(f["osm_id"]), str(f["osm_id_2"])
            if osm_id_1 in building_confident:
                continue
            if osm_id_1 not in pool and osm_id_2 in pool:
                building_uncertain[osm_id_1] = pool[osm_id_2]

    # save the refactored data
    for n in ["confident", "uncertain"]:
        fp = os.path.join(fp_dmp, f"building_{n}.json")
        data = eval(f"building_{n}")
        with open(fp, "w", encoding = "utf-8") as f:
            json.dump(data, f, ensure_ascii = False, indent = 4)


# ----------------------------------------------------------------------- #
# run wikipedia tasks
def run_wiki_tasks(worker, items, max_workers, *args):
    if len(items) == 0:
        return
    task_name = worker.__name__.replace("_", "-").capitalize()
    if max_workers <= 1:
        for osm_id, value in tqdm(items.items()):
            try:
                worker(osm_id, value, *args)
            except Exception as error:
                print(f"{task_name} failed for {osm_id}: {error}")
        return
    with ThreadPoolExecutor(max_workers = max_workers) as executor:
        futures = {
            executor.submit(worker, osm_id, value, *args): osm_id
            for osm_id, value in items.items()
        }
        for future in tqdm(as_completed(futures), total = len(futures)):
            osm_id = futures[future]
            try:
                future.result()
            except Exception as error:
                print(f"{task_name} failed for {osm_id}: {error}")


# ----------------------------------------------------------------------- #
# metadata preparation
def meta_preparation(processing, pqt, fp_osm, fp_wsp, fp_wmd):

    # initialize wikipedia data
    recorded_wiki = {}
    filtered_wiki = {}

    # copy the raw data
    for i in ["building", "area_of_interest", "land_use"]:
        fp_jsn = os.path.join(fp_osm, "osmium", f"{i}.json")
        with open(fp_jsn, "r", encoding = "utf-8") as f:
            for osm_id, info in json.load(f).items():
                if "wikipedia" in info["tags"]:
                    # filter out invalid items in the "wikipedia" tag
                    # (should contain names rather than URLs)
                    for s in ["http://", "https://"]:
                        if s in info["tags"]["wikipedia"]:
                            continue
                    # update valid tags
                    recorded_wiki[osm_id] = {
                        "url": info["tags"]["wikipedia"],
                        "qid": info["tags"].get("wikidata", None)
                    }
        if i == "building":
            filtered_wiki.update(recorded_wiki)

    # get valid OSM IDs that have Wikipedia links
    for i in ["building & area_of_interest", "building & land_use"]:
        # building-region intersection
        k = i.split(' & ')
        fp_inp = os.path.join(fp_osm, "geopackage", f"{k[0]}.gpkg")
        fp_ovl = os.path.join(fp_osm, "geopackage", f"{k[1]}.gpkg")
        fp_out = os.path.join(fp_wsp, f"{i}.gpkg")
        if not os.path.exists(fp_out):
            feedback = pqt.setup_progress_bar_feedback()
            tool = "native:intersection"
            para = {"INPUT": fp_inp, "OVERLAY": fp_ovl, "OUTPUT": fp_out}
            processing.run(tool, para, feedback = feedback)
        # filter the buildings that have Wikipedia links
        layer = QgsVectorLayer(fp_out, "temporary", "ogr")
        for f in tqdm(layer.getFeatures(), total = layer.featureCount()):
            osm_id, osm_id_2 = str(f["osm_id"]), str(f["osm_id_2"])
            if osm_id in filtered_wiki or osm_id_2 in filtered_wiki:
                continue
            if osm_id_2 in recorded_wiki:
                filtered_wiki[osm_id_2] = recorded_wiki[osm_id_2]

    # refactor the OSM IDs and their corresponding Wikipedia links
    meta = {}
    for osm_id, wiki_info in filtered_wiki.items():
        meta[osm_id] = {}
        if ":" in wiki_info["url"]:
            lang, name = wiki_info["url"].split(":", 1)
            lang = lang.replace("_", "-")
            name = name.replace(" ", "_")
            if lang.split("-")[0] not in ["en", "zh", "ja", "fr"]:
                lang = "en"
            # special cases:
            if osm_id == "426547269":
                name = name.replace("Beaulieau", "Beaulieu")
        else:
            lang = "en"
            name = wiki_info["url"].replace(" ", "_")
        meta[osm_id]["url"] = f"https://{lang}.wikipedia.org/wiki/{name}"
        meta[osm_id]["qid"] = wiki_info["qid"]
    with open(fp_wmd, "w", encoding = "utf-8") as f:
        json.dump(meta, f, ensure_ascii = False, indent = 4)

    # return
    return meta


# ----------------------------------------------------------------------- #
# crawl wikipedia
def wiki_crawler(osm_id, info, fp_web):

    # request the supplied URL, and a missing article is returned as None
    def request_webpage(request_url, params = None, allow_not_found = False):
        """Request a webpage and return the response object."""
        kwargs = {"headers": headers, "timeout": 30}
        if params is not None:
            kwargs["params"] = params
        response = requests.get(request_url, **kwargs)
        if allow_not_found and response.status_code == 404:
            return None
        response.raise_for_status()
        return response

    # wikidata to wikipedia mapping
    def wikidata_to_wikipedia(qid):
        """Convert a Wikidata ID to a list of Wikipedia links."""
        site_links = request_webpage(
            f"https://www.wikidata.org/wiki/Special:EntityData/{qid}.json",
            allow_not_found = True
        )
        if site_links is None:
            return []  # if the Wikidata page does not exist
        if qid not in site_links.json().get("entities", {}):
            return []  # if the QID is not found in the response
        site_items = site_links.json()["entities"][qid]["sitelinks"]
        wiki_links = []
        for k, v in site_items.items():
            if "wikipedia.org" in v.get("url", ""):
                wiki_links.append(v["url"])
        return wiki_links

    # clean the text by removing references and extra whitespace
    def clean_text(tag):
        text = tag.get_text(" ", strip = True)
        text = re.sub(r"\[\s*(?:\d+|[a-zA-Z]+)\s*\]", "", text)
        return re.sub(r"\s+", " ", text).strip()

    # clean the HTML content of a Wikipedia page
    def clean_wikipedia_html(html: str) -> str:
        # parse the HTML content using BeautifulSoup
        soup = BeautifulSoup(html, "html.parser")

        # infobox selectors for EN / ZH / JA / FR Wikipedia
        infobox = soup.select_one(
            "table.infobox, "
            "table.infobox_v2, "
            "table.infobox_v3, "
            "table.infobox_v4, "
            "table[class*='infobox']"
        )
        infobox_lines = []
        if infobox:
            for row in infobox.select("tr"):
                th, td = row.find("th"), row.find("td")
                if th and td:
                    key, value = clean_text(th), clean_text(td)
                    if key and value:
                        infobox_lines.append(f"{key}: {value}")
                elif th:
                    text = clean_text(th)
                    if text:
                        infobox_lines.append(text)

        # main article container
        content = (
            soup.select_one("#mw-content-text .mw-parser-output")
            or soup.select_one(".mw-parser-output")
            or soup.select_one("#mw-content-text")
        )
        article_lines = []
        if content:
            # remove non-core elements
            for tag in content.select(
                "table, script, style, noscript, figure, nav, aside, form, "
                ".thumb, .gallery, .mw-editsection, .reference, .reflist, "
                ".navbox, .sidebar, .toc, .metadata, .hatnote, .noprint"
            ):
                tag.decompose()
            stop_sections = {
                # English
                "references", "notes", "citations", "bibliography",
                "sources", "external links", "further reading", "see also",
                # Simplified Chinese
                "参考资料", "参考文献", "参考来源", "注释", "脚注",
                "外部链接", "延伸阅读", "参见", "另见",
                # Traditional Chinese
                "參考資料", "參考文獻", "參考來源", "註釋", "腳註",
                "外部連結", "延伸閱讀", "參見", "另見",
                # Japanese
                "脚注", "注釈", "出典", "参考文献",
                "関連項目", "外部リンク",
                # French
                "notes et références", "notes", "références",
                "bibliographie", "voir aussi", "articles connexes",
                "liens externes",
            }
            for tag in content.find_all(["p", "h2", "h3"]):
                text = clean_text(tag)
                if not text:
                    continue
                if tag.name in ("h2", "h3"):
                    heading = text.lower().replace("[edit]", "").strip()
                    if heading in stop_sections:
                        break
                    article_lines.append(f"\n{text}\n")
                elif len(text) >= 20:
                    article_lines.append(text)

        # combine the infobox and article lines into a single string
        parts = []
        if infobox_lines:
            parts.append("INFOBOX\n" + "\n".join(infobox_lines))
        if article_lines:
            parts.append("ARTICLE\n" + "\n\n".join(article_lines))
        # return the cleaned text
        return "\n\n".join(parts).strip()

    # get the URL and QID from the info dictionary
    url, qid = info["url"], info["qid"]
    if url is None and qid is None:
        raise ValueError(f"No Wikipedia URL or QID provided for {osm_id}.")

    # set the path to the output file
    fp_out = os.path.join(fp_web, f"{osm_id}.txt")
    if os.path.exists(fp_out):
        return

    # request the webpage
    headers = {
        "User-Agent": (
            "metropolis-grid-building-interaction/1.0 "
            "(https://github.com/pengxiang-liu/"
            "metropolis-grid-building-interaction)"
        )
    }

    # request the webpage using the provided URL
    webpages = []
    response = request_webpage(url, allow_not_found = True)
    # if the URL is valid and the page exists
    if response is not None:
        webpages.append((url, response))
    # if the URL is invalid or the page does not exist
    if len(webpages) == 0 and qid is not None:
        for new_url in wikidata_to_wikipedia(qid):
            response = request_webpage(new_url, allow_not_found = True)
            if response is not None:
                webpages.append((new_url, response))
    # if both the URL and QID failed, search for the article
    if len(webpages) == 0:
        parsed_url = urlparse(url)
        article_name = unquote(parsed_url.path.rsplit("/wiki/", 1)[-1])
        search_text = article_name.replace("_", " ").strip()
        if not parsed_url.netloc or not search_text:
            raise ValueError(f"Invalid Wikipedia article URL: {url}")
        api_url = f"{parsed_url.scheme or 'https'}://{parsed_url.netloc}/w/api.php"
        params = {
            "action": "query",
            "format": "json",
            "formatversion": 2,
            "list": "search",
            "srsearch": search_text,
            "srlimit": 3
        }
        search_response = request_webpage(api_url, params = params)
        search_results = search_response.json().get("query", {}).get("search", [])
        alternative_urls = [
            f"{parsed_url.scheme or 'https'}://{parsed_url.netloc}/wiki/"
            f"{quote(result['title'].replace(' ', '_'))}"
            for result in search_results[:3]
        ]
        if not alternative_urls:
            print(f"No Wikipedia search result found for {osm_id}: {url}")
            return
        for alternative_url in alternative_urls:
            webpages.append(
                (alternative_url, request_webpage(alternative_url))
            )
    # raise an error if no valid webpages were found
    if len(webpages) == 0:
        raise ValueError(f"No valid webpages found for {osm_id}: {url}")

    # extract the article text from the retrieved webpages
    article_texts = []
    for article_url, response in webpages:
        try:
            text = clean_wikipedia_html(response.text)
            article_texts.append(text)
        except Exception as error:
            print(f"Failed to clean Wikipedia page for {osm_id}, "
                  f"URL: {article_url}, Error: {error}")

    # join the article texts with a separator
    separator = "=" * 80
    text = f"\n\n{separator}\n\n".join(article_texts)
    # write only after the page has been fetched and parsed successfully.
    os.makedirs(fp_web, exist_ok = True)
    with open(fp_out, "w", encoding = "utf-8") as f:
        f.write(text + "\n")


# ----------------------------------------------------------------------- #
# analyze the retrieved text
def wiki_analyst(osm_id, info, fp_ana, fp_api, fp_ins, llm = "deepseek"):

    # split text into contiguous, similarly sized groups while keeping each
    # paragraph intact
    def split_into_balanced_parts(text, num_parts = 5):
        paragraphs = [
            paragraph.strip()
            for paragraph in re.split(r"(?:\r?\n\s*){2,}", text)
            if paragraph.strip()
        ]
        if not paragraphs:
            return []

        num_parts = min(num_parts, len(paragraphs))
        parts = []
        start = 0
        remaining_length = sum(map(len, paragraphs)) + 2 * (
            len(paragraphs) - 1
        )

        for part_index in range(num_parts - 1):
            remaining_parts = num_parts - part_index
            target_length = remaining_length / remaining_parts
            end = start
            current_length = 0
            max_end = len(paragraphs) - (remaining_parts - 1)

            while end < max_end:
                next_length = len(paragraphs[end])
                if current_length:
                    next_length += 2
                candidate_length = current_length + next_length
                if (
                    current_length
                    and abs(current_length - target_length)
                    <= abs(candidate_length - target_length)
                ):
                    break
                current_length = candidate_length
                end += 1

            part = "\n\n".join(paragraphs[start:end])
            parts.append(part)
            remaining_length -= len(part) + 2
            start = end

        parts.append("\n\n".join(paragraphs[start:]))
        return parts

    # read the prompt from the file
    def read_prompt(fp):
        with open(fp, "r", encoding = "utf-8") as f:
            return f.read()

    # request analysis
    def request_analysis(user_prompt):
        messages = [
            {"role": "system", "content": syst_prompt},
            {"role": "user", "content": user_prompt}
        ]
        return client.chat.completions.create(
            messages = messages,
            response_format = {"type": "json_object"},
            **request_options
        )

    # set the path
    fp_out = os.path.join(fp_ana, f"{osm_id}.json")
    if os.path.exists(fp_out):
        return

    # define the OpenAI client
    with open(fp_api, "r", encoding = "utf-8") as f:
        cfg = json.load(f)[llm]
    client = OpenAI(api_key = cfg["api_key"], base_url = cfg["base_url"])
    syst_prompt = read_prompt(fp_ins)
    user_prompt = read_prompt(info["txt"])

    # keep provider-specific options in one place so normal requests, probes,
    # and the final retry use exactly the same API configuration
    match llm:
        case "deepseek":
            request_options = {
                "model": "deepseek-flash",
                "extra_body": {"thinking": {"type": "disabled"}}
            }
        case "qwen":
            request_options = {
                "model": "qwen3.8-flash",
                "extra_body": {"enable_thinking": False}
            }
        case _:
            raise ValueError(f"Unsupported LLM provider: {llm}")

    # A 400 response can be caused by a specific paragraph. Probe five
    # balanced paragraph groups, discard only groups that also return 400,
    # then analyze the combined accepted source text once more.
    try:
        response = request_analysis(user_prompt)
    except BadRequestError as initial_error:
        parts = split_into_balanced_parts(user_prompt)
        accepted_parts = []
        for part in parts:
            try:
                request_analysis(part)
            except BadRequestError:
                pass
            else:
                accepted_parts.append(part)
        if not accepted_parts:
            raise initial_error
        response = request_analysis("\n\n".join(accepted_parts))

    # extract the data from the response
    data = json.loads(response.choices[0].message.content)
    keys = ["construction_year", "height", "use_type"]
    if not all(k in data for k in keys):
        raise ValueError(f"Missing keys for {osm_id}")

    # write the data to the output file
    os.makedirs(fp_ana, exist_ok = True)
    with open(fp_out, "w", encoding = "utf-8") as f:
        json.dump(data, f, ensure_ascii = False, indent = 4)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--num_workers", type = int, default = 4,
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
        crawl_wikipedia(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
