# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script downloads the real estate information from Anjuke.
"""

import os
import re
import configparser
import argparse
import tempfile
import unicodedata
import time
import json
import numpy as np
import geopandas as gpd

from bs4 import BeautifulSoup
from pyproj import Geod
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
from urllib.parse import urlencode, urlsplit, parse_qs
from playwright.sync_api import (
    sync_playwright,
    TimeoutError as PlaywrightTimeoutError
)

# Inspect visible content rather than scripts, which may mention CAPTCHA
# even on normal pages. Require results or an explicit empty result.
_COMMUNITY_PAGE_STATE = r"""({url, readyOnly}) => {
    const text = document.body ? document.body.innerText : '';
    const current = new URL(location.href);
    const target = new URL(url);
    const blockedMessages = [
        '安全验证', '人机验证', '访问验证', '滑动验证', '拖动滑块',
        '访问过于频繁', '访问异常', '访问受限', '完成验证后'
    ];
    const blocked = /captcha|verify|waf/i.test(
        current.hostname + current.pathname
    ) || blockedMessages.some(message => text.includes(message));
    if (blocked) return readyOnly ? false : 'blocked';

    const visible = element => element.getClientRects().length > 0;
    const results = [...document.querySelectorAll(
        '.li-itemmod, .community-item, a[href*="/community/view/"]'
    )].some(visible);
    const emptyMessages = [
        '暂无相关小区', '没有找到相关小区', '未找到相关小区',
        '没有找到符合条件', '暂无搜索结果'
    ];
    const empty = emptyMessages.some(message => text.includes(message));
    const ready = current.hostname === target.hostname
        && current.pathname.replace(/\/$/, '') === '/community'
        && current.searchParams.get('kw') === target.searchParams.get('kw')
        && (results || empty);
    return ready ? 'ready' : false;
}"""


# progressively relax community names without dropping geographic qualifiers
_COMMUNITY_PARTITION_SUFFIX = re.compile(
    r"(?:[-_·—]*(?:"
    r"[东西南北中](?:[东西南北])?(?:[0-9一二三四五六七八九十百零〇两]+)?区"
    r"|第?[0-9一二三四五六七八九十百零〇两]+(?:期|区|组团)"
    r"|[A-Za-z](?:区|组团)"
    r"))+$"
)


# ----------------------------------------------------------------------- #
# main function
def crawl_anjuke(config, args):

    # get the argument
    city = args.city
    num_workers = args.num_workers
    # set the path
    fp_wsp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "anjuke", city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_osm = os.path.join(fp_dir, "collection", "osm")
    fp_pkg = os.path.join(fp_osm, "geopackage", "land_use.gpkg")
    fp_dmp = os.path.join(fp_dir, "collection", "estate")
    fp_out = os.path.join(fp_dmp, "anjuke.json")
    for f in [fp_wsp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print(f"Anjuke data already exists for {city}.")
        return

    # determine the maximum number of workers
    assert num_workers >= 0, "Number of workers must be non-negative."
    if num_workers == 0:
        max_workers = 2 ** max(int(np.log2(os.cpu_count() / 2)), 0)
    if num_workers >= 1:
        max_workers = min(os.cpu_count() - 1, num_workers)
    
    # read the geopackage file
    df_pkg = gpd.read_file(fp_pkg).to_crs(epsg = 4326)
    info = {}
    for _, row in df_pkg.iterrows():
        if row["fclass"] in ["residential"] and row["name"] != "":
            info[row["osm_id"]] = {
                "name": row["name"],
                "geom": row[df_pkg.geometry.name]
            }
    # crawl the html pages
    for osm_id, item in tqdm(info.items(), total = len(info)):
        fp_htm = os.path.join(fp_wsp, f"{osm_id}.html")
        if not os.path.exists(fp_htm):
            crawl_webpage(city, item["name"], fp_htm)
    
    # parse the html pages and save the data
    data = {}
    if max_workers == 1:
        for osm_id, item in tqdm(info.items(), total = len(info)):
            fp_htm = os.path.join(fp_wsp, f"{osm_id}.html")
            name, geom = item["name"], item["geom"]
            data[osm_id] = parse_webpage(name, geom, fp_htm)
    else:
        osm_ids = list(info)
        names = [info[i]["name"] for i in osm_ids]
        geoms = [info[i]["geom"] for i in osm_ids]
        paths = [os.path.join(fp_wsp, f"{i}.html") for i in osm_ids]
        with ProcessPoolExecutor(max_workers = num_workers) as executor:
            results = executor.map(parse_webpage, names, geoms, paths)
            for osm_id, result in tqdm(
                zip(osm_ids, results), total = len(osm_ids)
            ):
                data[osm_id] = result

    # save the data
    with open(fp_out, "w") as f:
        json.dump(data, f, ensure_ascii = False, indent = 4)


# ----------------------------------------------------------------------- #
# crawl the real estate information
def crawl_webpage(city, name, fp_htm, *, headless = None,
                  timeout = 30000, verification_timeout = 180000,
                  max_retries = 3, min_delay = 3, user_data_dir = None):
    """Save rendered search HTML; raise if verification remains unresolved.

    headless=None opens a window only for manual verification; True/False
    forces hidden/visible mode. Reuse the persistent profile sequentially.
    Timeouts are in milliseconds; min_delay is in seconds.
    """
    _validate_crawl_options(
        city, name, headless, timeout, verification_timeout,
        max_retries, min_delay
    )

    query = urlencode({"kw": name.strip()})
    url = f"https://{city.strip().lower()}.anjuke.com/community/?{query}"
    fp_htm = os.path.abspath(fp_htm)
    directory = os.path.dirname(fp_htm)
    os.makedirs(directory, exist_ok = True)
    if user_data_dir is None:
        user_data_dir = os.path.join(directory, ".anjuke-browser")

    with sync_playwright() as playwright:
        modes = [True, False] if headless is None else [headless]
        cookies = []
        for browser_headless in modes:
            with _community_browser(
                playwright, user_data_dir, browser_headless, cookies
            ) as context:
                page = (
                    context.pages[0] if context.pages else context.new_page()
                )
                state = _load_community_page(
                    page, url, timeout, max_retries, min_delay
                )
                if state == "blocked":
                    if headless is None and browser_headless:
                        cookies = context.cookies()
                        print(
                            f"Anjuke verification required for {name}; "
                            "opening a browser for manual completion."
                        )
                        # Close before reopening: a profile cannot be shared
                        # by two running browser processes.
                        continue
                    _complete_community_verification(
                        page, url, name, browser_headless, verification_timeout
                    )
                html = _read_community_html(page, url)
                _save_html(html, fp_htm)
                return


# ----------------------------------------------------------------------- #
# parse the real estate information
def parse_webpage(name, geom, fp_htm, max_distance = 1500) -> str:
    """Return the matched completion year as "YYYY", "YYYY-YYYY", or "".

    Prefer nearby WGS84 candidates within max_distance metres; otherwise
    match unlocated names. Try strict names before nearby-only fallbacks,
    preserving explicit qualifiers. Aggregate years at the first matching
    level; missing years do not trigger fallback.
    """
    target = _community_name_keys(name) if isinstance(name, str) else ()
    centroid = None if geom is None or geom.is_empty else geom.centroid
    geod = Geod(ellps = "WGS84")
    with open(fp_htm, encoding = "utf-8") as source:
        soup = BeautifulSoup(source, "html.parser")

    unlocated, nearby, labeled_nearby, addressed_nearby = [], [], [], []
    # A list-cell may contain several communities; li-info is per community.
    for item in soup.select(".li-info"):
        year = item.select_one(".year")
        match = None if year is None else re.fullmatch(
            r"\s*([12]\d{3})\s*年\s*竣工\s*",
            unicodedata.normalize("NFKC", year.get_text())
        )
        year = int(match.group(1)) if match else None
        title = item.select_one(".li-community-title")
        keys = _community_name_keys(title.get_text() if title else "")
        candidate = (keys, year)
        distance = _community_distance(item, centroid, geod)
        if distance is None:
            unlocated.append(candidate)
        elif distance <= max_distance:
            nearby.append(candidate)
            district, address = _community_location(item)
            labeled_nearby.append((keys, year, district))
            addressed_nearby.append((keys, year, address))

    pool = nearby if nearby else unlocated
    years = _match_community_names(target, pool)
    if years is None and nearby and target:
        years = _match_community_labels(target[0], labeled_nearby)
    if years is None and nearby and target:
        years = _match_community_aliases(target[0], nearby)
    if years is None and nearby and target:
        years = _match_community_details(target[0], addressed_nearby)
    return _format_community_years(years or [])


# ----------------------------------------------------------------------- #
# keep stronger name matches even when their years are missing
def _match_community_names(target, candidates):
    for level, key in enumerate(target):
        # Do not match names made up entirely of partition markers.
        if not key or (level == 2 and len(key) < 2):
            continue
        years = [
            year for keys, year in candidates
            if keys[level] == key and (
                level != 2 or _community_partitions_match(target[0], keys[0])
            )
        ]
        if years:
            return years
    return None


# ----------------------------------------------------------------------- #
# read the district from the structured district - area - address field
def _community_location(item):
    for field in item.select(".props span"):
        parts = re.split(
            r"\s+-\s+", field.get_text(" ", strip = True), maxsplit = 2
        )
        if len(parts) == 3:
            return tuple(
                unicodedata.normalize("NFKC", part).strip()
                for part in (parts[0], parts[2])
            )
    return "", ""


# ----------------------------------------------------------------------- #
# relax only known trailing labels on geographically verified candidates
def _match_community_labels(name, candidates):
    target = _community_name_keys(name)[1].removesuffix("小区")
    if len(target) < 2:
        return None
    years = []
    for keys, year, district in candidates:
        candidate = keys[0].removesuffix("小区").translate(
            str.maketrans("[]【】", "()()")
        )
        while candidate:
            key = _community_name_keys(candidate)[1].removesuffix("小区")
            if key == target:
                years.append(year)
                break
            label = re.search(r"\(([^()]*)\)$", candidate)
            if label is None:
                break
            qualifier = label.group(1)
            if not qualifier or qualifier not in {
                "公寓住宅", "别墅", "商住楼", district
            }:
                break
            # Never remove qualifiers from the target: an explicit district,
            # property type or phase must still be present in the candidate.
            candidate = candidate[:label.start()]
    return years or None


# ----------------------------------------------------------------------- #
# keep explicit target partitions instead of collapsing conflicting suffixes
def _community_partitions_match(target, candidate):
    target = _COMMUNITY_PARTITION_SUFFIX.search(_community_alias_key(target))
    if target is None:
        return True
    candidate = _COMMUNITY_PARTITION_SUFFIX.search(
        _community_alias_key(candidate)
    )
    if candidate is None:
        return False
    return target.group().replace("第", "") == candidate.group().replace("第", "")


# ----------------------------------------------------------------------- #
# relax spelling only after geographic filtering and stronger name matching
def _match_community_aliases(name, candidates):
    target = _community_alias_key(name)
    if not target:
        return None
    aliases = [(_community_alias_key(keys[0]), year)
               for keys, year in candidates]
    years = [year for key, year in aliases if key == target]
    if years:
        return years
    # Allow leading brand/name additions, not arbitrary substring matches.
    # Four shared characters and a short prefix avoid generic short names.
    years = []
    for key, year in aliases:
        shorter, longer = sorted((target, key), key = len)
        if (len(shorter) >= 4 and 0 < len(longer) - len(shorter) <= 6
                and longer.endswith(shorter)):
            years.append(year)
    return years or None


# ----------------------------------------------------------------------- #
# retain partition identifiers when omitting an interior property descriptor
def _community_interior_key(name):
    key = _community_alias_key(name).removesuffix("小区")
    partition = _COMMUNITY_PARTITION_SUFFIX.search(key)
    if partition is not None:
        base = key[:partition.start()]
        if base.endswith("公寓") and len(base) > 3:
            key = base[:-2] + key[partition.start():]
    return key


# ----------------------------------------------------------------------- #
# recognize one short insertion between two meaningful name anchors
def _community_interior_names_match(name, candidate):
    # Bracketed districts/property labels must not become inserted name text.
    def labels(value):
        return {
            _community_alias_key(label)
            for label in re.findall(
                r"[\(\[【]([^()\[\]【】]*)[\)\]】]",
                unicodedata.normalize("NFKC", value)
            )
            if not _COMMUNITY_PARTITION_SUFFIX.fullmatch(
                _community_alias_key(label)
            )
        }

    if labels(name) != labels(candidate):
        return False
    cores, partitions, properties = [], [], []
    for value in (name, candidate):
        key = _community_interior_key(value)
        partition = _COMMUNITY_PARTITION_SUFFIX.search(key)
        partitions.append(partition.group() if partition else "")
        if partition:
            key = key[:partition.start()]
        property_type = re.search(r"(?:公寓住宅|公寓|别墅|商住楼|住宅)$", key)
        properties.append(property_type.group() if property_type else "")
        if property_type:
            key = key[:property_type.start()]
        cores.append(key)
    if partitions[0] != partitions[1] or properties[0] != properties[1]:
        return False

    # Numbered addresses/buildings need exact names, not interior expansion.
    if any(re.search(r"\d", core) for core in cores):
        return False
    shorter, longer = sorted(cores, key = len)
    extra = len(longer) - len(shorter)
    if not 0 < extra <= 6:
        return False
    # A generic property suffix alone is not a meaningful shared ending.
    # Require at least two characters on each side of one Chinese insertion.
    return any(
        longer.startswith(shorter[:split])
        and longer.endswith(shorter[split:])
        and re.fullmatch(r"[\u4e00-\u9fff]+", longer[split:split + extra])
        is not None
        for split in range(2, len(shorter) - 1)
    )


# ----------------------------------------------------------------------- #
# use unambiguous name expansions or addresses after stronger matches fail
def _match_community_details(name, candidates):
    target = _community_interior_key(name)
    years = [
        year for keys, year, _ in candidates
        if target and _community_interior_key(keys[0]) == target
    ]
    if years:
        return years

    matches = {}
    for keys, year, _ in candidates:
        if _community_interior_names_match(name, keys[0]):
            key = _community_interior_key(keys[0])
            matches.setdefault(key, []).append(year)
    # Several possible expanded names are ambiguous, even with missing years.
    if matches:
        return next(iter(matches.values())) if len(matches) == 1 else []

    # Do not collapse number ranges, phases, or unspecified road addresses.
    address = _community_name_keys(name)[0].removesuffix("小区")
    if not re.fullmatch(r"[\u4e00-\u9fffA-Za-z·]+(?:路|街|道|巷)\d+(?:弄|号)", address):
        return None
    matches = {}
    for keys, year, location in candidates:
        addresses = {
            "".join(part.split())
            for part in re.split(r"[,，、;；]", location)
        }
        if address in addresses and keys[1]:
            matches.setdefault(keys[1], []).append(year)
    # Different community titles at one address require disambiguation.
    if len(matches) == 1:
        return next(iter(matches.values()))
    return None


# ----------------------------------------------------------------------- #
# normalize common written variants without discarding geographic qualifiers
def _community_alias_key(name):
    key = _community_name_keys(name)[1].casefold()
    key = key.translate(str.maketrans(
        "臺裏裡號區園樓棟東華國龍鳳灣", "台里里号区园楼栋东华国龙凤湾"
    ))
    key = re.sub(r"[-_—–]", "", key)
    key = re.sub(
        r"[零〇一二三四五六七八九十百两壹贰貳叁參肆伍陆陸柒捌玖拾佰]+"
        r"(?=号|期|区|楼|栋)",
        _community_number, key
    )
    return re.sub(r"第(?=\d+(?:期|区|组团))", "", key)


# ----------------------------------------------------------------------- #
# convert Chinese numerals used in numbered community/address suffixes
def _community_number(match):
    text = match.group().translate(str.maketrans({
        "壹": "一", "贰": "二", "貳": "二", "叁": "三", "參": "三",
        "肆": "四", "伍": "五", "陆": "六", "陸": "六", "柒": "七",
        "捌": "八", "玖": "九", "拾": "十", "佰": "百"
    }))
    digits = dict(zip("零〇一二三四五六七八九两", (0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 2)))
    if "十" not in text and "百" not in text:
        return "".join(str(digits[char]) for char in text)
    total, number = 0, 0
    for char in text:
        if char in digits:
            number = digits[char]
        else:
            total += (number or 1) * {"十": 10, "百": 100}[char]
            number = 0
    return str(total + number)


# ----------------------------------------------------------------------- #
# measure map coordinates against the centroid in metres
def _community_distance(item, centroid, geod):
    if centroid is None or centroid.is_empty:
        return None
    for link in item.select('a[href*="/map/"]'):
        try:
            query = parse_qs(urlsplit(link["href"]).query)
            lat = float(query["l1"][0])
            lon = float(query["l2"][0])
        except (KeyError, IndexError, ValueError):
            continue
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            continue
        _, _, distance = geod.inv(centroid.x, centroid.y, lon, lat)
        if np.isfinite(distance):
            return distance
    return None


# ----------------------------------------------------------------------- #
# format known years while preserving missing-data semantics
def _format_community_years(years):
    known = sorted({year for year in years if year is not None})
    if not known:
        return ""
    if len(known) == 1:
        return str(known[0])
    return f"{known[0]}-{known[-1]}"


# ----------------------------------------------------------------------- #
# normalize the name into three progressively relaxed keys
def _community_name_keys(name):
    exact = "".join(unicodedata.normalize("NFKC", name).split())
    # Preserve bracket contents: 花园(海淀) must not become 花园.
    punctuation = exact.translate(str.maketrans("", "", "()[]【】·")).casefold()
    base = _COMMUNITY_PARTITION_SUFFIX.sub("", punctuation)
    return exact, punctuation, base


# ----------------------------------------------------------------------- #
# validate crawl arguments before creating files or launching a browser
def _validate_crawl_options(city, name, headless, timeout,
                            verification_timeout, max_retries, min_delay):
    if not isinstance(city, str) or not city.strip():
        raise ValueError("city must be a non-empty Anjuke city subdomain")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty real estate name")
    if headless is not None and not isinstance(headless, bool):
        raise ValueError("headless must be None, True or False")
    if (
        max_retries < 1 or timeout <= 0
        or verification_timeout <= 0 or min_delay < 0
    ):
        raise ValueError("Invalid retry, timeout or delay settings")


# ----------------------------------------------------------------------- #
# close each browser before another mode reuses the same profile
@contextmanager
def _community_browser(playwright, user_data_dir, headless, cookies):
    context = playwright.chromium.launch_persistent_context(
        user_data_dir = os.fspath(user_data_dir),
        headless = headless,
        locale = "zh-CN",
        timezone_id = "Asia/Shanghai",
        viewport = {"width": 1366, "height": 900}
    )
    try:
        if cookies:
            # Session cookies may not survive a browser restart.
            context.add_cookies(cookies)
        yield context
    finally:
        context.close()


# ----------------------------------------------------------------------- #
# wait for search results or a verification page
def _wait_for_community_state(page, url, timeout, ready_only = False):
    state = page.wait_for_function(
        _COMMUNITY_PAGE_STATE,
        arg = {"url": url, "readyOnly": ready_only},
        timeout = timeout
    )
    try:
        return state.json_value()
    finally:
        state.dispose()


# ----------------------------------------------------------------------- #
# load the page with pacing and bounded retries
def _load_community_page(page, url, timeout, max_retries, min_delay):
    for attempt in range(max_retries):
        # Apply pacing even between separate crawl_webpage calls.
        delay = min_delay
        if attempt > 0:
            delay = max(min_delay, 5 * 2 ** (attempt - 1))
        time.sleep(delay)

        try:
            response = page.goto(
                url, wait_until = "domcontentloaded", timeout = timeout
            )
            if response is None:
                raise RuntimeError(f"No navigation response for {url}")
            status = response.status
            if status in (403, 429):
                raise RuntimeError(
                    f"Anjuke restricted access (HTTP {status}): {url}. "
                    "Stop and retry later; no HTML was saved."
                )
            if status >= 500 and attempt + 1 < max_retries:
                continue
            if status >= 400:
                raise RuntimeError(
                    f"Anjuke returned HTTP {status}: {url}"
                )
            return _wait_for_community_state(page, url, timeout)
        except PlaywrightTimeoutError as error:
            if attempt + 1 < max_retries:
                continue
            raise RuntimeError(
                f"Community search did not load after {max_retries} "
                f"attempts: {url}. No HTML was saved."
            ) from error


# ----------------------------------------------------------------------- #
# let the user complete verification without retrying the request
def _complete_community_verification(page, url, name, headless, timeout):
    if headless:
        raise RuntimeError(
            f"Anjuke verification required: {url}. "
            "Run with headless=None (automatic) or headless=False "
            "to complete it manually."
        )
    print(
        f"Anjuke verification required for {name}. Complete it in the "
        f"browser within {timeout / 1000:g} seconds; "
        "the download will resume automatically."
    )
    page.bring_to_front()
    try:
        _wait_for_community_state(
            page, url, timeout, ready_only = True
        )
    except PlaywrightTimeoutError as error:
        raise RuntimeError(
            f"Anjuke verification was not completed: {url}. "
            "No HTML was saved."
        ) from error


# ----------------------------------------------------------------------- #
# validate and serialize the page in the same JavaScript task
def _read_community_html(page, url):
    # A late redirect must not save a CAPTCHA as a search result.
    script = """args => {
        if ((%s)(args) !== 'ready') return null;
        const serializer = new XMLSerializer();
        const doctype = document.doctype
            ? serializer.serializeToString(document.doctype)
            : '';
        return doctype + document.documentElement.outerHTML;
    }""" % _COMMUNITY_PAGE_STATE
    html = page.evaluate(script, {"url": url, "readyOnly": True})
    if html is None:
        raise RuntimeError(f"Anjuke page changed before saving: {url}")
    return html


# ----------------------------------------------------------------------- #
# atomically save HTML so interrupted writes are not treated as complete
def _save_html(html, fp_htm):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode = "w", encoding = "utf-8",
            dir = os.path.dirname(fp_htm),
            prefix = ".anjuke-", suffix = ".tmp", delete = False
        ) as output:
            temporary = output.name
            output.write(html)
        os.replace(temporary, fp_htm)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.remove(temporary)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Beijing",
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

    # main function
    if args.city in ["Beijing", "Shanghai"]:
        crawl_anjuke(config, args)
    else:
        print(f"Anjuke does not support in {args.city}.")