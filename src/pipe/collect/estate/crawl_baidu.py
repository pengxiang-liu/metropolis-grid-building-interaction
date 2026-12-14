# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script downloads the real estate information from Baidu.
"""

import os
import configparser
import argparse
import shutil
import tempfile
import re
import json
import unicodedata
import numpy as np
import geopandas as gpd

from tqdm import tqdm
from time import monotonic, sleep
from threading import Lock
from bs4 import BeautifulSoup
from openai import OpenAI
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import current_process
from playwright.sync_api import (
    sync_playwright, Error as PlaywrightError,
    TimeoutError as PlaywrightTimeoutError
)
from urllib.parse import (
    parse_qs, urlencode, urljoin, urlsplit, urlunsplit
)


_BAIKE_CONTENT = (
    '.lemma-summary, .basic-info, .J-summary, .J-basic-info, '
    '[class*="lemmaSummary"], [class*="basicInfo"]'
)
_BAIKE_POLYSEMY_LINKS = (
    'a[href*="fromModule=disambiguation"], '
    '[class*="polysemant"] a[href*="/item/"], '
    '[class*="Polysemant"] a[href*="/item/"]'
)
_BAIKE_READY = r"""() => {
    const text = document.body ? document.body.innerText : '';
    if (/captcha|verify|wappass/i.test(
        location.hostname + location.pathname
    )
        || /百度安全验证|请完成安全验证|访问过于频繁|访问异常/.test(text)) {
        return 'blocked';
    }
    const content = document.querySelector(
        '.lemma-summary, .basic-info, .J-summary, .J-basic-info, '
        + '[class*="lemmaSummary"], [class*="basicInfo"]'
    );
    if (location.pathname.startsWith('/item/')
        && document.querySelector('h1')
        && content && content.innerText.trim()) {
        return 'article';
    }
    if (document.querySelector(
        'a[href*="fromModule=disambiguation"], '
        + '[class*="polysemant"] a[href*="/item/"], '
        + '[class*="Polysemant"] a[href*="/item/"]'
    )) return 'polysemy';
    if (document.querySelector(
        '.search-list a[href*="/item/"], '
        + '.search-result a[href*="/item/"], a.result-title, '
        + 'a[href*="fromModule=search-result_lemma"]'
    )) return 'results';
    // A missing exact entry can still have related results.
    if (/相关词条\s*约?\s*[1-9]\d*\s*个/.test(text)) return false;
    if (/您访问的页面不存在|词条不存在|尚未收录|没有找到|未找到相关|暂无搜索结果/.test(text)) {
        return 'empty';
    }
    return false;
}"""


# ----------------------------------------------------------------------- #
# main function
def crawl_baidu(config, args):

    # get the argument
    city = args.city
    num_workers = args.num_workers
    # set the path
    fp_wsp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "baidu", city)
    fp_ins = os.path.join(config.get("path", "src"), "prompt", "baidu.txt")
    fp_api = os.path.join(config.get("path", "res"), "private", "api.json")
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_bbr = os.path.join(fp_wsp, ".baike-browser")
    fp_osm = os.path.join(fp_dir, "collection", "osm")
    fp_pkg = os.path.join(fp_osm, "geopackage", "land_use.gpkg")
    fp_dmp = os.path.join(fp_dir, "collection", "estate")
    fp_out = os.path.join(fp_dmp, "baidu.json")
    fp_tmp = os.path.join(fp_dmp, "baidu.partial.json")
    for directory in (fp_wsp, fp_dmp):
        os.makedirs(directory, exist_ok = True)
    if os.path.exists(fp_out):
        print(f"Baidu data already exists for {city}.")
        return

    # determine the maximum number of workers
    assert num_workers >= 0, "Number of workers must be non-negative."
    cpu_count = os.cpu_count() or 1
    if num_workers == 0:
        max_workers = 2 ** max(int(np.log2(cpu_count / 2)), 0)
    if num_workers >= 1:
        max_workers = min(max(cpu_count - 1, 1), num_workers)

    # only names and IDs are needed for crawling.
    info = {
        str(row["osm_id"]): row["name"]
        for _, row in gpd.read_file(fp_pkg).iterrows()
        if row["fclass"] in ["commercial", "retail"] and row["name"] != ""
    }
    try:
        for osm_id, name in tqdm(info.items(), total = len(info)):
            fp_txt = os.path.join(fp_wsp, f"{osm_id}.txt")
            if not os.path.exists(fp_txt):
                crawl_webpage(city, name, fp_txt)
    finally:
        if os.path.exists(fp_bbr):
            shutil.rmtree(fp_bbr)

    # Resume from one checkpoint, including completed empty-string results.
    data = {}
    if os.path.exists(fp_tmp):
        with open(fp_tmp, "r", encoding = "utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(f"Invalid Baidu checkpoint: {fp_tmp}")

    # Serialize checkpoint writes so concurrent results cannot overwrite
    # each other. Save inside each worker even if another worker fails.
    checkpoint_lock = Lock()

    def parse_and_save(osm_id, name):
        fp_txt = os.path.join(fp_wsp, f"{osm_id}.txt")
        result = parse_webpage(city, name, fp_api, fp_ins, fp_txt)
        with checkpoint_lock:
            updated = {**data, **result}
            _save_baike_text(
                json.dumps(updated, ensure_ascii = False, indent = 4), fp_tmp
            )
            data.update(result)

    pending = {
        osm_id: name for osm_id, name in info.items() if osm_id not in data
    }
    if max_workers == 1:
        for osm_id, name in tqdm(pending.items(), total = len(pending)):
            parse_and_save(osm_id, name)
    else:
        with ThreadPoolExecutor(max_workers = max_workers) as executor:
            futures = [
                executor.submit(parse_and_save, osm_id, name)
                for osm_id, name in pending.items()
            ]
            for future in tqdm(as_completed(futures), total = len(futures)):
                future.result()

    # Restore source order and exclude IDs no longer present in the input.
    data = {osm_id: data[osm_id] for osm_id in info}
    _save_baike_text(
        json.dumps(data, ensure_ascii = False, indent = 4), fp_out
    )
    # Remove the checkpoint only after a successful final write.
    if os.path.exists(fp_tmp):
        os.remove(fp_tmp)


# ----------------------------------------------------------------------- #
# search Baidu Baike and save a matching rendered article
def crawl_webpage(city, name, fp_txt, *, headless = None,
                  timeout = 30000, max_results = 5, min_delay = 5,
                  user_data_dir = None,
                  verification_timeout = 180000):
    """Save matching Baike pages as labeled UTF-8 text using Chromium.

    Prefer an exact name/city match; otherwise save the first of the top
    three results with highlighted-name coverage above 80%. Direct polysemy
    pages expand all meanings. Return a URL or a list of URLs on success.
    No match or search code 1001 writes an empty file and returns None;
    other request failures raise.

    Timeouts are in milliseconds; min_delay is in seconds. headless=None
    opens a window only for verification. user_data_dir stores the profile.
    """
    city, name = _validate_baike_options(
        city, name, headless, timeout, max_results, min_delay
    )
    if verification_timeout <= 0:
        raise ValueError("verification_timeout must be positive")
    if user_data_dir is None:
        user_data_dir = os.path.join(
            os.path.dirname(os.path.abspath(fp_txt)), ".baike-browser",
            current_process().name
        )
    with sync_playwright() as playwright:
        with _BaikeBrowser(
            playwright, user_data_dir, headless,
            timeout, min_delay, verification_timeout
        ) as browser:
            try:
                exact, related = _find_baike_articles(
                    browser.load, city, name, max_results
                )
            except _BaikeSearchError as error:
                if str(error.code) != "1001":
                    raise
                print(
                    "Baidu Baike sensitive-word response "
                    f"for {city} {name}; "
                    "saving an empty result."
                )
                exact, related = None, []
    if exact is not None:
        url, soup = exact
        text = f"精确匹配\n{'=' * 25}\n" + _extract_baike_text(soup)
        _save_baike_text(text, fp_txt)
        return url
    if related:
        return _save_related_baike_texts(related, fp_txt)
    _save_baike_text("", fp_txt)
    return None


# ----------------------------------------------------------------------- #
# parse the saved text
def parse_webpage(city, name, fp_api, fp_ins, fp_txt, llm = "deepseek"):
    """Return {osm_id: completion_year} for a cached <osm_id>.txt file.

    Values are YYYY, YYYY-YYYY, or an empty string for insufficient evidence.
    API failures and invalid model responses raise instead of being cached
    as unknown construction dates.
    """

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

    # Keep provider-specific options in one place.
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

    osm_id = os.path.splitext(os.path.basename(fp_txt))[0]
    text = read_prompt(fp_txt)
    if not text.strip():
        return {osm_id: ""}
    syst_prompt = read_prompt(fp_ins)
    user_prompt = json.dumps({
        "osm_id": osm_id,
        "city": city,
        "building_name": name,
        "baidu_baike_text": text
    }, ensure_ascii = False)

    with open(fp_api, "r", encoding = "utf-8") as f:
        cfg = json.load(f)[llm]
    with OpenAI(api_key = cfg["api_key"], base_url = cfg["base_url"]) as client:
        response = request_analysis(user_prompt)

    if not response.choices or response.choices[0].finish_reason != "stop":
        raise ValueError(f"Incomplete Baidu analysis for {osm_id}")
    content = response.choices[0].message.content
    if not content:
        raise ValueError(f"Empty Baidu analysis for {osm_id}")
    data = json.loads(content)
    if not isinstance(data, dict) or set(data) != {osm_id}:
        raise ValueError(f"Unexpected OSM ID or fields for {osm_id}")
    year = data[osm_id]
    if not isinstance(year, str) or (
        year and not re.fullmatch(r"[0-9]{4}(?:-[0-9]{4})?", year)
    ):
        raise ValueError(f"Invalid completion year for {osm_id}: {year!r}")
    if year:
        years = [int(value) for value in year.split("-")]
        if min(years) == 0 or years[0] > years[-1]:
            raise ValueError(f"Invalid completion year for {osm_id}: {year!r}")
    return data


# ----------------------------------------------------------------------- #
# distinguish verification from network, timeout and other HTTP failures
class _BaikeVerificationRequired(RuntimeError):
    pass


# ----------------------------------------------------------------------- #
# HTTP 200 can still carry a search API business error
class _BaikeSearchError(RuntimeError):
    def __init__(self, url, code, message):
        self.code = code
        super().__init__(
            f"Baidu Baike search API error {code}: {message} ({url})"
        )


# ----------------------------------------------------------------------- #
# switch modes only for verification and preserve session cookies/cache
class _BaikeBrowser:
    def __init__(self, playwright, user_data_dir, headless,
                 timeout, min_delay, verification_timeout):
        self.playwright = playwright
        self.user_data_dir = os.fspath(user_data_dir)
        self.headless = headless
        self.timeout = timeout
        self.min_delay = min_delay
        self.verification_timeout = verification_timeout
        self.context = None
        self.cache = {}

    def __enter__(self):
        self._switch(self.headless is not False)
        return self

    def __exit__(self, *exc):
        if self.context is not None:
            self.context.close()

    def _switch(self, headless):
        cookies = []
        if self.context is not None:
            cookies = self.context.cookies()
            # A persistent profile must never be open in two browsers.
            self.context.close()
            self.context = None
        self.context = self.playwright.chromium.launch_persistent_context(
            user_data_dir = self.user_data_dir,
            headless = headless, locale = "zh-CN",
            timezone_id = "Asia/Shanghai"
        )
        try:
            if cookies:
                self.context.add_cookies(cookies)
            self.page = (
                self.context.pages[0] if self.context.pages
                else self.context.new_page()
            )
            self.browser_headless = headless
        except BaseException:
            self.context.close()
            self.context = None
            raise

    def _load(self, url):
        if url not in self.cache:
            # Pace the first request too, including between buildings.
            if self.min_delay:
                self.page.wait_for_timeout(self.min_delay * 1000)
            state, soup = _load_baike_page(
                self.page, url, self.timeout,
                verification_timeout = (
                    0 if self.browser_headless
                    else self.verification_timeout
                )
            )
            self.cache[url] = state, self.page.url, soup
        return self.cache[url]

    def load(self, url):
        try:
            return self._load(url)
        except _BaikeVerificationRequired:
            if self.headless is not None:
                raise
        print(
            "Baidu Baike verification required; opening a browser window."
        )
        self._switch(False)
        try:
            # Keep the recovered page in cache; do not request it again.
            return self._load(url)
        finally:
            # Optional unavailable meanings may be skipped by the caller.
            # Even then, subsequent requests must not keep a window open.
            self._switch(True)


# ----------------------------------------------------------------------- #
# validate options and normalize names before opening a browser
def _validate_baike_options(
    city, name, headless, timeout, max_results, min_delay
):
    if not isinstance(city, str) or not city.strip():
        raise ValueError("city must be a non-empty city name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty building name")
    if (timeout <= 0 or min_delay < 0
            or (headless is not None and not isinstance(headless, bool))):
        raise ValueError("Invalid timeout, delay or headless setting")
    if (isinstance(max_results, bool) or not isinstance(max_results, int)
            or max_results < 1):
        raise ValueError("max_results must be a positive integer")

    city = {"beijing": "北京", "shanghai": "上海"}.get(
        city.strip().casefold(), city.strip()
    ).removesuffix("市")
    if not city:
        raise ValueError("city must contain a city name")
    name = name.strip()
    if not _baike_key(name, city):
        raise ValueError("name must contain a building name")
    return city, name


# ----------------------------------------------------------------------- #
# prefer an exact article, otherwise use the top three related results
def _find_baike_articles(load, city, name, max_results):
    qualified = name if name.startswith(city) else city + name
    ranking_selected = False
    last_error = None
    for query in dict.fromkeys([qualified, name]):
        try:
            state, url, soup = _load_baike_search(load, query)
            if state == "article":
                if _baike_matches(soup, url, city, name):
                    return (url, soup), []
                state, url, soup = _load_baike_search(
                    load, query, results = True
                )
        except PlaywrightTimeoutError as error:
            last_error = error
            continue
        if state == "polysemy":
            return None, _load_related_baike_articles(
                load, _baike_candidates(soup, url, polysemy = True),
                allow_unavailable = True
            )
        if state != "results":
            continue

        candidates = _baike_candidates(soup, url)
        related = []
        # Keep the first non-empty ranking for fuzzy matching.
        if candidates and not ranking_selected:
            related = _baike_candidates(soup, url, name = name)
            ranking_selected = True
        limit = min(max_results, 3)
        if related:
            limit = min(limit, candidates.index(related[0]) + 1)
        for candidate in candidates[:limit]:
            try:
                state, url, soup = load(candidate)
            except PlaywrightTimeoutError as error:
                last_error = error
                continue
            if state == "article" and _baike_matches(
                soup, url, city, name
            ):
                return (url, soup), []
        if related:
            return None, _load_related_baike_articles(load, related)

    if last_error is not None:
        raise RuntimeError(
            f"Baidu Baike search did not finish for {city} {name}"
        ) from last_error
    print(f"No matching Baidu Baike search results for {city} {name}.")
    return None, []


# ----------------------------------------------------------------------- #
# fetch the selected results before writing the combined file
def _load_related_baike_articles(
    load, candidates, *, allow_unavailable = False
):
    articles, visited, saved = [], set(), set()

    def visit(candidate, optional):
        candidate = _baike_article_url(candidate)
        if not candidate or candidate in visited:
            return
        visited.add(candidate)
        try:
            state, url, soup = load(candidate)
            if state == "polysemy":
                meanings = _baike_candidates(soup, url, polysemy = True)
                for meaning in meanings:
                    visit(meaning, True)
                return
            if state != "article" or not _baike_article_url(url):
                raise RuntimeError(
                    f"Related Baike article unavailable: {url}"
                )
        except (PlaywrightError, RuntimeError) as error:
            if not optional:
                raise
            print(
                f"Skipping unavailable Baike meaning {candidate}: {error}"
            )
            return
        canonical = _baike_article_url(url)
        if canonical not in saved:
            articles.append((url, soup))
            saved.add(canonical)

    for candidate in candidates:
        visit(candidate, allow_unavailable)
    if not articles:
        raise RuntimeError(
            "No readable Baike articles in the selected results"
        )
    return articles


# ----------------------------------------------------------------------- #
# Retry only the query; article matching still uses the original name.
def _load_baike_search(load, query, *, results = False):
    params = {"word": query}
    endpoint = "https://baike.baidu.com/search/word?"
    if results:
        endpoint = "https://baike.baidu.com/search?"
        params.update({"rn": 10, "enc": "utf8", "onlySite": 1})
    try:
        return load(endpoint + urlencode(params))
    except _BaikeSearchError as error:
        cleaned = re.sub("['\u2018\u2019\uff07]", "", query)
        if (str(error.code) != "10003" or cleaned == query
                or not cleaned.strip()):
            raise
        print(
            f"Baidu Baike rejected query {query!r}; "
            f"retrying as {cleaned!r}."
        )
        params["word"] = cleaned
        return load(endpoint + urlencode(params))


# ----------------------------------------------------------------------- #
# load rendered content while rejecting HTTP and verification failures
def _load_baike_page(page, url, timeout, *, verification_timeout = 0):
    search_errors = []

    def inspect_search(response):
        target = urlsplit(response.url)
        if (target.hostname != "baike.baidu.com"
                or target.path != "/lemma/api/search"):
            return
        try:
            payload = response.json()
        except (ValueError, PlaywrightError):
            search_errors.append(_BaikeSearchError(
                response.url, None,
                f"Invalid JSON (HTTP {response.status})"
            ))
            return
        code = payload.get("code") if isinstance(payload, dict) else None
        if response.status >= 400 or str(code) != "0":
            message = (
                payload.get("msg", "Invalid search response")
                if isinstance(payload, dict) else "Invalid search response"
            )
            search_errors.append(
                _BaikeSearchError(response.url, code, message)
            )

    page.on("response", inspect_search)
    try:
        return _read_baike_page(
            page, url, timeout, search_errors,
            verification_timeout = verification_timeout
        )
    finally:
        page.remove_listener("response", inspect_search)


# ----------------------------------------------------------------------- #
# Check API errors while waiting, rather than waiting out a blank skeleton.
def _wait_baike_ready(page, timeout, search_errors):
    deadline = monotonic() + timeout / 1000
    while True:
        if search_errors:
            raise search_errors[0]
        remaining = max(1, (deadline - monotonic()) * 1000)
        try:
            handle = page.wait_for_function(
                _BAIKE_READY, timeout = min(250, remaining)
            )
        except PlaywrightTimeoutError as error:
            if search_errors:
                raise search_errors[0]
            if monotonic() >= deadline:
                raise PlaywrightTimeoutError(
                    f"Baidu Baike page not ready after {timeout}ms: "
                    f"{page.url}"
                ) from error
            continue
        try:
            if search_errors:
                raise search_errors[0]
            return handle.json_value()
        finally:
            handle.dispose()


# ----------------------------------------------------------------------- #
def _read_baike_page(
    page, url, timeout, search_errors, *, verification_timeout
):
    response = page.goto(
        url, wait_until = "domcontentloaded", timeout = timeout
    )
    if response is None:
        raise RuntimeError(
            f"No navigation response from Baidu Baike: {url}"
        )
    if response.status == 404:
        return "empty", None
    if response.status == 403:
        state = _complete_baike_verification(page, verification_timeout)
    elif response.status >= 400:
        raise RuntimeError(
            f"Baidu Baike HTTP {response.status}: {page.url}"
        )
    else:
        state = _wait_baike_ready(page, timeout, search_errors)
    if state == "blocked":
        state = _complete_baike_verification(page, verification_timeout)
    if state == "empty":
        return state, None
    if state == "results":
        # Preserve highlights supplied by stylesheets in the HTML snapshot.
        page.evaluate(r"""() => {
            for (const node of document.querySelectorAll(
                'a, em, mark, span, font, b, strong, i'
            )) {
                const color = getComputedStyle(node).color.match(
                    /[\d.]+/g
                );
                if (!color) continue;
                const [r, g, b] = color.map(Number);
                if (r >= 120 && r > g * 1.4 && r > b * 1.4) {
                    node.setAttribute('data-baike-highlight', 'true');
                }
            }
        }""")
    return state, BeautifulSoup(page.content(), "html.parser")


# ----------------------------------------------------------------------- #
# allow manual recovery without repeatedly requesting a rejected URL
def _complete_baike_verification(page, timeout):
    if not timeout:
        raise _BaikeVerificationRequired(
            f"Baidu Baike HTTP 403 or verification required: {page.url}. "
            "Use headless=None for automatic manual-verification windows."
        )
    print(
        f"Baidu Baike access blocked: {page.url}. "
        "Complete verification or reopen this URL in the displayed "
        f"browser within {timeout / 1000:g} "
        "seconds. A plain 403 may require stopping and retrying later."
    )
    page.bring_to_front()
    ready = """() => {
        if (location.hostname !== 'baike.baidu.com') return false;
        const state = (%s)();
        return state && state !== 'blocked' ? state : false;
    }""" % _BAIKE_READY
    try:
        state_handle = page.wait_for_function(ready, timeout = timeout)
    except PlaywrightTimeoutError as error:
        raise RuntimeError(
            f"Baidu Baike access remains blocked: {page.url}. "
            "No empty result was cached; stop and retry later."
        ) from error
    try:
        return state_handle.json_value()
    finally:
        state_handle.dispose()


# ----------------------------------------------------------------------- #
# preserve search ranking; exclude ads, navigation and section links
def _baike_candidates(soup, url, *, polysemy = False, name = None):
    links = soup.select(
        _BAIKE_POLYSEMY_LINKS if polysemy else (
            'a[href*="fromModule=search-result_lemma"], '
            '.search-list a[href*="/item/"], '
            '.search-result a[href*="/item/"], a.result-title'
        )
    )
    candidates, seen = [], set()
    for link in links:
        target = urljoin(url, link["href"])
        params = parse_qs(urlsplit(target).query)
        module = params.get("fromModule", [""])[0]
        if not polysemy and module and module != "search-result_lemma":
            continue
        target = _baike_article_url(target)
        if not target:
            continue
        path = urlsplit(target).path
        lemma_id = path.rsplit("/", 1)[-1]
        key = lemma_id if lemma_id.isdigit() else path
        if key not in seen:
            seen.add(key)
            if name is None or _baike_highlight_overlap(link, name) > 0.8:
                candidates.append(target)
                if name is not None:
                    break
            # Limit before filtering: never backfill with result four.
            if name is not None and len(seen) == 3:
                break
    return candidates


# ----------------------------------------------------------------------- #
# count original-name characters covered by one result's highlighted words
def _baike_highlight_overlap(link, name):
    def normalize(text):
        text = unicodedata.normalize("NFKC", text)
        return re.sub(r"\s+", "", text).casefold()

    # Include the snippet, without pooling highlights from other results.
    root = link
    for parent in link.parents:
        targets = {
            _baike_article_url(
                urljoin("https://baike.baidu.com", tag["href"])
            )
            for tag in parent.select('a[href*="/item/"]')
        } - {""}
        if (len(targets) > 1
                or parent.name in {"body", "html", "[document]"}):
            break
        root = parent
        if parent.name in {"dl", "li", "article"}:
            break
    highlights = root.select('em, mark, [data-baike-highlight="true"]')
    if (root.name in {"em", "mark"}
            or root.get("data-baike-highlight") == "true"):
        highlights.insert(0, root)
    highlight_ids = {id(tag) for tag in highlights}
    words = {
        normalize(tag.get_text()) for tag in highlights
        if not any(id(parent) in highlight_ids for parent in tag.parents)
    }
    original = Counter(normalize(name))
    matched = Counter("".join(words))
    if not original:
        return 0
    return sum((original & matched).values()) / sum(original.values())


# ----------------------------------------------------------------------- #
# accept only Baike articles and drop tracking/section URL components
def _baike_article_url(url):
    target = urlsplit(url)
    if (target.scheme not in ("http", "https")
            or target.hostname != "baike.baidu.com"
            or not target.path.startswith("/item/")):
        return ""
    return urlunsplit(("https", "baike.baidu.com", target.path, "", ""))


# ----------------------------------------------------------------------- #
# publish related articles together only after all text is extracted
def _save_related_baike_texts(articles, fp_txt):
    sections = [_extract_baike_text(soup).rstrip() for _, soup in articles]
    text = f"模糊匹配\n{'===' * 25}\n" + "\n\n".join(sections) + "\n"
    _save_baike_text(text, fp_txt)
    return [url for url, _ in articles]


# ----------------------------------------------------------------------- #
# normalize names while retaining meaningful qualifiers
def _baike_key(text, city):
    text = re.sub(
        r"\s+", "", unicodedata.normalize("NFKC", text)
    ).casefold()
    city = city.casefold()
    if text.startswith(city):
        text = text[len(city):].removeprefix("市")
    return text


# ----------------------------------------------------------------------- #
# verify article identity rather than trusting search rankings
def _baike_matches(soup, url, city, name):
    target = urlsplit(url)
    if (target.hostname != "baike.baidu.com"
            or not target.path.startswith("/item/")):
        return False
    names = soup.select(
        'h1, [class*="tipTitle"], .lemmaWgt-lemmaTitle-title'
    )
    key = _baike_key(name, city)
    keys = (_baike_key(tag.get_text(), city) for tag in names)
    if not key or not any(
        value == key or value.split("(", 1)[0] == key for value in keys
    ):
        return False
    context = " ".join(
        tag.get_text(" ", strip = True)
        for tag in soup.select(_BAIKE_CONTENT)
    )
    return city in context


# ----------------------------------------------------------------------- #
# extract article text, excluding site navigation and media widgets
def _extract_baike_text(soup):
    for tag in soup.select(
        'script, style, noscript, nav, footer, aside, button, svg, '
        'video, audio, iframe, figure, .lemma-catalog, .lemma-picture, '
        '.lemma-album, .album-list, .sup-anchor, .lemma-reference, '
        '[class*="catalog"], [class*="Catalog"], '
        '[class*="video"], [class*="Video"], '
        '[class*="album"], [class*="Album"], '
        '[class*="picture"], [class*="Picture"], '
        '[class*="reference"], [class*="Reference"], '
        '.edit-icon, .lemma-edit, [class*="editIcon"], '
        '[class*="audio"], [class*="Audio"]'
    ):
        tag.decompose()

    title = soup.find("h1")
    parts = [_baike_clean_text(title)] if title else []
    content = []
    summary = soup.select_one(
        '.J-summary, .lemma-summary, [class^="lemmaSummary_"]'
    )
    if summary:
        content.extend(
            _baike_text_blocks(summary) or [_baike_clean_text(summary)]
        )
        summary.decompose()

    basic = soup.select_one(
        '.J-basic-info, .basic-info, [class^="basicInfo_"]'
    )
    if basic:
        fields = []
        for label in basic.select("dt"):
            value = label.find_next_sibling("dd")
            if value:
                key = re.sub(r"\s+", "", _baike_clean_text(label))
                fields.append(f"{key}：{_baike_clean_text(value)}")
        if fields:
            content.append("基本信息\n" + "\n".join(fields))
        else:
            content.append(_baike_clean_text(basic))
        basic.decompose()

    bodies = soup.select(".J-lemma-content")
    if not bodies:
        body = soup.select_one(".lemma-content, .main-content")
        bodies = [body] if body else []
    for body in bodies:
        content.extend(_baike_text_blocks(body))
    content = [text for text in content if text]
    if not content:
        raise ValueError(
            "Baidu Baike article has no extractable main text"
        )
    return "\n\n".join(parts + content).strip() + "\n"


# ----------------------------------------------------------------------- #
# preserve inline words, numbers and units while removing citation markers
def _baike_clean_text(tag):
    for br in tag.find_all("br"):
        br.replace_with("\n")
    text = tag.get_text()
    text = re.sub(r"\[\s*\d+(?:\s*[-–,，、]\s*\d+)*\s*\]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([，。；：！？、）])", r"\1", text)
    if re.fullmatch(r"[（(]?(?:图册|表格|图片)?参考资料[:：]?\s*[）)]?", text):
        return ""
    return text


# ----------------------------------------------------------------------- #
# keep paragraph/heading order and table rows without duplicating children
def _baike_text_blocks(root):
    blocks = root.select(
        'h2, h3, h4, p, li, table, .para, .para-title, '
        '[class^="para_"], [class*=" para_"]'
    )
    block_ids = {id(tag) for tag in blocks}
    texts = []
    for tag in blocks:
        if any(id(parent) in block_ids for parent in tag.parents):
            continue
        if re.sub(r"\s+", "", tag.get_text()) in {
            "参考资料", "参考文献", "词条标签"
        }:
            break
        if tag.name == "table":
            rows = [
                " | ".join(
                    _baike_clean_text(cell)
                    for cell in row.find_all(
                        ["th", "td"], recursive = False
                    )
                )
                for row in tag.find_all("tr")
            ]
            text = "\n".join(row for row in rows if row)
        else:
            text = _baike_clean_text(tag)
        if text:
            texts.append(text)
    return texts


# ----------------------------------------------------------------------- #
# replace the cache only after a complete article has been downloaded
def _save_baike_text(text, fp_txt):
    fp_txt = os.path.abspath(fp_txt)
    os.makedirs(os.path.dirname(fp_txt), exist_ok = True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode = "w", encoding = "utf-8", suffix = ".tmp",
            dir = os.path.dirname(fp_txt), delete = False
        ) as output:
            temporary = output.name
            output.write(text)
        # Windows readers/scanners can briefly prevent atomic replacement,
        # even after our own file handle is closed. Keep the old checkpoint
        # intact and retry the same completed temporary file for up to 5 s.
        deadline = monotonic() + 5
        delay = 0.05
        while True:
            try:
                os.replace(temporary, fp_txt)
                break
            except PermissionError as error:
                remaining = deadline - monotonic()
                if (getattr(error, "winerror", None) not in {5, 32, 33}
                        or remaining <= 0):
                    raise
                sleep(min(delay, remaining))
                delay = min(delay * 2, 0.5)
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
        crawl_baidu(config, args)
    else:
        print(f"Baidu does not support in {args.city}.")
