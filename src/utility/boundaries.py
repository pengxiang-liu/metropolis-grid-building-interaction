# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script retrieves the official boundaries data from World Bank and 
exports them to geopackage format for further analysis.
"""

import os
import configparser
import argparse
import requests
import tempfile

from tqdm import tqdm


# ----------------------------------------------------------------------- #
# main function
def main(config, args):

    # set the path
    fp_dir = os.path.join(config.get("path", ".tmp"), "download",
                          "worldbank", "official_boundaries")
    fp_out = os.path.join(fp_dir, "World_Bank_Official_Boundaries.gpkg")
    for f in [fp_dir]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # download the official boundaries data from World Bank
    url =  "https://datacatalogfiles.worldbank.org/ddh-published/"
    url += "0038272/2/DR0095370/World%20Bank%20Official%20Boundaries%20%28GeoPackage%29/"
    url += "World%20Bank%20Official%20Boundaries%20-%20Admin%200_all_layers.gpkg"
    download(url, fp_out)


# ----------------------------------------------------------------------- #
# download the file from the given URL
def download(url, fp_out):
    
    # download the file to a temporary path first
    fp_dir = os.path.dirname(fp_out)
    if fp_dir and not os.path.exists(fp_dir):
        os.makedirs(fp_dir)
    fp_tmp = None

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
               "AppleWebKit/537.36 (KHTML, like Gecko) "
               "Chrome/58.0.3029.110 Safari/537.3"}
    try:
        with tempfile.NamedTemporaryFile(
            dir = fp_dir or None, delete = False
        ) as tmp:
            fp_tmp = tmp.name

        with requests.get(
            url, headers = headers, stream = True, timeout = 120
        ) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with open(fp_tmp, "wb") as f:
                with tqdm(
                    desc = f"Downloading {os.path.basename(fp_out)}",
                    total = total if total > 0 else None,
                    unit = "B",
                    unit_scale = True,
                    unit_divisor = 1024,
                ) as progress:
                    for chunk in r.iter_content(chunk_size = 8192):
                        if chunk:
                            f.write(chunk)
                            progress.update(len(chunk))

        if total > 0 and os.path.getsize(fp_tmp) != total:
            raise IOError(
                f"Downloaded file size mismatch: expected {total} bytes, "
                f"got {os.path.getsize(fp_tmp)} bytes."
            )
        os.replace(fp_tmp, fp_out)

    except Exception:
        if fp_tmp is not None and os.path.exists(fp_tmp):
            os.remove(fp_tmp)
        raise


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    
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

    # main function
    main(config, args)
