# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script checks the validity of the downloaded satellite imagery.
"""

import os
import configparser
import argparse
import rasterio

from qgis.core import *
from tqdm import tqdm
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed


# ----------------------------------------------------------------------- #
# check the validity of the downloaded satellite imagery
def main(config, args):

    # get the argument
    city = args.city
    num_workers = args.num_workers  # number of workers
    map_service = args.map_service  # map service provider
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dmp = os.path.join(fp_dir, "collection", "imagery")

    for mps in map_service:
        print(f"Checking {mps} satellite data for {city} ...")
        fp_mps = os.path.join(fp_dmp, mps)
        errors = check_geotiff_folder(fp_mps, workers = num_workers)


# ----------------------------------------------------------------------- #
# check the validity of the GeoTIFF files
def check_geotiff_file(file_path):
    try:
        with rasterio.open(file_path) as src:
            for band in range(1, src.count + 1):
                for _, window in src.block_windows(band):
                    src.read(band, window = window)
        return str(file_path), None
    except Exception as e:
        return str(file_path), str(e)


# ----------------------------------------------------------------------- #
# check the validity of the GeoTIFF files in a folder
def check_geotiff_folder(folder_path, workers = None):
    folder = Path(folder_path)
    files = sorted(folder.glob("*.tif*"))
    errors = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(check_geotiff_file, file): file
            for file in files
        }
        for future in tqdm(
            as_completed(futures),
            total = len(futures),
            desc = "Checking GeoTIFFs",
            unit = "file"
        ):
            file_path, error = future.result()
            if error:
                errors.append((file_path, error))
                tqdm.write(f"[ERROR] {file_path}")
                tqdm.write(f"        {error}")

    print(f"\nTotal:   {len(files)}")
    print(f"Valid:   {len(files) - len(errors)}")
    print(f"Invalid: {len(errors)}")
    return errors


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--num_workers", type = int, default = 8,
                        help = "number of workers for parallel processing")
    parser.add_argument("--map_service", type = str, nargs = "+", 
                        default = ["ESRI", "Google"],
                        help = "map service provider")
    
    # parse the arguments and return
    args = parser.parse_args()
    return args


# ----------------------------------------------------------------------- #
# main function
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

        # main function
        main(config, args)
    finally:
        shutdown_qgis(qgis_app)
