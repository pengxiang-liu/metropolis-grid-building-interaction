# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script collects the auxiliary building data for Shanghai, China:
- Tianditu (China State Bureau of Surveying and Mapping)
"""

import os
import configparser
import argparse

from qgis.core import *
from util_tianditu import *


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Shanghai",
                        help = "city name")
    parser.add_argument("--district", type = str, default = None,
                        help = "district name (optional)")
    parser.add_argument("--spacing", type = int, default = 1000,
                        help = "H/V spacing of each cell in meters")
    parser.add_argument("--ppm", type = int, default = 4,
                        help = "pixel per meter")
    parser.add_argument("--num_workers", type = int, default = 8,
                        help = "number of workers for parallel processing")
    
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

        # load processing framework
        import processing
        from processing.core.Processing import Processing
        Processing.initialize()

        # import pyqgistool module
        import pyqgistool as pqt

        # main function
        if args.city in ["Beijing", "Shanghai"]:
            rebuild_vector_tile(config, args, processing, pqt)
            request_vector_tile(config, args, processing, pqt)
            process_building(config, args, processing, pqt)
        else:
            print((f"{args.city} is not supported."))
    finally:
        shutdown_qgis(qgis_app)
