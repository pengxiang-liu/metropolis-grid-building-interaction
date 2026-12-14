# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
Run Python scripts for server-assigned cities or all local cities.
"""

import os
import configparser
import argparse
import json
import platform
import subprocess


# ----------------------------------------------------------------------- #
# select cities using the same server assignments as cleanup
def get_cities(config):

    fp_srv = os.path.join(config.get("path", "res"), "private", "server.json")
    with open(fp_srv, "r", encoding = "utf-8") as f:
        server = json.load(f)
    city_ips = {city: ip for ip, cities in server["hostname"].items()
                for city in cities}

    local_ips = []
    if platform.system() == "Linux":
        try:
            local_ips = subprocess.check_output(
                ["hostname", "-I"], text = True
            ).split()
        except (OSError, subprocess.CalledProcessError):
            pass
    return [city for city, ip in city_ips.items() if ip in local_ips] or list(city_ips)


# ----------------------------------------------------------------------- #
# traverse the selected cities to run the python scripts
def traverse(config, args):

    # get the arguments
    interp = args.interpreter

    # determine the interpreter
    assert interp in config.options("exec"), f"'{interp}' not found!"
    interpreter = config.get("exec", interp)
    
    # run all the scripts for each selected city
    for city in get_cities(config):
        for script in args.scripts:
            print(f"Running {script} for {city} ...")
            cmd = [interpreter, script, "--city", city]
            subprocess.run(cmd)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("interpreter", type = str, default = "venv",
                        help = "python interpreter")
    parser.add_argument("scripts", type = str, nargs = "+", default = None,
                        help = "python script paths")
    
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
    traverse(config, args)
