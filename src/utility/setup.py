# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script sets up the config.ini file for the project.
"""

import os
import sys
import configparser
import platform


# ----------------------------------------------------------------------- #
# setup path
def setup_path():
    cfg = {}
    for i in [".tmp", ".vscode", "data", "demo", "docs", "misc", "res", "script", "src", "test"]:
        cfg[i] = os.path.join(os.getcwd(), i)
    return cfg


# ----------------------------------------------------------------------- #
# setup qgis
def setup_qgis():
    cfg = {}
    match platform.system():
        case "Windows":
            cfg["temp_dir"] = os.path.join(os.getcwd(), ".tmp", "trash")
            cfg["app"] = f"c:\\Users\\{os.getlogin()}\\AppData\\Local\\Programs\\OSGeo4W\\bin"
            cfg["sys_plugins"] = f"c:\\Users\\{os.getlogin()}\\AppData\\Local\\Programs\\OSGeo4W\\apps\\qgis\\python\\plugins"
            cfg["usr_plugins"] = f"c:\\Users\\{os.getlogin()}\\AppData\\Roaming\\QGIS\\QGIS4\\profiles\\default\\python\\plugins"
        case "Darwin":
            cfg["temp_dir"] = os.path.join(os.getcwd(), ".tmp", "trash")
            cfg["app"] = "/Applications/QGIS.app/Contents/MacOS"
            cfg["sys_plugins"] = "/Applications/QGIS.app/Contents/Resources/qgis/python/plugins"
            cfg["usr_plugins"] = f"/Users/{os.getenv('USER')}/Library/Application Support/QGIS/QGIS4/profiles/default/python/plugins"
        case "Linux":
            cfg["temp_dir"] = os.path.join(os.getcwd(), ".tmp", "trash")
            cfg["app"] = "/usr"
            cfg["sys_plugins"] = "/usr/share/qgis/python/plugins"
            cfg["usr_plugins"] = os.path.expanduser("~/.local/share/QGIS/QGIS4/profiles/default/python/plugins")
        case _:
            raise NotImplementedError("Unsupported OS")
    return cfg


# ----------------------------------------------------------------------- #
# setup tool
def setup_tool():
    cfg = {}
    if platform.system() == "Windows":
        fp = os.path.join(os.getcwd(), "script", "cleanup.bat")
    else:
        fp = os.path.join(os.getcwd(), "script", "cleanup.sh")
    cfg["cleanup"] = "/bin/bash " + fp if platform.system() != "Windows" else fp
    return cfg


# ----------------------------------------------------------------------- #
# setup info
def setup_info():
    cfg = {}
    cfg["geofabrik_freeze"] = "2026-08-25T00:00:00Z"
    return cfg


# ----------------------------------------------------------------------- #
# setup executable paths
def setup_exec():
    cfg = {}
    match platform.system():
        case "Windows":
            cfg["venv"] = sys.executable
            cfg["qgis"] = f"c:\\Users\\{os.getlogin()}\\AppData\\Local\\Programs\\OSGeo4W\\apps\\Python312\\python.exe"
            cfg["cea4"] = f"c:\\Users\\{os.getlogin()}\\Documents\\CityEnergyAnalyst\\dependencies\\micromamba\\envs\\cea\\Scripts\\cea.exe"
        case "Darwin":
            cfg["venv"] = sys.executable
            cfg["qgis"] = "/Applications/QGIS.app/Contents/MacOS/python"
            cfg["cea4"] = f"/Users/{os.getenv('USER')}/Documents/CityEnergyAnalyst/envs/cea/bin/cea"
        case "Linux":
            cfg["venv"] = sys.executable
            cfg["qgis"] = "/usr/bin/python3"
            cfg["cea4"] = os.path.expanduser("~/.micromamba/envs/cea/bin/cea")
        case _:
            raise NotImplementedError("Unsupported OS")
    return cfg


# ----------------------------------------------------------------------- #
# entry point
if __name__ == "__main__":

    config = configparser.ConfigParser()
    config.read_dict({
        "path": setup_path(),
        "qgis": setup_qgis(),
        "tool": setup_tool(),
        "info": setup_info(),
        "exec": setup_exec()
    })
    with open(os.path.join(os.getcwd(), "config.ini"), "w") as f:
        config.write(f)
