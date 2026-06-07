# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script defines the architecture template for archetypes' construction
standard.
"""

import os
import re
import pandas as pd
import numpy as np

from unidecode import unidecode
from util_excel import customize_excel


# ----------------------------------------------------------------------- #
# create archetypes construction standard
def create_archetypes_construction_standard(config, args, preference):

    # get the argument
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_arc = os.path.join(fp_dir, "preparation", "architecture")
    fp_dmp = os.path.join(fp_arc, preference, "archetypes")
    fp_out = os.path.join(fp_dmp, "CONSTRUCTION_STANDARD.xlsx")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print(f"File {fp_out} already exists. Skip.")
        return
    
    # create the dataframe for each sheet
    sheets = {
        "STANDARD_DEFINITION": setup_standard_definition(config, args),
        "ENVELOPE_ASSEMBLIES": setup_envelope_assemblies(config, args),
        "HVAC_ASSEMBLIES": setup_hvac_assemblies(config, args, preference),
        "SUPPLY_ASSEMBLIES": setup_supply_assemblies(config, args, preference),
    }
    # write to excel
    with pd.ExcelWriter(fp_out) as writer:
        for sheet_name, df in sheets.items():
            df.to_excel(writer, sheet_name = sheet_name, index = False)
    # customize the excel file
    customize_excel(fp_out)


# ----------------------------------------------------------------------- #
# setup standard definition
def setup_standard_definition(config, args):

    # get the argument
    city = args.city
    # set the path
    fp_ref = os.path.join(config.get("path", "misc"), "architecture",
                          "envelope", f"{city}.xlsx")
    # read the reference file
    df_cat = pd.read_excel(fp_ref, sheet_name = "Categorization")
    styles = list(dict.fromkeys(df_cat["Era"].tolist()))

    # create the dataframe
    data = []
    for i, style in enumerate(styles):
        text = unidecode(style).lower().replace("pre", "1000")
        data.append({
            "STANDARD": f"STANDARD{i + 1}",
            "Description": f"Buildings of era: {text}",
            "YEAR_START": int(text.split("-")[0]),
            "YEAR_END": int(text.split("-")[1]) - 1
        })
    # convert to dataframe and return
    df_out = pd.DataFrame(data)
    return df_out


# ----------------------------------------------------------------------- #
# setup envelope assemblies
def setup_envelope_assemblies(config, args):

    # get the argument
    city = args.city
    # set the path
    fp_ref = os.path.join(config.get("path", "misc"), "architecture",
                          "envelope", f"{city}.xlsx")
    # read the reference file
    df_win = pd.read_excel(fp_ref, sheet_name = "Windows")
    styles = list(dict.fromkeys(df_win["Era"].tolist()))

    # define the function to calculate wwr
    def cal_wwr(df):
        v = df["Window-to-wall ratio"].values[0]
        v = extract_data(v)
        if "-" in v:
            v = str(np.mean([float(s) for s in v.split("-")]))
        if "%" in v:
            v = str(float(v.replace("%", "")) / 100)
        return np.round(float(v), 2)

    # create the dataframe
    data = []
    for i, style in enumerate(styles):
        df = df_win[df_win["Era"] == style]
        data.append({
            "STANDARD": f"STANDARD{i + 1}",
            "type_cons": f"CONSTRUCTION_AS{i + 1}",
            "type_leak": f"TIGHTNESS_AS{i + 1}",
            "type_win": f"WINDOW_AS{i + 1}",
            "type_roof": f"ROOF_AS{i + 1}",
            "type_part": f"WALL_AS{i + 1}",
            "type_wall": f"WALL_AS{i + 1}",
            "type_floor": f"FLOOR_AS{i + 1}",
            "type_base": f"FLOOR_AS{i + 1}",
            "type_shade": f"SHADING_AS{i + 1}",
            "Es": 0.82,  # fraction of GFA with electrical demands
            "Hs_ag": 0.82,  # fraction of GFA air-conditioned (above-ground)
            "Hs_bg": 0.82,  # fraction of GFA air-conditioned (below-ground)
            "Ns": 0.85,  # fraction of net gross floor area
            "void_deck": 0,  # number of floors with an open envelope
            "wwr_north": cal_wwr(df),  # window-to-wall ratio (N)
            "wwr_south": cal_wwr(df),  # window-to-wall ratio (S)
            "wwr_east": cal_wwr(df),  # window-to-wall ratio (E)
            "wwr_west": cal_wwr(df)  # window-to-wall ratio (W)
        })
    # convert to dataframe and return
    df_out = pd.DataFrame(data)
    return df_out


# ----------------------------------------------------------------------- #
# setup hvac assemblies
def setup_hvac_assemblies(config, args, preference):

    # get the argument
    city = args.city
    # set the path
    fp_src = os.path.join(
        config.get("path", "data"), city, "preparation", "architecture", 
        preference, "assemblies", "HVAC.xlsx"
    )
    fp_arc = os.path.join(config.get("path", "misc"), "architecture")
    fp_ref = os.path.join(fp_arc, "envelope", f"{city}.xlsx")
    fp_tec = os.path.join(fp_arc, "hvac", f"{city}.xlsx")
    
    # read the reference file
    df_cat = pd.read_excel(fp_ref, sheet_name = "Categorization")
    styles = list(dict.fromkeys(df_cat["Era"].tolist()))

    # define the function to retrieve the hvac info
    def retrieve_info(style, system):
        # determine the column
        text = unidecode(style).lower().replace("pre", "1000")
        year = np.mean([int(s) for s in text.split("-")])
        column = "Residential" if year <= 2010 else "Commercial / Office"
        # load the excel files
        df_src = pd.read_excel(
            fp_src, sheet_name = system.upper().replace(" ", "_"),
            keep_default_na = False
        )
        df_tec = pd.read_excel(
            fp_tec, sheet_name = system.title(),
            keep_default_na = False
        )
        # filter the technical file by style
        df_tec = df_tec[df_tec["Era"] == unidecode(style)]
        ev = extract_data(df_tec[column].values[0])  # estimated values
        for i in df_src.index:
            if df_src.loc[i, "Description"].lower().startswith(ev.lower()):
                return df_src.loc[i, "code"]
        raise ValueError(f"Failed to find {system} info for style {style}.")

    # create the dataframe
    data = []
    for i, style in enumerate(styles):
        data.append({
            "STANDARD": f"STANDARD{i + 1}",
            "type_hs": retrieve_info(style, "heating"),
            "type_cs": retrieve_info(style, "cooling"),
            "type_dhw": retrieve_info(style, "hot water"),
            "type_ctrl": retrieve_info(style, "controller"),
            "type_vent": retrieve_info(style, "ventilation"),
            "heat_starts": "00|00",  # default value, to be modified
            "heat_ends": "00|00",  # default value, to be modified
            "cool_starts": "00|00",  # default value, to be modified
            "cool_ends": "00|00",  # default value, to be modified
        })
    # adjust to reflect technology evolution
    for i in range(len(data)):
        if i == 0:
            continue
        for x in ["hs", "cs", "dhw", "ctrl", "vent"]:
            k = f"type_{x}"
            if int(data[i][k][-1]) < int(data[i - 1][k][-1]):
                data[i][k] = data[i - 1][k]
    # force mechanical ventilation for buildings with cooling systems of
    # central AC or heat pump
    for i in range(len(data)):
        if i == 0:
            continue
        if data[i]["type_cs"][-3:] in ["AS3", "AS4"]:
            data[i]["type_vent"] = "HVAC_VENTILATION_AS3"
    # convert to dataframe and return
    df_out = pd.DataFrame(data)
    return df_out


# ----------------------------------------------------------------------- #
# setup supply assemblies
def setup_supply_assemblies(config, args, preference):

    # get the argument
    city = args.city
    # set the path
    fp_src = os.path.join(
        config.get("path", "data"), city, "preparation", "architecture", 
        preference, "assemblies", "SUPPLY.xlsx"
    )
    fp_arc = os.path.join(config.get("path", "misc"), "architecture")
    fp_ref = os.path.join(fp_arc, "envelope", f"{city}.xlsx")
    fp_tec = os.path.join(fp_arc, "supply", f"{city}.xlsx")
    
    # read the reference file
    df_cat = pd.read_excel(fp_ref, sheet_name = "Categorization")
    styles = list(dict.fromkeys(df_cat["Era"].tolist()))

    # define the function to retrieve the hvac info
    def retrieve_info(style, system):
        # determine the column
        text = unidecode(style).lower().replace("pre", "1000")
        year = np.mean([int(s) for s in text.split("-")])
        column = "Residential" if year <= 2010 else "Commercial / Office"
        # load the excel files
        df_src = pd.read_excel(
            fp_src, sheet_name = system.upper().replace(" ", "_"),
            keep_default_na = False
        )
        df_tec = pd.read_excel(
            fp_tec, sheet_name = system.title(),
            keep_default_na = False
        )
        # filter the technical file by style
        df_tec = df_tec[df_tec["Era"] == unidecode(style)]
        ev = extract_data(df_tec[column].values[0])  # estimated values
        for i in df_src.index:
            if df_src.loc[i, "Description"].lower().startswith(ev.lower()):
                return df_src.loc[i, "code"]
        raise ValueError(f"Failed to find {system} info for style {style}.")
    
    # create the dataframe
    data = []
    for i, style in enumerate(styles):
        data.append({
            "STANDARD": f"STANDARD{i + 1}",
            "type_hs": retrieve_info(style, "heating"),
            "type_dhw": retrieve_info(style, "hot water"),
            "type_cs": retrieve_info(style, "cooling"),
            "type_el": retrieve_info(style, "electricity"),
        })
    # adjust to reflect technology evolution
    for i in range(len(data)):
        if i == 0:
            continue
        for x in ["hs", "dhw", "cs", "el"]:
            k = f"type_{x}"
            if int(data[i][k][-1]) < int(data[i - 1][k][-1]):
                data[i][k] = data[i - 1][k]
    # convert to dataframe and return
    df_out = pd.DataFrame(data)
    return df_out


# ----------------------------------------------------------------------- #
# extract pattern
def extract_data(text):
    """
    Support formats:
    - everything1 (everything2) [everything3]
    - everything1 [everything2] 
    """
    pattern = r"^(.*?)\s*(?:\((.*?)\))?\s*(?:\[(.*?)\])?$"
    matches = re.match(pattern, unidecode(text))
    if matches:
        return matches.group(1).strip()
    else:
        raise ValueError(f"Failed to extract pattern from text: {text}")