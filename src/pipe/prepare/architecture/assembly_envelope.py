# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script defines the architecture template for assemblies' envelope.
"""

import os
import re
import pandas as pd
import numpy as np

from unidecode import unidecode
from util_excel import customize_excel


# ----------------------------------------------------------------------- #
# create assemblies envelope
def create_assemblies_envelope(config, args, preference):

    # get the argument
    city = args.city
    # set the path
    fp_ref = os.path.join(config.get("path", "misc"), "architecture",
                          "envelope", f"{city}.xlsx")
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_arc = os.path.join(fp_dir, "preparation", "architecture")
    fp_dmp = os.path.join(fp_arc, preference, "assemblies")
    fp_out = os.path.join(fp_dmp, "ENVELOPE.xlsx")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print(f"File {fp_out} already exists. Skip.")
        return
    
    # create the dataframe for each sheet
    sheets = {
        "CONSTRUCTION": setup_construction(fp_ref),
        "TIGHTNESS": setup_tightness(fp_ref),
        "WINDOW": setup_window(fp_ref),
        "ROOF": setup_roof(fp_ref),
        "WALL": setup_wall(fp_ref),
        "FLOOR": setup_floor(fp_ref),
        "SHADING": setup_shading(fp_ref)
    }
    # write to excel
    with pd.ExcelWriter(fp_out) as writer:
        for sheet_name, df in sheets.items():
            df.to_excel(writer, sheet_name = sheet_name, index = False)
    # customize the excel file
    customize_excel(fp_out)


# ----------------------------------------------------------------------- #
# setup construction
def setup_construction(fp_ref):

    # read the reference file
    df_ref = pd.read_excel(fp_ref, sheet_name = "Categorization")
    styles = list(dict.fromkeys(df_ref["Era"].tolist()))

    # define the function to calculate Cm_Af
    def cal_cm_af(style):
        # determine the year
        year = np.mean([int(s) if s.isnumeric() else 1000 
                        for s in style.split("-")])
        # match the year to a category
        match year:
            case year if year < 1970:
                return 110000
            case year if 1970 <= year < 2000:
                return 165000
            case year if 2000 <= year < 2030:
                return 300000
            case _:
                raise ValueError(f"Invalid year: {year}")

    # create the dataframe
    data = []
    for i, style in enumerate(styles):
        data.append({
            "Description": f"Era: {style.lower()}",
            "code": f"CONSTRUCTION_AS{i + 1}",  # unique code
            "Cm_Af": cal_cm_af(style)  # internal heat capacity per unit area
        })
    # convert to dataframe and return
    df_out = pd.DataFrame(data)
    return df_out


# ----------------------------------------------------------------------- #
# setup tightness
def setup_tightness(fp_ref):

    # read the reference file
    df_ref = pd.read_excel(fp_ref, sheet_name = "Categorization")
    styles = list(dict.fromkeys(df_ref["Era"].tolist()))

    # define the function to calculate n50
    def cal_n50(x, total):
        n50_min, n50_max = 1, 6
        return round(n50_max - x * (n50_max - n50_min) / (total - 1))

    # create the dataframe
    data = []
    for i, style in enumerate(styles):
        data.append({
            "Description": f"Era: {style.lower()}",
            "code": f"TIGHTNESS_AS{i + 1}",  # unique code
            "n50": cal_n50(i, len(styles))  # air exchanges per hour at 50 Pa
        })
    # convert to dataframe and return
    df_out = pd.DataFrame(data)
    return df_out


# ----------------------------------------------------------------------- #
# setup window
def setup_window(fp_ref):

    # read the reference file
    df_ref = pd.read_excel(fp_ref, sheet_name = "Windows")
    styles = list(dict.fromkeys(df_ref["Era"].tolist()))

    # define the function to calculate window property
    def cal_property(df, column):
        assert len(df[column]) > 0, f"No data found!"
        extracted = [float(extract_data(i)) for i in df[column]]
        return np.mean(extracted).round(2)

    # create the dataframe
    data = []
    for i, style in enumerate(styles):
        df = df_ref[df_ref["Era"] == style]
        data.append({
            "Description": f"Era: {style.lower()}",
            "code": f"WINDOW_AS{i + 1}",  # unique code
            "U_win": cal_property(df, "Thermal transmittance (W/m²K)"),
            "G_win": cal_property(df, "Solar heat gain coefficient"),
            "e_win": cal_property(df, "External surface emissivity"),
            "F_F": cal_property(df, "Window frame fraction coefficient"),
            "GHG_win_kgCO2m2": cal_property(df, "Embodied emissions (kgCO2e/m²)"),
            "Service_Life_win": 30
        })
    # convert to dataframe and return
    df_out = pd.DataFrame(data)
    return df_out


# ----------------------------------------------------------------------- #
# setup roof
def setup_roof(fp_ref):

    # read the reference file
    df_ref = pd.read_excel(fp_ref, sheet_name = "Roofs")
    styles = list(dict.fromkeys(df_ref["Era"].tolist()))

    # define the function to calculate roof property
    def cal_property(df, column):
        assert len(df[column]) > 0, f"No data found!"
        extracted = [float(extract_data(i)) for i in df[column]]
        return np.mean(extracted).round(2)

    # create the dataframe
    data = []
    for i, style in enumerate(styles):
        df = df_ref[df_ref["Era"] == style]
        data.append({
            "Description": f"Era: {style.lower()}",
            "code": f"ROOF_AS{i + 1}",  # unique code
            "U_roof": cal_property(df, "Thermal transmittance (W/m²K)"),
            "a_roof": cal_property(df, "Solar absorption coefficient"),
            "e_roof": cal_property(df, "External surface emissivity"),
            "r_roof": cal_property(df, "Spectral reflectance"),
            "GHG_roof_kgCO2m2": cal_property(df, "Embodied emissions (kgCO2e/m²)"),
            "Service_Life_roof": 60
        })
    # convert to dataframe and return
    df_out = pd.DataFrame(data)
    return df_out


# ----------------------------------------------------------------------- #
# setup wall
def setup_wall(fp_ref):

    # read the reference file
    df_ref = pd.read_excel(fp_ref, sheet_name = "Walls")
    styles = list(dict.fromkeys(df_ref["Era"].tolist()))

    # define the function to calculate wall property
    def cal_property(df, column):
        assert len(df[column]) > 0, f"No data found!"
        extracted = [float(extract_data(i)) for i in df[column]]
        return np.mean(extracted).round(2)

    # create the dataframe
    data = []
    for i, style in enumerate(styles):
        df = df_ref[df_ref["Era"] == style]
        data.append({
            "Description": f"Era: {style.lower()}",
            "code": f"WALL_AS{i + 1}",  # unique code
            "U_wall": cal_property(df, "Thermal transmittance (W/m²K)"),
            "a_wall": cal_property(df, "Solar absorption coefficient"),
            "e_wall": cal_property(df, "External surface emissivity"),
            "r_wall": cal_property(df, "Spectral reflectance"),
            "GHG_wall_kgCO2m2": cal_property(df, "Embodied emissions (kgCO2e/m²)"),
            "Service_Life_wall": 60
        })
    # convert to dataframe and return
    df_out = pd.DataFrame(data)
    return df_out


# ----------------------------------------------------------------------- #
# setup floor
def setup_floor(fp_ref):

    # read the reference file
    df_ref = pd.read_excel(fp_ref, sheet_name = "Floors")
    styles = list(dict.fromkeys(df_ref["Era"].tolist()))

    # define the function to calculate floor property
    def cal_property(df, column):
        assert len(df[column]) > 0, f"No data found!"
        extracted = [float(extract_data(i)) for i in df[column]]
        return np.mean(extracted).round(2)

    # create the dataframe
    data = []
    for i, style in enumerate(styles):
        df = df_ref[df_ref["Era"] == style]
        data.append({
            "Description": f"Era: {style.lower()}",
            "code": f"FLOOR_AS{i + 1}",  # unique code
            "U_base": cal_property(df, "Ground floor thermal transmittance (W/m²K)"),
            "GHG_floor_kgCO2m2": cal_property(df, "Embodied emissions (kgCO2e/m²)"),
            "Service_Life_floor": 60
        })
    # convert to dataframe and return
    df_out = pd.DataFrame(data)
    return df_out


# ----------------------------------------------------------------------- #
# setup shading
def setup_shading(fp_ref):

    # read the reference file
    df_ref = pd.read_excel(fp_ref, sheet_name = "Categorization")
    styles = list(dict.fromkeys(df_ref["Era"].tolist()))

    # create the dataframe
    data = []
    for i, style in enumerate(styles):
        data.append({
            "Description": f"Era: {style.lower()}",
            "code": f"SHADING_AS{i + 1}",  # unique code
            "rf_sh": 1  # shading coefficient (none)
        })
    # convert to dataframe and return
    df_out = pd.DataFrame(data)
    return df_out


# ----------------------------------------------------------------------- #
# extract pattern
def extract_data(text):
    """
    Support formats:
    - float1 (str2) [str3]
    - float1 [str2] 
    - float1-float2 (str2) [str3]
    - float1-float2 [str2]
    """
    pattern = r'(\d+\.?\d*)(?:-(\d+\.?\d*))?\s*(?:\([^)]*\))?\s*\[[^\]]*\]'
    matches = re.findall(pattern, unidecode(text))
    numbers = []
    assert len(matches) == 1, f"Multiple matches found in text: {text}"
    for match in matches:
        if match[1]:  # if there is a range
            numbers.append((float(match[0]) + float(match[1])) / 2)
        else:
            numbers.append(float(match[0]))
    if len(numbers) == 0:
        raise ValueError(f"No number found in text: {text}")
    return np.mean(numbers)