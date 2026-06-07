# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script defines the architecture template for assemblies' supply.
"""

import os
import pandas as pd

from util_excel import customize_excel


# ----------------------------------------------------------------------- #
# create assemblies supply
def create_assemblies_supply(config, args, preference):
    
    # get the argument
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_arc = os.path.join(fp_dir, "preparation", "architecture")
    fp_dmp = os.path.join(fp_arc, preference, "assemblies")
    fp_out = os.path.join(fp_dmp, "SUPPLY.xlsx")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print(f"File {fp_out} already exists. Skip.")
        return
    
    # create the dataframe for each sheet
    sheets = {
        "HEATING": setup_heating(),
        "HOT_WATER": setup_hot_water(),
        "COOLING": setup_cooling(),
        "ELECTRICITY": setup_electricity()
    }
    # write to excel
    with pd.ExcelWriter(fp_out) as writer:
        for sheet_name, df in sheets.items():
            df.to_excel(writer, sheet_name = sheet_name, index = False)
    # customize the excel file
    customize_excel(fp_out)


# ----------------------------------------------------------------------- #
# setup heating
def setup_heating():
    df = pd.DataFrame({
        # description of the heating supply system
        "Description": [
            "None", 
            "Coal-fired furnace",
            "Oil-fired boiler",
            "Natural gas-fired boiler",
            "Electrical boiler",
            "Heat pump"
        ],
        # code of the heating supply system
        "code": ["SUPPLY_HEATING_AS0", "SUPPLY_HEATING_AS1",
                 "SUPPLY_HEATING_AS2", "SUPPLY_HEATING_AS3", 
                 "SUPPLY_HEATING_AS4", "SUPPLY_HEATING_AS5"],
        # primary components of the heating supply system
        "primary_components": ["-", "BO4", "BO2", "BO1", "BO5", "HP3"],
        # secondary components of the heating supply system
        "secondary_components": ["-", "-", "-", "-", "-", "-"],
        # tertiary components of the heating supply system
        "tertiary_components": ["-", "-", "-", "-", "-", "-"],
        # feedstock used by the the system 
        # (refers to the FEEDSTOCK database)
        "feedstock": ["NONE", "COAL", "OIL", "NATURALGAS", "GRID", "GRID"],
        # whether the system is used at the building or the district scale
        "scale": ["NONE", "BUILDING", "BUILDING", "BUILDING", "BUILDING", 
                  "BUILDING"],
        # efficiency of the system
        "efficiency": [0, 0.6, 0.8, 0.8, 0.9, 2.7],
        # capital costs per kW (in USD2015)
        "CAPEX_USD2015kW": [0, 367, 493, 645, 200, 200],
        # lifetime of assembly
        "LT_yr": [20, 20, 20, 20, 20, 20],
        # operation and maintenance cost factor 
        # (fraction of the investment cost)
        "O&M_%": [1, 1, 1, 1, 1, 1],
        # interest rate charged on the loan for the capital cost
        "IR_%": [5, 5, 5, 5, 5, 5]
    })
    return df


# ----------------------------------------------------------------------- #
# setup hot water
def setup_hot_water():
    df = pd.DataFrame({
        # description of the hot water supply system
        "Description": [
            "None", 
            "Coal-fired furnace",
            "Oil-fired boiler",
            "Natural gas-fired boiler",
            "Electrical boiler",
            "Heat pump"
        ],
        # code of the hot water supply system
        "code": ["SUPPLY_HOTWATER_AS0", "SUPPLY_HOTWATER_AS1", 
                 "SUPPLY_HOTWATER_AS2", "SUPPLY_HOTWATER_AS3", 
                 "SUPPLY_HOTWATER_AS4", "SUPPLY_HOTWATER_AS5"],
        # feedstock used by the the system
        # (refers to the FEEDSTOCK database)
        "feedstock": ["NONE", "COAL", "OIL", "NATURALGAS", "GRID", "GRID"],
        # whether the system is used at the building or the district scale
        "scale": ["NONE", "BUILDING", "BUILDING", "BUILDING", "BUILDING", 
                  "BUILDING"],
        # efficiency of the system
        "efficiency": [0, 0.6, 0.8, 0.8, 0.9, 2.7],
        # capital costs per kW (in USD2015)
        "CAPEX_USD2015kW": [0, 367, 493, 645, 200, 200],
        # lifetime of assembly
        "LT_yr": [20, 20, 20, 20, 20, 20],
        # operation and maintenance cost factor 
        # (fraction of the investment cost)
        "O&M_%": [1, 1, 1, 1, 1, 1],
        # interest rate charged on the loan for the capital cost
        "IR_%": [5, 5, 5, 5, 5, 5]
    })
    return df


# ----------------------------------------------------------------------- #
# setup cooling
def setup_cooling():
    df = pd.DataFrame({
        # description of the cooling supply system
        "Description": [
            "None",
            "Direct expansion unit",
            "Vapor compression chiller with dry cooling tower",
            "Vapor compression chiller with wet cooling tower",
        ],
        # code of the cooling supply system
        "code": ["SUPPLY_COOLING_AS0", "SUPPLY_COOLING_AS1",
                 "SUPPLY_COOLING_AS2", "SUPPLY_COOLING_AS3"],
        # primary components of the cooling supply system
        "primary_components": ["-", "AC1", "CH2", "CH2"],
        # secondary components of the cooling supply system
        "secondary_components": ["-", "-", "-", "-"],
        # tertiary components of the cooling supply system
        "tertiary_components": ["-", "-", "CT2", "CT1"],
        # system type
        "system": ["NONE", "COOLING", "COOLING", "COOLING"],
        # feedstock used by the the system
        # (refers to the FEEDSTOCK database)
        "feedstock": ["NONE", "GRID", "GRID", "GRID"],
        # whether the system is used at the building or the district scale
        "scale": ["NONE", "BUILDING", "BUILDING", "BUILDING"],
        # efficiency of the system
        "efficiency": [0, 2.3, 2.746, 3.88],
        # capital costs per kW (in USD2015)
        "CAPEX_USD2015kW": [0, 271, 710, 852],
        # lifetime of assembly
        "LT_yr": [20, 20, 20, 20],
        # operation and maintenance cost factor 
        # (fraction of the investment cost)
        "O&M_%": [1, 1, 1, 1],
        # interest rate charged on the loan for the capital cost
        "IR_%": [5, 5, 5, 5]
    })
    return df


# ----------------------------------------------------------------------- #
# setup electricity
def setup_electricity():
    df = pd.DataFrame({
        # description of the electricity supply system
        "Description": [
            "None",
            "Utility grid"
        ],
        # code of the electricity supply system
        "code": ["SUPPLY_ELECTRICITY_AS0", "SUPPLY_ELECTRICITY_AS1"],
        # feedstock used by the the system
        # (refers to the FEEDSTOCK database)
        "feedstock": ["NONE", "GRID"],
        # whether the system is used at the building or the district scale
        "scale": ["NONE", "CITY"],
        # efficiency of the system
        "efficiency": [0, 0.99],
        # capital costs per kW (in USD2015)
        "CAPEX_USD2015kW": [0, 62.1],
        # lifetime of assembly
        "LT_yr": [20, 20],
        # operation and maintenance cost factor 
        # (fraction of the investment cost)
        "O&M_%": [1, 1],
        # interest rate charged on the loan for the capital cost
        "IR_%": [5, 5]
    })
    return df