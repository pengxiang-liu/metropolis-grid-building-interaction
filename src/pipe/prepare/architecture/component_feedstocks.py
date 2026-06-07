# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script defines the architecture template for components' feedstocks.
"""

import os
import pandas as pd

from util_excel import customize_excel


# ----------------------------------------------------------------------- #
# create components feedstocks
def create_components_feedstocks(config, args, preference):

    # get the argument
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_arc = os.path.join(fp_dir, "preparation", "architecture")
    fp_dmp = os.path.join(fp_arc, preference, "components")
    fp_out = os.path.join(fp_dmp, "FEEDSTOCKS.xlsx")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print(f"File {fp_out} already exists. Skip.")
        return
    
    # create the dataframe for each sheet
    sheets = {
        "GRID": setup_grid(),
        "WOOD": setup_wood(),
        "WETBIOMASS": setup_wet_biomass(),
        "DRYBIOMASS": setup_dry_biomass(),
        "COAL": setup_coal(),
        "OIL": setup_oil(),
        "NATURALGAS": setup_natural_gas(),
        "BIOGAS": setup_bio_gas(),
        "HYDROGEN": setup_hydrogen(),
        "SOLAR": setup_solar(),
        "ENERGY_CARRIERS": setup_energy_carriers(),
    }
    # write to excel
    with pd.ExcelWriter(fp_out) as writer:
        for sheet_name, df in sheets.items():
            df.to_excel(writer, sheet_name = sheet_name, index = False)
    # customize the excel file
    customize_excel(fp_out)


# ----------------------------------------------------------------------- #
# setup grid
def setup_grid():
    # create the dataframe
    df = pd.DataFrame({
        "hour": list(range(24)),
        "GHG_kgCO2MJ": [0.136] * 24,
        "Opex_var_buy_USD2015kWh": [0.18] * 24,
        "Opex_var_sell_USD2015kWh": [0.18] * 24
    })
    return df


# ----------------------------------------------------------------------- #
# setup wood
def setup_wood():
    # create the dataframe
    df = pd.DataFrame({
        "hour": list(range(24)),
        "GHG_kgCO2MJ": [0.0075] * 24,
        "Opex_var_buy_USD2015kWh": [0.21] * 24,
        "Opex_var_sell_USD2015kWh": [0.21] * 24
    })
    return df


# ----------------------------------------------------------------------- #
# setup wet biomass
def setup_wet_biomass():
    # create the dataframe
    df = pd.DataFrame({
        "hour": list(range(24)),
        "GHG_kgCO2MJ": [0.008] * 24,
        "Opex_var_buy_USD2015kWh": [0.21] * 24,
        "Opex_var_sell_USD2015kWh": [0.21] * 24
    })
    return df


# ----------------------------------------------------------------------- #
# setup dry biomass
def setup_dry_biomass():
    # create the dataframe
    df = pd.DataFrame({
        "hour": list(range(24)),
        "GHG_kgCO2MJ": [0.008] * 24,
        "Opex_var_buy_USD2015kWh": [0.21] * 24,
        "Opex_var_sell_USD2015kWh": [0.21] * 24
    })
    return df


# ----------------------------------------------------------------------- #
# setup coal
def setup_coal():
    # create the dataframe
    df = pd.DataFrame({
        "hour": list(range(24)),
        "GHG_kgCO2MJ": [0.116] * 24,
        "Opex_var_buy_USD2015kWh": [0.21] * 24,
        "Opex_var_sell_USD2015kWh": [0.21] * 24
    })
    return df


# ----------------------------------------------------------------------- #
# setup oil
def setup_oil():
    # create the dataframe
    df = pd.DataFrame({
        "hour": list(range(24)),
        "GHG_kgCO2MJ": [0.084] * 24,
        "Opex_var_buy_USD2015kWh": [0.08] * 24,
        "Opex_var_sell_USD2015kWh": [0.08] * 24
    })
    return df


# ----------------------------------------------------------------------- #
# setup natural gas
def setup_natural_gas():
    # create the dataframe
    df = pd.DataFrame({
        "hour": list(range(24)),
        "GHG_kgCO2MJ": [0.067] * 24,
        "Opex_var_buy_USD2015kWh": [0.09] * 24,
        "Opex_var_sell_USD2015kWh": [0.09] * 24
    })
    return df


# ----------------------------------------------------------------------- #
# setup bio gas
def setup_bio_gas():
    # create the dataframe
    df = pd.DataFrame({
        "hour": list(range(24)),
        "GHG_kgCO2MJ": [0.036] * 24,
        "Opex_var_buy_USD2015kWh": [0.17] * 24,
        "Opex_var_sell_USD2015kWh": [0.17] * 24
    })
    return df


# ----------------------------------------------------------------------- #
# setup hydrogen
def setup_hydrogen():
    # create the dataframe
    df = pd.DataFrame({
        "hour": list(range(24)),
        "GHG_kgCO2MJ": [0.005] * 24,
        "Opex_var_buy_USD2015kWh": [0.226] * 24,
        "Opex_var_sell_USD2015kWh": [0.17] * 24
    })
    return df


# ----------------------------------------------------------------------- #
# setup solar
def setup_solar():
    # create the dataframe
    df = pd.DataFrame({
        "hour": list(range(24)),
        "GHG_kgCO2MJ": [0.0001] * 24,
        "Opex_var_buy_USD2015kWh": [0.15] * 24,
        "Opex_var_sell_USD2015kWh": [0.15] * 24
    })
    return df


# ----------------------------------------------------------------------- #
# setup energy carriers
def setup_energy_carriers():
    # create the dataframe
    df = pd.DataFrame({
        "description": [
            "Hot air", "Warm air", "Room temperature air", "Cold air", 
            "Cold brine", "Hot water (high temperature)", "Hot water (medium temperature)", 
            "Warm water (room temperature)", "Fresh water", "Cold water", "Ice",
            "Electricity - alternate current (low voltage)", 
            "Electricity - alternate current (medium voltage)",
            "Electricity - alternate current (high voltage)",
            "Wood", "Wet biomass", "Dry biomass", "Coal", "Oil", "Natural gas", 
            "Biogas", "Hydrogen", "Sunlight", "Ultraviolet", "Infrared light"
        ],
        "code": [
            "T100A", "T35A", "T25A", "T10A", "T0B", "T100W", "T60W", 
            "T30W", "T20W", "T10W", "T0W",
            "E230AC", "E22kAC", "E66kAC",
            "Cwod", "Cwbm", "Cdbm", "Ccoa", "Coil", "Cgas", "Cbig", "Chyd",
            "Rsun", "Rsun", "Rsun"
        ],
        "type": [
            "thermal", "thermal", "thermal", "thermal", "thermal", "thermal", "thermal",
            "thermal", "thermal", "thermal", "thermal",
            "electrical", "electrical", "electrical",
            "combustible", "combustible", "combustible", "combustible", "combustible", 
            "combustible", "combustible", "combustible",
            "radiation", "radiation", "radiation"
        ],
        "subtype": [
            "air", "air", "air", "air", "brine", "water", "water",
            "water", "water", "water", "water",
            "AC", "AC", "AC",
            "biofuel", "biofuel", "biofuel", "fossil", "fossil", "fossil", 
            "biofuel", "biofuel",
            "-", "-", "-"
        ],
        "qualifier": [
            "temperature", "temperature", "temperature", "temperature", "temperature", 
            "temperature", "temperature", "temperature", "temperature", "temperature", 
            "temperature",
            "voltage", "voltage", "voltage",
            "chemical composition", "chemical composition", "chemical composition", 
            "chemical composition", "chemical composition", "chemical composition", 
            "chemical composition", "chemical composition",
            "wavelength", "wavelength", "wavelength"
        ],
        "unit_qual": [
            "°C", "°C", "°C", "°C", "°C", "°C", "°C", "°C", "°C", "°C", "°C",
            "V", "V", "V",
            "-", "-", "-", "-", "-", "-", "-", "-",
            "-", "nm", "nm"
        ],
        "mean_qual": [
            100, 35, 25, 10, 0, 100, 60, 30, 20, 10, 0,
            230, 22000, 66000,
            "-", "-", "-", "-", "-", "-", "-", "-",
            "-", 200, 1500
        ],
        "cost_and_ghg_tab": [
            "-", "-", "-", "-", "-", "-", "-", "-", "-", "-", "-",
            "GRID", "GRID", "GRID",
            "WOOD", "WETBIOMASS", "DRYBIOMASS", "COAL", "OIL", "NATURALGAS", 
            "BIOGAS", "HYDROGEN",
            "-", "-", "-"
        ]
    })
    return df