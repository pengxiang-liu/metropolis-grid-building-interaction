# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script defines the architecture template for components' conversion.
"""

import os
import pandas as pd

from util_excel import customize_excel


# ----------------------------------------------------------------------- #
# create components conversion
def create_components_conversion(config, args, preference):

    # get the argument
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_arc = os.path.join(fp_dir, "preparation", "architecture")
    fp_dmp = os.path.join(fp_arc, preference, "components")
    fp_out = os.path.join(fp_dmp, "CONVERSION.xlsx")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print(f"File {fp_out} already exists. Skip.")
        return
    
    # create the dataframe for each sheet
    sheets = {
        "PHOTOVOLTAIC_PANELS": setup_photovoltaic_panels(),
        "SOLAR_THERMAL_PANELS": setup_solar_thermal_panels(),
        "PHOTOVOLTAIC_THERMAL_PANELS": setup_photovoltaic_thermal_panels(),
        "BOILERS": setup_boilers(),
        "COGENERATION_PLANTS": setup_cogeneration_plants(),
        "HEAT_EXCHANGERS": setup_heat_exchangers(),
        "VAPOR_COMPRESSION_CHILLERS": setup_vapor_compression_chillers(),
        "ABSORPTION_CHILLERS": setup_absorption_chillers(),
        "COOLING_TOWERS": setup_cooling_towers(),
        "FUEL_CELLS": setup_fuel_cells(),
        "UNITARY_AIR_CONDITIONERS": setup_unitary_air_conditioners(),
        "HEAT_PUMPS": setup_heat_pumps(),
        "THERMAL_ENERGY_STORAGES": setup_thermal_energy_storages(),
        "POWER_TRANSFORMERS": setup_power_transformers(),
        "HYDRAULIC_PUMPS": setup_hydraulic_pumps(),
        "BORE_HOLES": setup_bore_holes()
    }
    # write to excel
    with pd.ExcelWriter(fp_out) as writer:
        for sheet_name, df in sheets.items():
            df.to_excel(writer, sheet_name = sheet_name, index = False)
    # customize the excel file
    customize_excel(fp_out)


# ----------------------------------------------------------------------- #
# setup photovoltaic panels
def setup_photovoltaic_panels():
    # create the dataframe
    df = pd.DataFrame({
        "Description": ["Typical csi 2024 (BIPV)", "Typical mcsi 2024 (BIPV)", 
                        "Typical cdte 2024 (BIPV)", "Typical cigs 2024 (BIPV)"],
        "code": ["PV1", "PV2", "PV3", "PV4"],
        "type": ["PV", "PV", "PV", "PV"],
        "cap_min": [1, 1, 1, 1],
        "cap_max": [1.00E+10, 1.00E+10, 1.00E+10, 1.00E+10],
        "unit": ["W", "W", "W", "W"],
        "module_length_m": [1, 1, 1, 1],
        "PV_th": [0.002, 0.002, 0.002, 0.002],
        "PV_n": [0.184638894, 0.17502509, 0.176001714, 0.099396463],
        "PV_noct": [45.1, 45.2, 50.7, 55.7],
        "PV_Bref": [0.00381, 0.00409, 0.00307, 0.00385],
        "PV_a0": [0.9191, 0.921941, 0.9196, 0.9354],
        "PV_a1": [0.09988, 0.070892, 0.07164, 0.06809],
        "PV_a2": [-0.04273, -0.014272, -0.01338, -0.02094],
        "PV_a3": [0.00937, 0.001171, 0.000961, 0.00293],
        "PV_a4": [-0.000764, -0.000034, -0.000025, -0.000156],
        "misc_losses": [0.1, 0.1, 0.1, 0.1],
        "currency": ["USD-2015", "USD-2015", "USD-2015", "USD-2015"],
        "a": [0, 0, 0, 0],
        "b": [2.6, 2.6, 3.6, 3.6],
        "c": [1, 1, 1, 1],
        "d": [0, 0, 0, 0],
        "e": [0, 0, 0, 0],
        "LT_yr": [25, 25, 25, 25],
        "O&M_%": [1, 1, 1, 1],
        "IR_%": [5, 5, 5, 5],
        "assumption": ["IR_%", "IR_%", "IR_%", "IR_%"],
        "capacity_Wp": [325.703748, 335.1598334, 430.9359902, 164.9981288],
        "module_area_m2": [1.76, 1.91, 2.45, 1.66],
        "primary_energy_kWh_m2": [831.8, 631.7, 153.1, 246],
        "cost_facade_euro_m2": [345.72, 329.58, 330.54, 356.06],
        "cost_roof_euro_m2": [254.72, 238.58, 239.54, 265.06],
        "module_embodied_kgco2m2": [255.7661611, 191.1831084, 47.55037441, 75.91442535],
        "source": ["jmccarty CACTUS", "jmccarty CACTUS", "jmccarty CACTUS", "jmccarty CACTUS"]
    })
    return df


# ----------------------------------------------------------------------- #
# setup solar thermal panels
def setup_solar_thermal_panels():
    # create the dataframe
    df = pd.DataFrame({
        "Description": ["Flat plate", "Evacuated tube"],
        "code": ["SC1", "SC2"],
        "type": ["FP", "ET"],
        "module_length_m": [2, 2],
        "module_area_m2": [2.023, 4.322],
        "aperture_area_ratio": [0.888, 0.655],
        "n0": [0.775, 0.721],
        "c1": [3.91, 0.89],
        "c2": [0.0081, 0.0199],
        "mB0_r": [57.98, 88.20],
        "mB_max_r": [86.97, 147.12],
        "mB_min_r": [28.99, 33.10],
        "C_eff": [8000.00, 39000.00],
        "t_max": [192.00, 196.00],
        "IAM_d": [0.87, 0.91],
        "dP1": [0.00, 0.00],
        "dP2": [94.6324475736, 2825.9464271206],
        "dP3": [150.2985932052, 7771.3526745817],
        "dP4": [44.5329165052, 706.4866067802],
        "Cp_fluid": [3680, 3680],
        "cap_min": [1, 1],
        "cap_max": [1.00E+10, 1.00E+10],
        "unit": ["m2", "m2"],
        "currency": ["USD-2015", "USD-2015"],
        "a": [0, 0],
        "b": [2130.9771309771, 2130.9771309771],
        "c": [1, 1],
        "d": [0, 0],
        "e": [0, 0],
        "LT_yr": [20, 20],
        "O&M_%": [5, 5],
        "IR_%": [5, 5],
        "assumption": ["IR_%", "IR_%"]
    })
    return df


# ----------------------------------------------------------------------- #
# setup photovoltaic-thermal panels
def setup_photovoltaic_thermal_panels():
    # create the dataframe
    df = pd.DataFrame({
        "Description": ["Generic PVT"],
        "code": ["PVT1"],
        "cap_min": [1],
        "cap_max": [1.00E+10],
        "unit": ["W"],
        "currency": ["USD-2015"],
        "a": [0],
        "b": [5.2],
        "c": [1],
        "d": [0],
        "e": [0],
        "LT_yr": [20],
        "O&M_%": [1],
        "IR_%": [5],
        "assumption": ["IR_%"]
    })
    return df


# ----------------------------------------------------------------------- #
# setup boilers
def setup_boilers():
    # create the dataframe
    df = pd.DataFrame({
        "Description": [
            "Conventional natural gas boiler", "Conventional natural gas boiler", "Conventional natural gas boiler",
            "Conventional oil boiler", "Conventional oil boiler", "Conventional oil boiler",
            "Condensing natural gas boiler", "Condensing natural gas boiler", "Condensing natural gas boiler"
        ],
        "code": ["BO1", "BO1", "BO1", "BO2", "BO2", "BO2", "BO3", "BO3", "BO3"],
        "type": ["gas", "gas", "gas", "oil", "oil", "oil", "gas-cond", "gas-cond", "gas-cond"],
        "fuel_code": ["Cgas", "Cgas", "Cgas", "Coil", "Coil", "Coil", "Cgas", "Cgas", "Cgas"],
        "cap_min": [1, 90000, 730000, 1, 90000, 730000, 1, 90000, 730000],
        "cap_max": [90000, 730000, 10000000000, 90000, 730000, 10000000000, 90000, 730000, 10000000000],
        "unit": ["W", "W", "W", "W", "W", "W", "W", "W", "W"],
        "min_eff_rating": ["82%", "80%", "82%", "84%", "82%", "84%", "92%", "90%", "92%"],
        "T_water_in_rating": [26.5, 26.5, 26.5, 26.5, 26.5, 26.5, 26.5, 26.5, 26.5],
        "T_water_out_rating": [82, 82, 82, 82, 82, 82, 82, 82, 82],
        "T_flue_gas_design": [126, 126, 126, 126, 126, 126, 88, 88, 88],
        "currency": ["USD-2015", "USD-2015", "USD-2015", "USD-2015", "USD-2015", "USD-2015", "USD-2015", "USD-2015", "USD-2015"],
        "a": [22505.5432372506, 38913.5254988914, 93126.3858093126, 22505.5432372506, 38913.5254988914, 93126.3858093126, 22505.5432372506, 38913.5254988914, 93126.3858093126],
        "b": [0.3048780488, 0.1219512195, 0.0155210643, 0.3048780488, 0.1219512195, 0.0155210643, 0.3048780488, 0.1219512195, 0.0155210643],
        "c": [1, 1, 1, 1, 1, 1, 1, 1, 1],
        "d": [0, 0, 0, 0, 0, 0, 0, 0, 0],
        "e": [0, 0, 0, 0, 0, 0, 0, 0, 0],
        "LT_yr": [20, 20, 20, 20, 20, 20, 20, 20, 20],
        "O&M_%": [5, 5, 5, 5, 5, 5, 5, 5, 5],
        "IR_%": [5, 5, 5, 5, 5, 5, 5, 5, 5],
        "assumption": ["", "", "", "", "", "", "", "", ""]
    })
    return df


# ----------------------------------------------------------------------- #
# setup cogeneration plants
def setup_cogeneration_plants():
    # create the dataframe
    df = pd.DataFrame({
        "Description": [
            "Natural powered otto engine with heat recovery", "Natural powered otto engine with heat recovery", "Natural powered otto engine with heat recovery",
            "Biogas powered otto engine with heat recovery", "Biogas powered otto engine with heat recovery", "Biogas powered otto engine with heat recovery",
            "Biomass furnace combined with ORC", "Biomass furnace combined with ORC", "Oil furnace combined with ORC",
            "Combined cycle gas turbine with heat recovery"
        ],
        "code": ["OEHR1", "OEHR1", "OEHR1", "OEHR2", "OEHR2", "OEHR2", "FU1", "FU1", "FU2", "CCGT1"],
        "type": ["engine", "engine", "engine", "bio-engine", "bio-engine", "bio-engine", "furnace", "furnace", "furnace", "turbine"],
        "fuel_code": ["Cgas", "Cgas", "Cgas", "Cbig", "Cbig", "Cbig", "Cwbm", "Cwbm", "Cwbm", "Cgas"],
        "cap_min": [850000, 2600000, 3500000, 180000, 280000, 900000, 1000000, 5000000, 1000000, 30000000],
        "cap_max": [2600000, 3500000, 10000000, 280000, 900000, 2600000, 5000000, 50000000, 50000000, 150000000],
        "unit": ["W", "W", "W", "W", "W", "W", "W", "W", "W", "W"],
        "elec_eff_design": ["40%", "43%", "46%", "35%", "39%", "42%", "15%", "17%", "18%", "62%"],
        "therm_eff_design": ["47%", "44%", "43%", "39%", "40%", "41%", "65%", "67%", "80%", "29%"],
        "V_power_out_design": [380, 380, 380, 380, 380, 380, 380, 380, 380, 380],
        "T_water_out_design": [100, 100, 100, 100, 100, 100, 100, 100, 100, 100],
        "T_flue_gas_design": [140, 140, 140, 140, 140, 140, 250, 250, 350, 150],
        "currency": ["USD-2015", "USD-2015", "USD-2015", "USD-2015", "USD-2015", "USD-2015", "USD-2015", "USD-2015", "USD-2015", "USD-2015"],
        "a": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        "b": [1.810, 1.810, 1.810, 1.810, 1.810, 1.810, 0.743, 0.743, 0.743, 555.8316008316],
        "c": [1, 1, 1, 1, 1, 1, 1, 1, 1, 0.5967],
        "d": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        "e": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        "LT_yr": [30, 30, 30, 30, 30, 30, 20, 20, 20, 25],
        "O&M_%": [2, 2, 2, 3, 3, 3, 5, 5, 5, 3],
        "IR_%": [5, 5, 5, 5, 5, 5, 5, 5, 5, 6],
        "assumption": ["temperatures and cost", "temperatures and cost", "temperatures and cost", "temperatures and cost", "temperatures and cost", "temperatures and cost", "all", "all", "all", "all"],
    })
    return df


# ------------------------------------------------------------------------ #
# setup heat exchangers
def setup_heat_exchangers():
    # create the dataframe
    df = pd.DataFrame({
        "Description": ["Substation heat exchanger", "Substation heat exchanger", "Substation heat exchanger", "District substation heat exchanger"],
        "code": ["HEX1", "HEX1", "HEX1", "HEX2"],
        "type": ["counter-flow, plate", "counter-flow, plate", "counter-flow, plate", "-"],
        "cap_min": [1, 80000, 100000, 0],
        "cap_max": [80000, 100000, 10000000000, 5.00E+02],
        "unit": ["W", "W", "W", "m^2"],
        "T_min_operating": [-20, -20, -20, ""],
        "T_max_operating": [160, 160, 160, ""],
        "medium_in": ["water", "water", "water", ""],
        "medium_out": ["water", "water", "water", ""],
        "currency": ["USD-2015", "USD-2015", "USD-2015", "USD-2015"],
        "a": [-346.1538461538, 5197.5051975052, -3118.5031185031, 3381],
        "b": [0.0696465696, 0, 0.0831600832, 229.8],
        "c": [1, 0, 1, 0],
        "d": [0, 0, 0, 0],
        "e": [0, 0, 0, 0],
        "LT_yr": [20, 20, 20, 20],
        "O&M_%": [5, 5, 5, 5],
        "IR_%": [5, 5, 5, 5],
        "assumption": ["all", "all", "all", "Values under 1 and above 50 are assumptions, as no datasheet values are available in this area. a_p to e_p denote the pressure drop in Pa"],
    })
    return df


# ------------------------------------------------------------------------ #
# setup vapor compression chillers
def setup_vapor_compression_chillers():
    # create the dataframe
    df = pd.DataFrame({
        "Description": [
            "Electrically operated centrifugal, water cooled",
            "Electrically operated positive displacement, water cooled",
            "Electrically operated positive displacement, water cooled",
            "Electrically operated positive displacement, water cooled",
            "Electrically operated positive displacement, water cooled",
            "Electrically operated positive displacement, water cooled"
        ],
        "code": ["CH1", "CH2", "CH2", "CH2", "CH2", "CH2"],
        "G_VALUE": [0.47, 0.4, 0.4, 0.4, 0.4, 0.4],
        "type": ["water-centrifugal", "water-reciprocating", "water-reciprocating", "water-reciprocating", "water-reciprocating", "water-reciprocating"],
        "cap_min": [1050000, 1, 260000, 530000, 1050000, 2110000],
        "cap_max": [70000000, 260000, 530000, 1050000, 2110000, 70000000],
        "unit": ["W", "W", "W", "W", "W", "W"],
        "min_eff_rating": [6.3, 4.7, 4.9, 5.3, 5.8, 6.3],
        "V_power_supply": [380, 380, 380, 380, 380, 380],
        "T_cond_design": [34.61, 34.61, 34.61, 34.61, 34.61, 34.61],
        "T_evap_design": [6.67, 6.67, 6.67, 6.67, 6.67, 6.67],
        "currency": ["USD-2015", "USD-2015", "USD-2015", "USD-2015", "USD-2015", "USD-2015"],
        "a": [1568000, 12590.9090909091, 12590.9090909091, 12590.9090909091, 12590.9090909091, 0],
        "b": [0.3049, 0.1413525499, 0.1413525499, 0.1413525499, 0.1413525499, 0.360631104],
        "c": [1, 1, 1, 1, 1, 1],
        "d": [0, 0, 0, 0, 0, 0],
        "e": [0, 0, 0, 0, 0, 0],
        "LT_yr": [25, 25, 25, 25, 25, 25],
        "O&M_%": [5, 5, 5, 5, 5, 5],
        "IR_%": [5, 5, 5, 5, 5, 5],
        "assumption": ["Fit based on RESCUE WP 2.4. Figure 18", "IR_%", "IR_%", "IR_%", "IR_%", "IR_%"]
    })
    return df


# ------------------------------------------------------------------------ #
# setup absorption chillers
def setup_absorption_chillers():
    # create the dataframe
    df = pd.DataFrame({
        "Description": [
            "LiBr single effect - indirect", "LiBr single effect - indirect",
            "LiBr double effect (dummy)  - indirect",
            "LiBr double effect - indirect", "LiBr double effect - indirect",
            "LiBr triple effect - indirect"
        ],
        "code": ["ACH1", "ACH1", "ACH2", "ACH2", "ACH2", "ACH3"],
        "type": ["single", "single", "double", "double", "double", "triple"],
        "cap_min": [0, 51150, 0, 58150, 1337450, 116300],
        "cap_max": [51150, 1176000, 58150, 1337450, 10000000000, 1628200],
        "unit": ["W", "W", "W", "W", "W", "W"],
        "min_eff_rating": [0.7, 0.7, 1, 1, 1, 1.2],
        "aux_power": [0.01, 0.01, 0.01, 0.01, 0.01, 0.01],
        "V_power_supply": [460, 460, 460, 460, 460, 460],
        "T_gen_design": [90, 90, 90, 90, 90, 90],
        "T_cond_design": [38, 38, 38, 38, 38, 38],
        "T_evap_design": [7, 7, 7, 7, 7, 7],
        "currency": ["USD-2015", "USD-2015", "USD-2015", "USD-2015", "USD-2015", "USD-2015"],
        "a": [0, 0, 0, 0, 0, 0],
        "b": [0.4395, 0.4395, 0.5297, 0.5297, 0.5297, 0.6424],
        "c": [1, 1, 1, 1, 1, 1],
        "d": [0, 0, 0, 0, 0, 0],
        "e": [0, 0, 0, 0, 0, 0],
        "LT_yr": [25, 25, 25, 25, 25, 25],
        "O&M_%": [5, 5, 5, 5, 5, 5],
        "IR_%": [5, 5, 5, 5, 5, 5],
        "assumption": ["IR_%", "IR_%", "IR_%", "IR_%", "IR_%", "IR_%"],
        "s_e": [0.42, 68.12, 0.42, 18.1, 18.1, 14.6],
        "r_e": [0.9, -3281.1, 0.9, -1350.5, -1350.5, -1171.7],
        "s_g": [0.53, 88.05, 0.53, 12.54, 12.54, 7.05],
        "r_g": [-2.5, -4216.1, -2.5, -917.3, -917.3, -504.2],
        "a_e": [-2.5, -1.45, -2.5, -2.46, -2.46, -2.14],
        "e_e": [1.8, 1.75, 1.8, 4.38, 4.38, 3.29],
        "a_g": [-2.1, -1.45, -2.1, -2.46, -2.46, -2.14],
        "e_g": [1.5, 1.75, 1.5, 4.38, 4.38, 3.29],
        "m_cw": [3.23, 81, 3.75, 68, 646, 62],
        "m_hw": [2.14, 33, 2.5, 14, 431, 10]
    })
    return df


# ------------------------------------------------------------------------ #
# setup cooling towers
def setup_cooling_towers():
    # create the dataframe
    df = pd.DataFrame({
        "Description": [
            "Centralized cooling tower", "Centralized cooling tower",
            "Centralized cooling tower", "Centralized cooling tower"
        ],
        "code": ["CT1", "CT1", "CT2", "CT2"],
        "type": ["open-circuit", "open-circuit", "closed-circuit", "closed-circuit"],
        "cap_min": [1, 10000000, 1, 10000000],
        "cap_max": [10000000, 10000000000000000, 10000000, 10000000000000000],
        "unit": ["W", "W", "W", "W"],
        "aux_power": ["1.26%", "1.26%", "3.15%", "3.15%"],
        "V_power_supply": [460, 460, 460, 460],
        "T_water_in_design": [35, 35, 39, 39],
        "T_water_out_design": [29.5, 29.5, 32, 32],
        "T_air_in_design": [24, 24, 24, 24],
        "currency": ["USD-2015", "USD-2015", "USD-2015", "USD-2015"],
        "a": [1457.3, 1457.3, 1457.3, 1457.3],
        "b": [0.0161, 0.0161, 0.0161, 0.0161],
        "c": [1, 1, 1, 1],
        "d": [0, 0, 0, 0],
        "e": [0, 0, 0, 0],
        "LT_yr": [20, 20, 20, 20],
        "O&M_%": [10, 10, 5, 5],
        "IR_%": [15, 15, 15, 15],
        "assumption": ["all", "all", "O&M_%", "all"]
    })
    return df


# ------------------------------------------------------------------------ #
# setup fuel cells
def setup_fuel_cells():
    # create the dataframe
    df = pd.DataFrame({
        "Description": ["Solid oxide fuel cell", "Solid oxide fuel cell"],
        "code": ["FC1", "FC1"],
        "cap_min": [1000, 1],
        "cap_max": [10000, 1.00E+10],
        "unit": ["W", "W"],
        "currency": ["USD-2015", "USD-2015"],
        "a": [0, 0],
        "b": [13.7214137214, 13.7214137214],
        "c": [1, 1],
        "d": [0, 0],
        "e": [0, 0],
        "LT_yr": [10, 10],
        "O&M_%": [5, 5],
        "IR_%": [5, 5],
        "assumptions": ["", "everything"]
    })
    return df


# ------------------------------------------------------------------------ #
# setup unitary air conditioners
def setup_unitary_air_conditioners():
    # create the dataframe
    df = pd.DataFrame({
        "Description": ["Air conditioner, split-system, air cooled", "Air conditioner, split-system, air cooled, ducted"],
        "code": ["AC1", "AC2"],
        "type": ["mini-split", "mini-split, ducted"],
        "cap_min": [0, 0],
        "cap_max": [19000, 19000],
        "unit": ["W", "W"],
        "rated_COP_seasonal": [3.7, 3.5],
        "V_power_supply": [230, 230],
        "T_air_indoor_rating": [27, 27],
        "T_air_outdoor_rating": [35, 35],
        "currency": ["USD-2015", "USD-2015"],
        "a": [0, 0],
        "b": [1.6, 1.6],
        "c": [1, 1],
        "d": [0, 0],
        "e": [0, 0],
        "LT_yr": [25, 25],
        "O&M_%": [5, 5],
        "IR_%": [5, 5],
        "assumption": ["all", "all"]
    })
    return df


# ------------------------------------------------------------------------ #
# setup heat pumps
def setup_heat_pumps():
    # create the dataframe
    df = pd.DataFrame({
        "Description": [
            "Geothermal heat pump - closed loop", "Geothermal heat pump - closed loop",
            "Water-source heat pump", "Water-source heat pump", "Water-source heat pump", "Water-source heat pump",
            "Air-water heat pump", "Air-water heat pump", "Air-water heat pump", "Air-water heat pump"
        ],
        "code": ["HP1", "HP1", "HP2", "HP2", "HP2", "HP2", "HP3", "HP3", "HP3", "HP3"],
        "type": ["geothermal", "geothermal", "water-source", "water-source", "water-source", "water-source", "air-source", "air-source", "air-source", "air-source"],
        "cap_min": [0, 40000, 0, 21000, 40000, 75000, 0, 21000, 40000, 75000],
        "cap_max": [40000, 100000000, 21000, 40000, 75000, 20000000, 21000, 40000, 75000, 10000000],
        "unit": ["W", "W", "W", "W", "W", "W", "W", "W", "W", "W"],
        "min_eff_rating_seasonal": [3.1, 2.8, 4.3, 4.3, 4, 3.9, 2.2, 3.3, 3.3, 3.2],
        "V_power_supply": [380, 380, 380, 380, 380, 380, 230, 230, 230, 230],
        "T_evap_design": [0, 0, 20, 20, 20, 20, 7, 7, 7, 7],
        "T_cond_design": [27, 27, 27, 27, 27, 27, 35, 35, 35, 35],
        "medium_evap_side": ["brine", "brine", "water", "water", "water", "water", "air", "air", "air", "air"],
        "medium_cond_side": ["air", "air", "air", "air", "air", "air", "water", "water", "water", "water"],
        "currency": ["USD-2015", "USD-2015", "USD-2015", "USD-2015", "USD-2015", "USD-2015", "USD-2015", "USD-2015", "USD-2015", "USD-2015"],
        "a": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        "b": [197.1175166297, 197.1175166297, 9.8592017738, 9.8592017738, 9.8592017738, 9.8592017738, 7.7, 7.7, 7.7, 7.7],
        "c": [0.49, 0.49, 1, 1, 1, 1, 1, 1, 1, 1],
        "d": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        "e": [0, 0, -0.5471507761, -0.5471507761, -0.5471507761, -0.5471507761, 0, 0, 0, 0],
        "LT_yr": [20, 20, 25, 25, 25, 25, 25, 25, 25, 25],
        "O&M_%": [1, 1, 5, 5, 5, 5, 5, 5, 5, 5],
        "IR_%": [5, 5, 6, 6, 6, 6, 6, 6, 6, 6],
        "assumption": ["", "", "", "", "", "", "cost", "cost", "cost", "cost"]
    })
    return df


# ------------------------------------------------------------------------ #
# setup thermal energy storages
def setup_thermal_energy_storages():
    # create the dataframe
    df = pd.DataFrame({
        "Description": [
            "Long-term storage tank", "Long-term storage tank",
            "Short-term storage tank - water",
            "Short-term storage tank- ice",
            "Short-term storage tank - eutectic salt",
            "Short-term storage tank - PEG400",
            "Short-term storage tank - Paraffin C14"
        ],
        "code": ["TES1", "TES1", "TES2", "TES3", "TES4", "TES5", "TES6"],
        "type": ["HEATING", "HEATING", "COOLING", "COOLING", "COOLING", "COOLING", "COOLING"],
        "cap_min": [100, 12000, 0, 0, 0, 0, 0],
        "cap_max": [12000, 10000000000, 10000000000, 10000000000, 10000000000, 10000000000, 10000000000],
        "unit": ["m3", "m3", "kWh", "kWh", "kWh", "kWh", "kWh"],
        "currency": ["USD-2015", "USD-2015", "USD-2015", "USD-2015", "USD-2015", "USD-2015", "USD-2015"],
        "a": [0, 0, 0, 0, 0, 0, 0],
        "b": [2880.6652806653, 2880.6652806653, 108, 117.9, 117.9, 156.3, 141.5],
        "c": [1, 1, 1, 1, 1, 1, 1],
        "d": [0, 0, 0, 0, 0, 0, 0],
        "e": [-295.4261954262, -295.4261954262, 0, 0, 0, 0, 0],
        "LT_yr": [25, 25, 25, 25, 25, 25, 25],
        "LT_mat_yr": [25, 25, 25, 25, 7, 7, 7],
        "O&M_%": [1, 1, 2, 2, 2, 2, 2],
        "IR_%": [6, 6, 6, 6, 6, 6, 6],
        "C_mat_%": [0, 0, 0, 0, 0, 0, 0],
        "T_PHCH_C": [0, 0, 0, 0, 4.8, 4.8, 19.7],
        "T_min_C": [70, 70, 4, -0.5, 3.5, 4.9, 4.5],
        "T_max_C": [90, 90, 13, 0.5, 4.5, 5.9, 5.5],
        "HL_kJkg": [0, 0, 0, 334, 234, 105, 230],
        "Rho_T_PHCH_kgm3": [997, 997, 997, 917, 1600, 1125, 760],
        "Cp_kJkgK": [4.19, 4.19, 4.19, 2.11, 2, 2.09, 2.14],
        "n_ch": [0.98, 0.98, 0.98, 0.98, 0.98, 0.98, 0.98],
        "n_disch": [0.96, 0.96, 0.96, 0.96, 0.96, 0.96, 0.96],
        "assumption": ["cap_min, cap_max", "cap_max", "cap_min, cap_max", "cap_min, cap_max", "cap_min, cap_max", "cap_min, cap_max", "cap_min, cap_max"]
    })
    return df


# ------------------------------------------------------------------------ #
# setup power transformers
def setup_power_transformers():
    # create the dataframe
    df = pd.DataFrame({
        "Description": ["Small power  transformer", "Medium power  transformer", "Large power transformer"],
        "code": ["TR1", "TR2", "TR3"],
        "type": ["small interconnection transformer", "medium interconnection transformer", "large interconnection transformer"],
        "cap_min": [0, 5000, 5000],
        "cap_max": [25000, 40000000, 100000000],
        "unit": ["VA", "VA", "VA"],
        "V_min_lowV_side": [1, 1, 1],
        "V_max_lowV_side": [360, 1100, 36000],
        "V_min_highV_side": [360, 1100, 36000],
        "V_max_highV_side": [1100, 36000, 100000],
        "current_form_lowV": ["AC", "AC", "AC"],
        "current_form_highV": ["AC", "AC", "AC"],
        "currency": ["USD-2015", "USD-2015", "USD-2015"],
        "a": [-346.1538461538, 5197.5051975052, -3118.5031185031],
        "b": [0.0696465696, 0, 0.0831600832],
        "c": [1, 0, 1],
        "d": [0, 0, 0],
        "e": [0, 0, 0],
        "LT_yr": [20, 20, 20],
        "O&M_%": [5, 5, 5],
        "IR_%": [5, 5, 5],
        "assumption": ["cost", "cost", "cost"]
    })
    return df


# ------------------------------------------------------------------------ #
# setup hydraulic pumps
def setup_hydraulic_pumps():
    # create the dataframe
    df = pd.DataFrame({
        "Description": ["Generic pump", "Generic pump", "Generic pump", "Generic pump"],
        "code": ["PU1", "PU1", "PU1", "PU1"],
        "cap_min": [500, 4000, 37000, 37000],
        "cap_max": [4000, 37000, 375000, 1.00E+10],
        "unit": ["W", "W", "W", "W"],
        "currency": ["USD-2015", "USD-2015", "USD-2015", "USD-2015"],
        "a": [0, 0, 0, 0],
        "b": [29.3139293139, 4.322972973, 1.0168399168, 1.0168399168],
        "c": [0.5216, 0.7464, 0.8873, 0.8873],
        "d": [0, 0, 0, 0],
        "e": [0, 0, 0, 0],
        "LT_yr": [25, 25, 25, 25],
        "O&M_%": [1, 1, 1, 1],
        "IR_%": [6, 6, 6, 6],
        "assumption": ["LT_yr", "LT_yr", "LT_yr", "all"]
    })
    return df


# ------------------------------------------------------------------------ #
# setup bore holes
def setup_bore_holes():
    # create the dataframe
    df = pd.DataFrame({
        "Description": ["Borehole"],
        "code": ["BH1"],
        "cap_min": [1],
        "cap_max": [1.00E+10],
        "unit": ["W"],
        "currency": ["USD-2015"],
        "a": [0],
        "b": [47.4279379157],
        "c": [0.74],
        "d": [0],
        "e": [0],
        "LT_yr": [50],
        "O&M_%": [0],
        "IR_%": [5],
        "assumption": [""]
    })
    return df