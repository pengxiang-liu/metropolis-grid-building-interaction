# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script defines the architecture template for assemblies' hvac.
"""

import os
import pandas as pd

from util_excel import customize_excel


# ----------------------------------------------------------------------- #
# create assemblies hvac
def create_assemblies_hvac(config, args, preference):
    
    # get the argument
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_arc = os.path.join(fp_dir, "preparation", "architecture")
    fp_dmp = os.path.join(fp_arc, preference, "assemblies")
    fp_out = os.path.join(fp_dmp, "HVAC.xlsx")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print(f"File {fp_out} already exists. Skip.")
        return
    
    # create the dataframe for each sheet
    sheets = {
        "HOT_WATER": setup_hot_water(),
        "HEATING": setup_heating(),
        "COOLING": setup_cooling(),
        "VENTILATION": setup_ventilation(),
        "CONTROLLER": setup_controller()
    }
    # write to excel
    with pd.ExcelWriter(fp_out) as writer:
        for sheet_name, df in sheets.items():
            df.to_excel(writer, sheet_name = sheet_name, index = False)
    # customize the excel file
    customize_excel(fp_out)


# ----------------------------------------------------------------------- #
# setup hot water
def setup_hot_water():
    # create the dataframe
    df = pd.DataFrame({
        # description of the hot water subsystem
        "Description": [
            "None",
            "High temperature water (60/10)",
            "Medium temperature water (45/10)",
            "Low temperature water (35/10)"
        ],
        # code for the hot water subsystem
        "code": ["HVAC_HOTWATER_AS0", "HVAC_HOTWATER_AS1", 
                 "HVAC_HOTWATER_AS2", "HVAC_HOTWATER_AS3"],
        # class of domestic
        "class_dhw": ["NONE", "HIGH_TEMP", "MEDIUM_TEMP", "LOW_TEMP"],
        # typical supply water temperature
        "Tsww0_C": [0, 60, 45, 35],
        # maximum heat flow permitted by hot water system per m2 gross floor area
        "Qwwmax_Wm2": [0, 500, 500, 500]
    })
    # return the dataframe
    return df


# ----------------------------------------------------------------------- #
# setup heating
def setup_heating():
    # create the dataframe
    df = pd.DataFrame({
        # description of the heating subsystem
        "Description": [
            "None",
            "Radiator (90/70)",
            "Radiator (70/55)",
            "Reverse cycle AC (40/20)",
            "Floor heating (40/35)"
        ],
        # code for the heating subsystem
        "code": ["HVAC_HEATING_AS0", "HVAC_HEATING_AS1", "HVAC_HEATING_AS2", 
                 "HVAC_HEATING_AS3", "HVAC_HEATING_AS4"],
        # class of heating
        "class_hs": ["NONE", "RADIATOR", "RADIATOR", "CENTRAL_AC", 
                     "FLOOR_HEATING"],
        # convective part of the power of the heating system in relation to 
        # the total power
        "convection_hs": [0, 1, 1, 1, 0.5],
        # maximum heat flow permitted by heating system per m2 
        # gross floor area
        "Qhsmax_Wm2": [0, 500, 500, 400, 150],
        # correction temperature of emission losses due to type of 
        # heating system
        "dThs_C": [0, 0.15, -0.1, -1.1, -0.9],
        # nominal supply temperature of the water side of 
        # the air-handling units
        "Tshs0_ahu_C": ["NA", "NA", "NA", 40, "NA"],
        # nominal temperature increase on the water side of 
        # the air-handling units
        "dThs0_ahu_C": ["NA", "NA", "NA", 20, "NA"],
        # supply air temperature of the air-handling units
        "Th_sup_air_ahu_C": ["NA", "NA", "NA", 36, "NA"],
        # nominal supply temperature of the water side of the 
        # air-recirculation units
        "Tshs0_aru_C": ["NA", "NA", "NA", 40, "NA"],
        # nominal temperature increase on the water side of the 
        # air-recirculation units
        "dThs0_aru_C": ["NA", "NA", "NA", 20, "NA"],
        # supply air temperature of the air-recirculation units
        "Th_sup_air_aru_C": ["NA", "NA", "NA", 36, "NA"],
        # nominal supply temperature of the water side of the 
        # sensible heating units
        "Tshs0_shu_C": ["NA", 90, 70, "NA", 40],
        # nominal temperature increase on the water side of the 
        # sensible heating units
        "dThs0_shu_C": ["NA", 20, 15, "NA", 5]
    })
    # return the dataframe
    return df


# ----------------------------------------------------------------------- #
# setup cooling
def setup_cooling():
    # create the dataframe
    df = pd.DataFrame({
        # description of the cooling subsystem
        "Description": [
            "None",
            "Window AC (6/15)",
            "Mini-split AC (6/15)",
            "Central AC (6/15)",
            "Heat pump (15/18)",
        ],
        # code for the cooling subsystem
        "code": ["HVAC_COOLING_AS0", "HVAC_COOLING_AS1", "HVAC_COOLING_AS2",
                 "HVAC_COOLING_AS3", "HVAC_COOLING_AS4"],
        # class of cooling
        "class_cs": ["NONE", "DECENTRALIZED_AC", "DECENTRALIZED_AC", 
                     "CENTRAL_AC", "CENTRAL_AC"],
        # convective part of the power of the cooling system in relation to
        # the total power
        "convection_cs": [0, 1, 1, 1, 0.5],
        # maximum cooling flow permitted by cooling system per m2 
        # gross floor area
        "Qcsmax_Wm2": [0, 120, 150, 500, 500],
        # correction temperature of emission losses due to type of 
        # cooling system
        "dTcs_C": [0, 0.8, 0.7, 0.5, 0.5],
        # nominal supply temperature of the water side of the 
        # air-handling units
        "Tscs0_ahu_C": ["NA", "NA", "NA", 6.5, 6.5],
        # nominal temperature increase on the water side of the 
        # air-handling units
        "dTcs0_ahu_C": ["NA", "NA", "NA", 9, 7],
        # supply air temperature of the air-handling units
        "Tc_sup_air_ahu_C": ["NA", "NA", "NA", 13, 18],
        # nominal supply temperature of the water side of the 
        # air-recirculation units
        "Tscs0_aru_C": ["NA", 6.5, 6.5, 6.5, 6.5],
        # nominal temperature increase on the water side of the 
        # air-recirculation units
        "dTcs0_aru_C": ["NA", 9, 9, 9, 4],
        # supply air temperature of the air-recirculation units
        "Tc_sup_air_aru_C": ["NA", 16, 16, 13, 13],
        # nominal supply temperature of the water side of the 
        # sensible cooling units
        "Tscs0_scu_C": ["NA", "NA", "NA", "NA", 18],
        # nominal temperature increase on the water side of the 
        # sensible cooling units
        "dTcs0_scu_C": ["NA", "NA", "NA", "NA", 3]
    })
    # return the dataframe
    return df


# ----------------------------------------------------------------------- #
# setup ventilation
def setup_ventilation():
    # create the dataframe
    df = pd.DataFrame({
        # description of the ventilation subsystem
        "Description": [
            "None",
            "Natural ventilation",
            "Hybrid ventilation",
            "Mechanical ventilation"
        ],
        # code for the ventilation subsystem
        "code": ["HVAC_VENTILATION_AS0", "HVAC_VENTILATION_AS1",
                 "HVAC_VENTILATION_AS2", "HVAC_VENTILATION_AS3"],
        # flag indicating whether the ventilation system is mechanical
        "MECH_VENT": [False, False, False, True],
        # flag indicating whether the ventilation system is natural
        "WIN_VENT": [False, True, True, True],
        # flag indicating whether the ventilation system has heat recovery
        "HEAT_REC": [False, False, False, False],
        # flag indicating whether the ventilation system has night flush
        "NIGHT_FLSH": [False, False, True, False],
        # flag indicating whether the ventilation system has economizer
        "ECONOMIZER": [False, False, False, True]
    })
    # return the dataframe
    return df


# ----------------------------------------------------------------------- #
# setup controller
def setup_controller():
    # create the dataframe
    df = pd.DataFrame({
        # description of the controller assembly
        "Description": [
            "None",
            "PID controller",
            "Smart controller",
        ],
        # code for the controller assembly
        "code": ["HVAC_CONTROLLER_AS0", "HVAC_CONTROLLER_AS1", 
                 "HVAC_CONTROLLER_AS2"],
        # correction temperature of emission losses due to control system 
        # of heating
        "dT_Qhs": [2.5, 1.2, 0.9],
        # correction temperature of emission losses due to control system 
        # of cooling
        "dT_Qcs": [-2.5, -1.2, -0.9]
    })
    # return the dataframe
    return df