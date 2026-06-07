# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script defines the architecture template for urban building energy 
modeling.
"""

import os
import configparser
import argparse
import openpyxl
import numpy as np
import pandas as pd

from tqdm import tqdm
from pvlib.iotools import read_epw
from assembly_envelope import create_assemblies_envelope
from assembly_hvac import create_assemblies_hvac
from assembly_supply import create_assemblies_supply
from component_conversion import create_components_conversion
from component_distribution import create_components_distribution
from component_feedstocks import create_components_feedstocks
from archetype_standard import create_archetypes_construction_standard
from archetype_interior import create_archetypes_interior_properties
from archetype_schedule import create_archetypes_operating_schedules


# ----------------------------------------------------------------------- #
# main function
def define_architecture(config, args):

    # get the argument
    city = args.city
    preferences = args.preferences
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dmp = os.path.join(fp_dir, "preparation", "architecture")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    for p in tqdm(preferences):
        # create the archetype templates for each preference
        create_assemblies_envelope(config, args, p)
        create_assemblies_hvac(config, args, p)
        create_assemblies_supply(config, args, p)
        create_components_conversion(config, args, p)
        create_components_distribution(config, args, p)
        create_components_feedstocks(config, args, p)
        create_archetypes_construction_standard(config, args, p)
        create_archetypes_interior_properties(config, args, p)
        create_archetypes_operating_schedules(config, args, p)
        # localization
        localize_seasonal_control(config, args, p, start_date = 15)
        localize_supply_feedstock(config, args, p)
        # modification
        fp_dst = os.path.join(fp_dmp, p)
        match p:
            case "efficient":
                modify_heating_cooling_temperature(fp_dst, +1, 2)
                modify_hot_water_demand(fp_dst, 0.9)
                modify_humidity(fp_dst, -5)
                modify_lighting(fp_dst, 0.9)
            case "wasteful":
                modify_heating_cooling_temperature(fp_dst, -1, 2)
                modify_hot_water_demand(fp_dst, 1.1)
                modify_humidity(fp_dst, +5)
                modify_lighting(fp_dst, 1.1)
            case _:
                pass


# ----------------------------------------------------------------------- #
# localize the settings for HVAC
def localize_seasonal_control(config, args, p, start_date = 15):
    # get the argument
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_epw = os.path.join(fp_dir, "collection", "weather", f"{city} (TMY).epw")
    fp_dmp = os.path.join(fp_dir, "preparation", "architecture", p)

    # analyze the epw file
    df, _ = read_epw(fp_epw)
    # get the dry bulb temperature
    month_heat = []
    month_cool = []
    for month in range(1, 13):
        v = df[df["month"] == month]["temp_air"].values
        if np.mean(v) <  18:
            month_heat.append(month)
        if np.mean(v) >= 18:
            month_cool.append(month)
    # setup the timing
    climate = 0
    if 1 in month_heat and 7 in month_cool:  # northern hemisphere
        climate = 1
        cool_starts = f"{start_date}|" + str(month_cool[0]).zfill(2)
        cool_ends = f"{start_date - 1}|" + str(month_cool[-1]).zfill(2)
        heat_starts = f"{start_date}|" + str(month_cool[-1]).zfill(2)
        heat_ends = f"{start_date - 1}|" + str(month_cool[0]).zfill(2)
    if 1 in month_cool and 7 in month_heat:  # southern hemisphere
        climate = 2
        heat_starts = f"{start_date}|" + str(month_heat[0]).zfill(2)
        heat_ends = f"{start_date - 1}|" + str(month_heat[-1]).zfill(2)
        cool_starts = f"{start_date}|" + str(month_heat[-1]).zfill(2)
        cool_ends = f"{start_date - 1}|" + str(month_heat[0]).zfill(2)
    if 1 in month_cool and 7 in month_cool:  # equatorial region
        climate = 3
        heat_starts, heat_ends = "00|00", "00|00"
        cool_starts, cool_ends = "01|01", "31|12"
    if 1 in month_heat and 7 in month_heat:  # polar region
        climate = 4
        heat_starts, heat_ends = "01|01", "31|12"
        cool_starts, cool_ends = "00|00", "00|00"
    # check the validation
    assert climate != 0, "The climate is not correct."

    # load the excel file and the sheet
    fp = os.path.join(fp_dmp, "archetypes", "CONSTRUCTION_STANDARD.xlsx")
    wb = openpyxl.load_workbook(fp)
    
    # change the heating and cooling settings
    sheet = wb["HVAC_ASSEMBLIES"]
    # change the specific columns
    table = {"G": "heat_starts", "H": "heat_ends", 
             "I": "cool_starts", "J": "cool_ends"}
    for col, val in table.items():
        assert sheet[f"{col}1"].value == val, "The column is not correct."
        for i in range(2, sheet.max_row + 1):
            if sheet[f"{col}{i}"].value == None:
                raise ValueError("The value is None.")
            if val == "heat_starts":
                sheet[f"{col}{i}"] = heat_starts
            if val == "heat_ends":
                sheet[f"{col}{i}"] = heat_ends
            if val == "cool_starts":
                sheet[f"{col}{i}"] = cool_starts
            if val == "cool_ends":
                sheet[f"{col}{i}"] = cool_ends
    
    # save the excel file
    wb.save(fp)
    # close the workbook
    wb.close()


# ----------------------------------------------------------------------- #
# localize the settings for supply feedstock
def localize_supply_feedstock(config, args, p):
    # get the argument
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dmp = os.path.join(fp_dir, "preparation", "architecture", p)

    # load the excel file and the sheet
    fp = os.path.join(fp_dmp, "archetypes", "CONSTRUCTION_STANDARD.xlsx")
    wb = openpyxl.load_workbook(fp)
    sheet_hvac = wb["HVAC_ASSEMBLIES"]
    sheet_supp = wb["SUPPLY_ASSEMBLIES"]
    assert sheet_hvac.max_row == sheet_supp.max_row, "Error!"

    # heating demand
    col_hvac, col_supp = "B", "B"
    assert sheet_hvac[f"{col_hvac}1"].value == "type_hs", "Incorrect column."
    assert sheet_supp[f"{col_supp}1"].value == "type_hs", "Incorrect column."
    for i in range(2, sheet_supp.max_row + 1):
        val_hvac = sheet_hvac[f"{col_hvac}{i}"].value
        val_supp = sheet_supp[f"{col_supp}{i}"].value
        match val_hvac:
            case _ if val_hvac[-1] in ["0"]:
                if val_supp[-1] not in ["0"]:
                    sheet_supp[f"{col_supp}{i}"] = "SUPPLY_HEATING_AS0"
            case _ if val_hvac[-1] in ["1", "2"]:
                if val_supp[-1] not in ["1", "2", "3", "4"]:
                    sheet_supp[f"{col_supp}{i}"] = "SUPPLY_HEATING_AS3"
            case _ if val_hvac[-1] in ["3", "4"]:
                if val_supp[-1] not in ["5"]:
                    sheet_supp[f"{col_supp}{i}"] = "SUPPLY_HEATING_AS5"
            case _:
                raise ValueError("The value is not correct.")
    
    # cooling demand
    col_hvac, col_supp = "C", "D"
    assert sheet_hvac[f"{col_hvac}1"].value == "type_cs", "Incorrect column."
    assert sheet_supp[f"{col_supp}1"].value == "type_cs", "Incorrect column."
    for i in range(2, sheet_supp.max_row + 1):
        val_hvac = sheet_hvac[f"{col_hvac}{i}"].value
        val_supp = sheet_supp[f"{col_supp}{i}"].value
        match val_hvac:
            case _ if val_hvac[-1] in ["0"]:
                if val_supp[-1] not in ["0"]:
                    sheet_supp[f"{col_supp}{i}"] = "SUPPLY_COOLING_AS0"
            case _ if val_hvac[-1] in ["1", "2", "3", "4"]:
                if val_supp[-1] not in ["1", "2", "3"]:
                    sheet_supp[f"{col_supp}{i}"] = "SUPPLY_COOLING_AS1"
            case _:
                raise ValueError("The value is not correct.")
    
    # hot water demand
    col_hvac, col_supp = "D", "C"
    assert sheet_hvac[f"{col_hvac}1"].value == "type_dhw", "Incorrect column."
    assert sheet_supp[f"{col_supp}1"].value == "type_dhw", "Incorrect column."
    for i in range(2, sheet_supp.max_row + 1):
        val_hvac = sheet_hvac[f"{col_hvac}{i}"].value
        val_supp = sheet_supp[f"{col_supp}{i}"].value
        match val_hvac:
            case _ if val_hvac[-1] in ["0"]:
                if val_supp[-1] not in ["0"]:
                    sheet_supp[f"{col_supp}{i}"] = "SUPPLY_HOTWATER_AS0"
            case _ if val_hvac[-1] in ["1", "2", "3"]:
                if val_supp[-1] not in ["1", "2", "3", "4", "5"]:
                    sheet_supp[f"{col_supp}{i}"] = "SUPPLY_HOTWATER_AS3"
            case _:
                raise ValueError("The value is not correct.")
    
    # electricity demand
    col_supp = "E"
    assert sheet_supp[f"{col_supp}1"].value == "type_el", "Incorrect column."
    for i in range(2, sheet_supp.max_row + 1):
        val_supp = sheet_supp[f"{col_supp}{i}"].value
        if val_supp[-1] in ["0"]:
            sheet_supp[f"{col_supp}{i}"] = "SUPPLY_ELECTRICITY_AS1"
    
    # save the excel file
    wb.save(fp)
    # close the workbook
    wb.close()


# ----------------------------------------------------------------------- #
# modify temperature settings
def modify_heating_cooling_temperature(fp_dst, multiplier, temperature = 1):

    # set the adjustment value
    adjustment = multiplier * temperature  # change temperature settings
    # initialize the temperature information
    Tc_min, Th_max = 1e3, -1e3

    # modify the temperature settings
    # set the path
    fp = os.path.join(fp_dst, "archetypes", "use_types",
                      "USE_TYPE_PROPERTIES.xlsx")
    # load the excel file and the sheet
    wb = openpyxl.load_workbook(fp)
    sheet = wb["INDOOR_COMFORT"]
    # change cooling setpoint and setback
    for col, val in {"B": "Tcs_set_C"}.items():
        assert sheet[f"{col}1"].value == val, "The column is not correct."
        for i in range(2, sheet.max_row + 1):
            sheet[f"{col}{i}"] = sheet[f"{col}{i}"].value + adjustment
            Tc_min = min(Tc_min, sheet[f"{col}{i}"].value)
    # change heating setpoint and setback
    for col, val in {"C": "Ths_set_C"}.items():
        assert sheet[f"{col}1"].value == val, "The column is not correct."
        for i in range(2, sheet.max_row + 1):
            sheet[f"{col}{i}"] = sheet[f"{col}{i}"].value - adjustment
            Th_max = max(Th_max, sheet[f"{col}{i}"].value)
    # save the excel file
    wb.save(fp)
    # close the workbook
    wb.close()

    # check the feasibility of the temperature settings
    # set the path
    fp = os.path.join(fp_dst, "assemblies", "HVAC.xlsx")
    # load the excel file and the sheet
    wb = openpyxl.load_workbook(fp)
    # check the cooling settings
    sheet = wb["COOLING"]
    checking_list = [
        {"G": "Tscs0_ahu_C", "H": "dTcs0_ahu_C"},
        {"J": "Tscs0_aru_C", "K": "dTcs0_aru_C"},
        {"M": "Tscs0_scu_C", "N": "dTcs0_scu_C"}
    ]
    for check in checking_list:
        for i in range(2, sheet.max_row + 1):
            temperature = []
            for col, val in check.items():
                assert sheet[f"{col}1"].value == val, "Wrong column."
                temperature.append(sheet[f"{col}{i}"].value)
            if "NA" not in temperature:
                Tc_set = sum(temperature)
                if Tc_set >= Tc_min:
                    raise ValueError("The cooling setting is infeasible")
    # check the heating settings
    sheet = wb["HEATING"]
    checking_list = [
        {"G": "Tshs0_ahu_C", "H": "dThs0_ahu_C"},
        {"J": "Tshs0_aru_C", "K": "dThs0_aru_C"},
        {"M": "Tshs0_shu_C", "N": "dThs0_shu_C"}
    ]
    for check in checking_list:
        for i in range(2, sheet.max_row + 1):
            temperature = []
            for col, val in check.items():
                assert sheet[f"{col}1"].value == val, "Wrong column."
                temperature.append(sheet[f"{col}{i}"].value)
            if "NA" not in temperature:
                Tc_set = sum(temperature)
                if Tc_set <= Th_max:
                    raise ValueError("The heating setting is infeasible")


# ----------------------------------------------------------------------- #
# modify hot water demand
def modify_hot_water_demand(fp_dst, factor):
    # set the path
    fp = os.path.join(fp_dst, "archetypes", "use_types",
                      "USE_TYPE_PROPERTIES.xlsx")
    # load the excel file and the sheet
    wb = openpyxl.load_workbook(fp)
    sheet = wb["INTERNAL_LOADS"]
    # modify daily hot water consumption
    for col, val in {"I": "Vww_ldp"}.items():
        assert sheet[f"{col}1"].value == val, "The column is not correct."
        for i in range(2, sheet.max_row + 1):
            sheet[f"{col}{i}"] = sheet[f"{col}{i}"].value * factor
    # save the excel file
    wb.save(fp)
    # close the workbook
    wb.close()


# ----------------------------------------------------------------------- #
# modify humidity
def modify_humidity(fp_dst, factor):
    # set the path
    fp = os.path.join(fp_dst, "archetypes", "use_types",
                      "USE_TYPE_PROPERTIES.xlsx")
    # load the excel file and the sheet
    wb = openpyxl.load_workbook(fp)
    sheet = wb["INDOOR_COMFORT"]
    for col, val in {"G": "RH_min_pc"}.items():
        assert sheet[f"{col}1"].value == val, "The column is not correct."
        for i in range(2, sheet.max_row + 1):
            sheet[f"{col}{i}"] = sheet[f"{col}{i}"].value + factor
    for col, val in {"H": "RH_max_pc"}.items():
        assert sheet[f"{col}1"].value == val, "The column is not correct."
        for i in range(2, sheet.max_row + 1):
            sheet[f"{col}{i}"] = sheet[f"{col}{i}"].value - factor
    # save the excel file
    wb.save(fp)
    # close the workbook
    wb.close()


# ----------------------------------------------------------------------- #
# modify lighting
def modify_lighting(fp_dst, factor):
    # set the path
    fp = os.path.join(fp_dst, "archetypes", "use_types",
                      "USE_TYPE_PROPERTIES.xlsx")
    # load the excel file and the sheet
    wb = openpyxl.load_workbook(fp)
    sheet = wb["INTERNAL_LOADS"]
    for col, val in {"F": "El_Wm2"}.items():
        assert sheet[f"{col}1"].value == val, "The column is not correct."
        for i in range(2, sheet.max_row + 1):
            sheet[f"{col}{i}"] = sheet[f"{col}{i}"].value * factor
    # save the excel file
    wb.save(fp)
    # close the workbook
    wb.close()


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--preferences", type = str, nargs = "+",
                        default = ["baseline", "efficient", "wasteful"],
                        help = "energy-use preferences")
    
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
    define_architecture(config, args)