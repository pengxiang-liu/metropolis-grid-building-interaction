# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script defines the architecture template for archetypes' operating 
schedules.
"""

import os
import re
import calendar
import pandas as pd


# ----------------------------------------------------------------------- #
# create archetypes operating schedules
def create_archetypes_operating_schedules(config, args, preference):

    # get the argument
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_arc = os.path.join(fp_dir, "preparation", "architecture")
    fp_dmp = os.path.join(fp_arc, preference, "archetypes", "use_types")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # use types
    use_types = ["assembly", "business", "educational", "factory", 
                 "high_hazard", "institutional", "mercantile", "residential", 
                 "storage", "utility"]
    for use_type in use_types:
        create_operating_schedule(config, args, fp_dmp, use_type)


# ----------------------------------------------------------------------- #
# create operating schedule for a use type
def create_operating_schedule(config, args, fp_dmp, use_type):

    # get the argument
    city = args.city
    match city:
        case _ if city in ["Chicago", "London", "Los_Angeles", "Melbourne", 
                           "New_York", "Paris", "Toronto"]:
            culture = "Western"
        case _ if city in ["Beijing", "Shanghai", "Tokyo"]:
            culture = "Eastern"
        case _ if city in ["Hong_Kong", "Singapore"]:
            culture = "Mixture"
        case _:
            raise ValueError(f"City {city} is not supported.")
    # set the path
    fp_arc = os.path.join(config.get("path", "misc"), "architecture")
    fp_sch = os.path.join(fp_arc, "operation", "schedule.xlsx")
    fp_cul = os.path.join(fp_arc, "operation", "culture.xlsx")
    # set the path
    fp_out = os.path.join(fp_dmp, f"{use_type.upper()}.csv")
    if os.path.exists(fp_out):
        print(f"File {fp_out} already exists. Skip.")
        return
    
    # read the reference schedule and culture
    df_sch = pd.read_excel(fp_sch, sheet_name = use_type.title())
    df_cul = pd.read_excel(fp_cul, sheet_name = culture)

    # headers
    header_1 = ["METADATA", "ASHRAE", use_type.upper()]
    header_2 = ["MONTHLY"]
    for month in calendar.month_abbr[1:]:
        text = use_type.replace("_", "-").title() 
        cell = df_cul[df_cul["Building type"] == text][month]
        header_2.append(extract_data(cell.values[0]))
    header_3 = ["DAY", "HOUR", "OCCUPANCY", "APPLIANCES", "LIGHTING", 
                "WATER", "HEATING", "COOLING", "PROCESSES", "SERVERS", 
                "ELECTROMOBILITY"]
    # add the culture-based schedule
    data = []
    for d in ["WEEKDAY", "SATURDAY", "SUNDAY"]:
        for h in range(1, 25):
            row = [d, h]
            for col in header_3[2:]:
                cell = df_sch[(df_sch["Day"] == d.title()) & 
                              (df_sch["Hour"] == h)][col.title()]
                row.append(extract_data(cell.values[0]))
            data.append(row)
    # export to csv
    with open(fp_out, "w") as f:
        f.write(",".join(header_1) + "\n")
        f.write(",".join(header_2) + "\n")
        f.write(",".join(header_3) + "\n")
        for row in data:
            f.write(",".join(str(x) for x in row) + "\n")


# ----------------------------------------------------------------------- #
# extract pattern
def extract_data(text):
    """
    Support formats:
    - text/data [sources]
    """
    pattern = r"^(.*?)\s*(?:\[[^\]]*\])?$"
    matches = re.match(pattern, text)
    if matches:
        return matches.group(1).strip().upper()
    else:
        raise ValueError(f"Failed to extract pattern from text: {text}")