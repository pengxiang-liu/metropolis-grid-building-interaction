# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script defines the architecture template for archetypes' interior 
properties (comfort and load).
"""

import os
import re
import pandas as pd

from unidecode import unidecode
from util_excel import customize_excel


# ----------------------------------------------------------------------- #
# create archetypes interior properties
def create_archetypes_interior_properties(config, args, preference):

    # get the argument
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_arc = os.path.join(fp_dir, "preparation", "architecture")
    fp_dmp = os.path.join(fp_arc, preference, "archetypes", "use_types")
    fp_out = os.path.join(fp_dmp, "USE_TYPE_PROPERTIES.xlsx")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print(f"File {fp_out} already exists. Skip.")
        return
    
    # create the dataframe for each sheet
    sheets = {
        "INDOOR_COMFORT": setup_indoor_comfort(config, args),
        "INTERNAL_LOADS": setup_internal_loads(config, args)
    }
    # write to excel
    with pd.ExcelWriter(fp_out) as writer:
        for sheet_name, df in sheets.items():
            df.to_excel(writer, sheet_name = sheet_name, index = False)
    # customize the excel file
    customize_excel(fp_out)


# ----------------------------------------------------------------------- #
# setup indoor comfort
def setup_indoor_comfort(config, args):

    # set the path
    fp_ref = os.path.join(config.get("path", "misc"), "architecture",
                          "interior", "comfort.xlsx")
    # read the reference file
    df_ref = pd.read_excel(fp_ref, sheet_name = "Comfort")

    # create the dataframe
    data = []
    for _, row in df_ref.iterrows():
        data.append({
            "code": row["Building type"].replace("-", "_").upper(),
            "Tcs_set_C": extract_data(row["Cooling setpoint"]),
            "Ths_set_C": extract_data(row["Heating setpoint"]),
            "Tcs_setb_C": extract_data(row["Cooling setback"]),
            "Ths_setb_C": extract_data(row["Heating setback"]),
            "Ve_lsp": extract_data(row["Minimum ventilation rate"]),
            "RH_min_pc": extract_data(row["Lower bound of relative humidity"]),
            "RH_max_pc": extract_data(row["Upper bound of relative humidity"])
        })
    # convert to dataframe and return
    df_out = pd.DataFrame(data)
    return df_out


# ----------------------------------------------------------------------- #
# setup internal loads
def setup_internal_loads(config, args):

    # get the argument
    city = args.city
    # set the path
    fp_arc = os.path.join(config.get("path", "misc"), "architecture")
    fp_lds = os.path.join(fp_arc, "interior", "load.xlsx")
    fp_occ = os.path.join(fp_arc, "interior", "occupancy.xlsx")
    # read the reference file
    df_lds = pd.read_excel(fp_lds, sheet_name = "Load")
    df_occ = pd.read_excel(fp_occ, sheet_name = "Occupancy")

    # define a mapping from building type to occupancy density
    def get_occ(df_row, df_occ, city):
        building_type = df_row["Building type"]
        occ_row = df_occ[df_occ["Building type"] == building_type]
        if not occ_row.empty:
            return extract_data(occ_row.iloc[0][city])
        else:
            raise ValueError("Occupancy density not found!")

    # create the dataframe
    data = []
    for _, row in df_lds.iterrows():
        data.append({
            "code": row["Building type"].replace("-", "_").upper(),
            "Occ_m2p": get_occ(row, df_occ, city),
            "Qs_Wp": extract_data(row["Sensible heat load (W/person)"]),
            "X_ghp": extract_data(row["Water vapor release (g/h/person)"]),
            "Ea_Wm2": extract_data(row["Electricity - home appliances (W/m2)"]),
            "El_Wm2": extract_data(row["Electricity - artificial lighting (W/m2)"]),
            "Epro_Wm2": extract_data(row["Electricity - industrial processes (W/m2)"]),
            "Ed_Wm2": extract_data(row["Electricity - IT equipments (W/m2)"]),
            "Vww_ldp": extract_data(row["Fresh water consumption (L/day/person)"]) * 0.5,  # assume 50% for hot water
            "Vw_ldp": extract_data(row["Fresh water consumption (L/day/person)"]),
            "Qcre_Wm2": extract_data(row["Cooling - refrigeration (W/m2)"]),
            "Qhpro_Wm2": extract_data(row["Heating - industrial processes (W/m2)"]),
            "Qcpro_Wm2": extract_data(row["Cooling - industrial processes (W/m2)"]),
            "Ev_kWveh": extract_data(row["Electricity - EV charging (kW/vehicle)"])
        })
    # convert to dataframe and return
    df_out = pd.DataFrame(data)
    return df_out


# ----------------------------------------------------------------------- #
# extract pattern
def extract_data(text):
    """
    Support formats:
    - data [sources]
    - data (notes) [sources]
    - data °C notes [sources]
    - data L/s-person notes [sources] 
    - data % notes [sources]
    """
    pattern = r"([\d\.]+)\s*(°C|L/s-person|%)?"
    matches = re.match(pattern, unidecode(text))
    if matches:
        return float(matches.group(1).strip())
    else:
        raise ValueError(f"Failed to extract pattern from text: {text}")