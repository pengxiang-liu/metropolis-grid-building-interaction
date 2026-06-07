# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script defines the architecture template for components' distribution.
"""

import os
import pandas as pd

from util_excel import customize_excel


# ----------------------------------------------------------------------- #
# create components distribution
def create_components_distribution(config, args, preference):

    # get the argument
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_arc = os.path.join(fp_dir, "preparation", "architecture")
    fp_dmp = os.path.join(fp_arc, preference, "components")
    fp_out = os.path.join(fp_dmp, "DISTRIBUTION.xlsx")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print(f"File {fp_out} already exists. Skip.")
        return
    
    # create the dataframe for each sheet
    sheets = {
        "THERMAL_GRID": setup_thermal_grid(),
    }
    # write to excel
    with pd.ExcelWriter(fp_out) as writer:
        for sheet_name, df in sheets.items():
            df.to_excel(writer, sheet_name = sheet_name, index = False)
    # customize the excel file
    customize_excel(fp_out)


# ----------------------------------------------------------------------- #
# setup thermal grid
def setup_thermal_grid():
    # create the dataframe
    df = pd.DataFrame({
        "Code": [
            "DN20", "DN25", "DN32", "DN40", "DN50", "DN65", "DN80", 
            "DN100", "DN125", "DN150", "DN200", "DN250", "DN300", "DN350", 
            "DN400", "DN450", "DN500", "DN600", "DN700", "DN800", "DN900", 
            "DN1000", "DN1100", "DN1200", "DN1300", "DN1400", "DN1500"
        ],
        "Pipe_DN": [
            20, 25, 32, 40, 50, 65, 80, 
            100, 125, 150, 200, 250, 300, 350, 
            400, 450, 500, 600, 700, 800, 900, 
            1000, 1100, 1200, 1300, 1400, 1500
        ],
        "D_ext_m": [
            0.0269, 0.0337, 0.0434, 0.0484, 0.0603, 0.0761, 0.0889, 0.1143, 
            0.1397, 0.1683, 0.2191, 0.2730, 0.3239, 0.3556, 0.4064, 0.4572, 
            0.5080, 0.6100, 0.7110, 0.8130, 0.9140, 1.0160, 1.1180, 1.2190, 
            1.3249, 1.4268, 1.5287
        ],
        "D_int_m": [
            0.0216, 0.0285, 0.0372, 0.0431, 0.0545, 0.0703, 0.0825, 0.1071, 
            0.1325, 0.1603, 0.2101, 0.2630, 0.3127, 0.3444, 0.3938, 0.4446, 
            0.4954, 0.5958, 0.6950, 0.7954, 0.8940, 0.9940, 1.0957, 1.1953, 
            1.2949, 1.3945, 1.4941
        ],
        "D_ins_m": [
            0.11, 0.11, 0.13, 0.13, 0.14, 0.16, 0.18, 0.23, 0.25, 0.28, 
            0.36, 0.45, 0.50, 0.56, 0.63, 0.67, 0.80, 0.90, 1.00, 1.10, 
            1.20, 1.30, 1.49, 1.62, 1.74, 1.87, 1.99
        ],
        "Vdot_min_m3s": [
            0.0001, 0.0002, 0.0003, 0.0004, 0.0007, 0.0012, 0.0016, 0.0027, 
            0.0041, 0.0061, 0.0104, 0.0163, 0.0231, 0.0280, 0.0365, 0.0465, 
            0.0577, 0.0834, 0.1133, 0.1481, 0.1869, 0.2306, 0.2798, 0.3324, 
            0.3895, 0.4511, 0.5170
        ],
        "Vdot_max_m3s": [
            0.0005, 0.0012, 0.0024, 0.0035, 0.0062, 0.0112, 0.0161, 0.0287, 
            0.0457, 0.0692, 0.1244, 0.2026, 0.2956, 0.3653, 0.4907, 0.6421, 
            0.8172, 1.2379, 1.7578, 2.3982, 3.1475, 4.0378, 5.0865, 6.2629, 
            7.5953, 9.0924, 10.7627
        ],
        "Inv_USD2015perm": [
            109.6869, 112.3040, 116.0982, 120.6199, 126.5488, 136.0147, 
            146.1618, 155.8481, 189.5965, 203.4772, 248.9155, 309.9235, 
            383.9928, 468.3304, 537.7003, 591.4670, 683.5644, 814.5945, 
            1060.7673, 1209.7253, 1596.9290, 1911.5018, 2075.2539, 2310.1445, 
            2642.2886, 2936.1902, 3234.4235
        ]
    })
    return df