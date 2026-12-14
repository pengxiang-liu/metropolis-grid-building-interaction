# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

import os
import sys
import subprocess

# ----------------------------------------------------------------------- #
# annotate building attribute
def annotate_building_attribute(config, args):
    fp = os.path.join(config.get("path", "src"), "pipe", "annotate",
                      "workflow.py")
    subprocess.run([sys.executable, fp, "--city", args.city], check = True)
