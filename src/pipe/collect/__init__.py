# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

import os
import subprocess

# ----------------------------------------------------------------------- #
# collect the raw data
def collect_raw_data(config, args):
    fp = os.path.join(config.get("path", "src"), "pipe", "collect",
                      "workflow.py")
    if args.debug:
        subprocess.run(["python", fp, "--city", args.city])
    else:
        os.system(f"python {fp} --city {args.city}")