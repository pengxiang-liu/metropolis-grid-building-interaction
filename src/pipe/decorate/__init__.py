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
# decorate the output
def decorate_output(config, args):
    fp = os.path.join(config.get("path", "src"), "pipe", "decorate",
                      "workflow.py")
    if args.debug:
        subprocess.run(["python", fp, "--city", args.city])
    else:
        os.system(f"python {fp} --city {args.city}")