# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script setup the progress bar feedback for QGIS processing.
"""

import time
from qgis.core import QgsProcessingFeedback


# ----------------------------------------------------------------------- #
# print progress bar
class ProgressWithETA(object):

    def __init__(self):
        self.start_time = time.time()
    
    def __call__(self, progress, prefix = "", suffix = "", decimals = 1, 
                 length = 100, fill = "█", printEnd = "\r"):
        """
        Prints a progress bar with an optional ETA.

        Parameters:
            progress (float): Current progress (0 to 100).
            prefix (str): Prefix string.
            suffix (str): Suffix string.
            decimals (int): Positive number of decimals in percent complete.
            length (int): Character length of the bar.
            fill (str): Bar fill character.
            printEnd (str): End character (e.g. "\r", "\r\n").
            start_time (float): Epoch time when the process started (seconds). 
            If provided, ETA is computed.
        """
        percent = ("{0:." + str(decimals) + "f}").format(progress)
        filledLength = int(length * progress / 100)
        bar = fill * filledLength + "-" * (length - filledLength)

        elapsed = time.time() - self.start_time
        total_estimated = elapsed / (progress / 100)
        remaining = total_estimated - elapsed
        eta_str = f" | ETA: {remaining:.1f}s"
        ela_str = f" | Elapsed: {elapsed:.1f}s"

        print(f"\r{prefix} |{bar}| {percent}% {suffix}{ela_str}{eta_str}", 
              end = printEnd)
        # Print New Line on Complete
        if progress == 100:
            print()


# ----------------------------------------------------------------------- #
# setup the progress bar
def setup_progress_bar_feedback():
    f = QgsProcessingFeedback()
    f.progressChanged.connect(ProgressWithETA())
    return f