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
        self.start_time = time.monotonic()
    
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
        """
        progress = max(0.0, min(100.0, progress))
        percent = ("{0:." + str(decimals) + "f}").format(progress)
        filledLength = int(length * progress / 100)
        bar = fill * filledLength + "-" * (length - filledLength)

        elapsed = time.monotonic() - self.start_time
        if progress > 0:
            remaining = elapsed * (100 - progress) / progress
            eta_str = f" | ETA: {remaining:.1f}s"
        else:
            eta_str = " | ETA: --"
        ela_str = f" | Elapsed: {elapsed:.1f}s"

        print(f"\r{prefix} |{bar}| {percent}% {suffix}{ela_str}{eta_str}", 
              end = printEnd, flush = True)
        # Print New Line on Complete
        if progress >= 100:
            print()


# ----------------------------------------------------------------------- #
# setup the progress bar
def setup_progress_bar_feedback():
    """Create feedback for one synchronous processing run.

    Algorithms do not necessarily report 100 percent. Explicitly finalize
    progress after a successful run, unless it was canceled::

        feedback = setup_progress_bar_feedback()
        result = processing.run(tool, para, feedback=feedback)
        if not feedback.isCanceled():
            feedback.setProgress(100)

    Do not finalize in a finally block: failed runs must not display completion.
    """
    f = QgsProcessingFeedback()
    f.progressChanged.connect(ProgressWithETA())
    return f
