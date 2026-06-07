# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script writes a vector layer to a Shapefile using the QGIS API.
"""

import os
from qgis.core import *


# ----------------------------------------------------------------------- #
# Write to an ESRI Shapefile format dataset
def layer_to_shapefile(layer, fp_out, crs = "EPSG:4326"):
    """
    Write a vector layer to an ESRI Shapefile format file.
    Args:
    - layer (QgsVectorLayer): The input vector layer.
    - fp_out (str): The output file path for the Shapefile dataset.
    - crs (str): The coordinate reference system.
    Returns:
    - None
    """
    # create output directory if not exists
    if not os.path.exists(os.path.dirname(fp_out)):
        os.makedirs(os.path.dirname(fp_out))
    
    # set the options
    options = QgsVectorFileWriter.SaveVectorOptions()
    options.driverName = "ESRI Shapefile"
    options.fileEncoding = "UTF-8"
    src_crs = layer.crs()
    dst_crs = QgsCoordinateReferenceSystem(crs)
    options.ct = QgsCoordinateTransform(
        src_crs, dst_crs, QgsProject.instance().transformContext()
    )
    transform_context = QgsProject.instance().transformContext()
    error = QgsVectorFileWriter.writeAsVectorFormatV3(
        layer, fp_out, transform_context, options
    )
    if error[0] != QgsVectorFileWriter.NoError:
        print(error)