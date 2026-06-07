# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script writes a vector layer to a GeoJSON file using the QGIS API.
"""

import os
from qgis.core import *


# ----------------------------------------------------------------------- #
# Write to a GeoJSON format dataset using UTF-8 text encoding
def layer_to_geojson(layer, output_path, crs = "EPSG:4326"):
    """
    Write a vector layer to a GeoJSON format file.
    Args:
    - layer (QgsVectorLayer): The input vector layer.
    - output_path (str): The output file path for the GeoJSON dataset.
    - crs (str): The coordinate reference system.
    Returns:
    - None
    """

    # create output directory if not exists
    if not os.path.exists(os.path.dirname(output_path)):
        os.makedirs(os.path.dirname(output_path))

    # set the options
    options = QgsVectorFileWriter.SaveVectorOptions()
    options.driverName = "GeoJSON"
    options.fileEncoding = "UTF-8"
    src_crs = layer.crs()
    dst_crs = QgsCoordinateReferenceSystem(crs)
    options.ct = QgsCoordinateTransform(
        src_crs, dst_crs, QgsProject.instance().transformContext()
    )
    transform_contest = QgsCoordinateTransformContext()
    error = QgsVectorFileWriter.writeAsVectorFormatV3(
        layer, output_path, transform_contest, options
    )
    if error[0] != QgsVectorFileWriter.NoError:
        print(error)