# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script converts the coordinate reference system (CRS) of a geometry 
instance using the QGIS API.
"""

from qgis.core import *


# ----------------------------------------------------------------------- #
# convert the coordinate reference system (CRS) to EPSG:4326
def convert_to_crs4326(geom, original_crs):
    """
    Convert the CRS of a geometry instance to EPSG:4326.
    Args:
    - geom (QgsGeometry): The input geometry instance to be converted.
    Returns:
    - QgsGeometry: The converted geometry instance in EPSG:4326 CRS.
    - original_crs (str): The original CRS of the input geometry instance.
    """
    src = QgsCoordinateReferenceSystem(original_crs)
    dst = QgsCoordinateReferenceSystem("EPSG:4326")
    tr = QgsCoordinateTransform(src, dst, QgsProject.instance())
    clone = QgsGeometry(geom)
    clone.transform(tr)
    return clone


# ----------------------------------------------------------------------- #
# convert the coordinate reference system (CRS) to EPSG:3857
def convert_to_crs3857(geom, original_crs):
    """
    Convert the CRS of a geometry instance to EPSG:3857.
    Args:
    - geom (QgsGeometry): The input geometry instance to be converted.
    Returns:
    - QgsGeometry: The converted geometry instance in EPSG:3857 CRS.
    - original_crs (str): The original CRS of the input geometry instance.
    """
    src = QgsCoordinateReferenceSystem(original_crs)
    dst = QgsCoordinateReferenceSystem("EPSG:3857")
    tr = QgsCoordinateTransform(src, dst, QgsProject.instance())
    clone = QgsGeometry(geom)
    clone.transform(tr)
    return clone