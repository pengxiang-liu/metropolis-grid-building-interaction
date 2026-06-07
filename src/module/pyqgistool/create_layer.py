# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script creates QGIS layers for the given attributes and geometry.
"""

from qgis.core import *
from qgis.PyQt.QtCore import QMetaType


# ----------------------------------------------------------------------- #
# create empty layer
def create_empty_layer(wkb = "MultiPolygon", crs = "EPSG:4326"):
    """
    Create an empty vector layer with the given geometry type and coordinate reference system.
    Args:
    - wkb (str): The well-known binary type of the geometry (default is "MultiPolygon").
    - crs (str): The coordinate reference system (default is "EPSG:4326").
    Returns:
    - QgsVectorLayer: The created empty vector layer.
    """
    # create layer
    layer = QgsVectorLayer(wkb, "temporary", "memory")
    # start editing
    layer.startEditing()
    # change crs
    qgis_crs = QgsCoordinateReferenceSystem()
    qgis_crs.createFromString(crs)
    layer.setCrs(qgis_crs)
    # commit changes
    layer.commitChanges()
    # return
    return layer


# ----------------------------------------------------------------------- #
# create temporary layer
def create_temporary_layer(attr, geom, wkb = "MultiPolygon", crs = "EPSG:4326"):
    """
    Create a temporary vector layer with the given attributes and geometry.
    Args:
    - attr (dict): A dictionary of attribute names and values.
    - geom (QgsGeometry): The geometry of the feature.
    - wkb (str): The well-known binary type of the geometry (default is "MultiPolygon").
    - crs (str): The coordinate reference system (default is "EPSG:4326").
    Returns:
    - QgsVectorLayer: The created temporary vector layer.
    """
    # create layer
    layer = QgsVectorLayer(wkb, "temporary", "memory")
    # start editing
    layer.startEditing()
    # change crs
    qgis_crs = QgsCoordinateReferenceSystem()
    qgis_crs.createFromString(crs)
    layer.setCrs(qgis_crs)
    # add features
    feature = QgsFeature()
    feature.setGeometry(geom)
    feature.setAttributes([attr])
    # update features
    layer.dataProvider().addFeatures([feature])
    # commit changes
    layer.commitChanges()
    # return
    return layer


# ----------------------------------------------------------------------- #
# create layer from features
def create_layer_from_features(features, wkb = "MultiPolygon", crs = "EPSG:4326"):
    """
    Create a vector layer from a list of features.
    Args:
    - features (list): A list of QgsFeature objects.
    - wkb (str): The well-known binary type of the geometry (default is "MultiPolygon").
    - crs (str): The coordinate reference system (default is "EPSG:4326").
    Returns:
    - QgsVectorLayer: The created vector layer.
    """
    # field names
    field = features[0].fields().names()[1:]  # skip the fid
    assert all(f.fields().names()[1:] == field for f in features), "Error!"
    # create layer
    layer = QgsVectorLayer(wkb, "temporary", "memory")
    # start editing
    layer.startEditing()
    # change crs
    qgis_crs = QgsCoordinateReferenceSystem()
    qgis_crs.createFromString(crs)
    layer.setCrs(qgis_crs)
    # add attributes
    layer.dataProvider().addAttributes([
        QgsField(name = k, type = QMetaType.Type.QString, len = 250)
        for k in field
    ])
    # add features
    for feature in features:
        f = QgsFeature()
        f.setGeometry(feature.geometry())
        f.setAttributes([str(feature[k]) for k in field])
        layer.dataProvider().addFeature(f)
    # commit changes
    layer.commitChanges()
    # return
    return layer


# ----------------------------------------------------------------------- #
# create layer from attributes and geometry
def create_layer_from_attr_geom(attrs, geoms, wkb = "MultiPolygon", crs = "EPSG:4326"):
    """
    Create a vector layer from a list of attributes and geometries.
    Args:
    - attrs (list): A list of dictionaries of attribute names and values.
    - geoms (list): A list of QgsGeometry objects corresponding to the attributes.
    - wkb (str): The well-known binary type of the geometry (default is "MultiPolygon").
    - crs (str): The coordinate reference system (default is "EPSG:4326").
    Returns:
    - QgsVectorLayer: The created vector layer.
    """
    # remove fid
    attrs = [{k: v for k, v in attr.items() if k != "fid"} 
             for attr in attrs]
    # field names
    field = list(attrs[0].keys())  # skip the fid
    assert all(list(x.keys()) == field for x in attrs), "Error!"
    # create layer
    layer = QgsVectorLayer(wkb, "temporary", "memory")
    # start editing
    layer.startEditing()
    # change crs
    qgis_crs = QgsCoordinateReferenceSystem()
    qgis_crs.createFromString(crs)
    layer.setCrs(qgis_crs)
    # add attributes
    layer.dataProvider().addAttributes([
        QgsField(name = k, type = QMetaType.Type.QString, len = 250)
        for k in field
    ])
    # add features
    for attr, geom in zip(attrs, geoms):
        f = QgsFeature()
        f.setGeometry(geom)
        f.setAttributes([str(attr[k]) for k in field])
        layer.dataProvider().addFeature(f)
    # commit changes
    layer.commitChanges()
    # return
    return layer