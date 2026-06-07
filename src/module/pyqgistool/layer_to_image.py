# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script writes a vector layer to an image using the QGIS rendering 
engine.
"""

import os

from qgis.core import *
from qgis.PyQt.QtCore import QSize
from qgis.PyQt.QtGui import QImage, QColor, QPainter


# ----------------------------------------------------------------------- #
# layer to image
def layer_to_image(layer, output_path, extent = None, h = 512, w = 512, 
                   s = 1, outline_color = 'black', outline_width = 0.2, 
                   marker_color = 'red', marker_size = 2, 
                   fill_color = 'gray'):
    """
    Renders a QGIS layer to an image file.
    Args:
    - layer (QgsMapLayer): The layer to render.
    - output_path (str): The file path for the output image.
    - extent (QgsRectangle, optional): The extent to render. Defaults to layer's full extent.
    - h (int, optional): Height of the output image. Defaults to 512.
    - w (int, optional): Width of the output image. Defaults to 512.
    - s (float, optional): Scale factor for the extent. Defaults to 1.
    - outline_color (str, optional): Outline color for polygons/lines. Defaults to 'black'.
    - outline_width (float, optional): Outline width for polygons/lines. Defaults to 0.2.
    - marker_color (str, optional): Color for point markers. Defaults to 'red'.
    - marker_size (float, optional): Size for point markers. Defaults to 2.
    - fill_color (str, optional): Fill color for polygons. Defaults to 'gray'.
    """
    
    if not os.path.exists(os.path.dirname(output_path)):
        os.makedirs(os.path.dirname(output_path))
    
    # 1. initialize
    # 1.1) create image
    img = QImage(QSize(h, w), QImage.Format.Format_ARGB32_Premultiplied)
    # 1.2) set background color
    bg_color = QColor(255, 255, 255, 255) # White background
    img.fill(bg_color.rgba())
    # 1.3) create painter
    p = QPainter()
    p.begin(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    # 1.4) create map settings
    ms = QgsMapSettings()
    ms.setBackgroundColor(bg_color)

    # 2. Configure layer renderer based on geometry type
    layers = None
    if isinstance(layer, QgsVectorLayer):
        for i in ["fill_color", "outline_color", "marker_color"]:
            assert isinstance(eval(i), (str, tuple)), f"Wrong format for {i}."
        for i in ["outline_width", "marker_size"]:
            assert isinstance(eval(i), (int, float)), f"Wrong format for {i}."
        layers = [configure_layer_renderer(
            layer,
            fill_color = fill_color,
            outline_color = outline_color,
            outline_width = outline_width,
            marker_color = marker_color,
            marker_size = marker_size
        )]
    if isinstance(layer, list):
        for i in ["fill_color", "outline_color", "marker_color"]:
            assert isinstance(eval(i), list), f"Wrong format for {i}."
        for i in ["outline_width", "marker_size"]:
            assert isinstance(eval(i), list), f"Wrong format for {i}."
        layers = []
        for n, lyr in enumerate(layer):
            layers.append(configure_layer_renderer(
                lyr,
                fill_color = fill_color[n],
                outline_color = outline_color[n],
                outline_width = outline_width[n],
                marker_color = marker_color[n],
                marker_size = marker_size[n]
            ))
    # check layers
    if layers is None:
        raise ValueError("Invalid layer type.")

    # 3. add layers
    # 3.1) set layers to render
    ms.setLayers(layers)
    # 3.2) set extent
    rect = QgsRectangle(ms.fullExtent() if extent is None else extent)
    rect.scale(s)
    ms.setExtent(rect)
    # 3.3) set ouptut size
    ms.setOutputSize(img.size())
    # 3.4) setup qgis map renderer
    render = QgsMapRendererCustomPainterJob(ms, p)
    render.start()
    render.waitForFinished()
    p.end()

    # 4. save the image
    img.save(output_path)


# ----------------------------------------------------------------------- #
# configure layer renderer
def configure_layer_renderer(layer, fill_color = 'gray', 
                             outline_color = 'black', outline_width = 0.2,
                             marker_color = 'red', marker_size = 2):

    geom_type = layer.geometryType()
    symbol = None

    match geom_type:
        case QgsWkbTypes.PointGeometry | QgsWkbTypes.MultiPoint:
            symbol_props = {
                'color': format_color(marker_color),
                'size': str(marker_size) # Size needs to be a string
            }
            symbol = QgsMarkerSymbol.createSimple(symbol_props)
        case QgsWkbTypes.LineGeometry | QgsWkbTypes.MultiLineString:
            symbol_props = {
                'color': format_color(outline_color),
                'width': str(outline_width) # Width needs to be a string
            }
            symbol = QgsLineSymbol.createSimple(symbol_props)
        case QgsWkbTypes.PolygonGeometry | QgsWkbTypes.MultiPolygon:
            symbol_props = {
                'color': format_color(fill_color),
                'outline_color': format_color(outline_color),
                'outline_width': str(outline_width) # Width needs to be a string
            }
            symbol = QgsFillSymbol.createSimple(symbol_props)
        case _:
            print("Unsupported geometry type for renderer configuration.")

    if symbol:
        renderer = QgsSingleSymbolRenderer(symbol)
        layer.setRenderer(renderer)
    
    return layer


# ----------------------------------------------------------------------- #
# format color
def format_color(color):
    match color:
        case _ if isinstance(color, str):
            return color
        case _ if isinstance(color, tuple) and len(color) == 3:
            return QColor(*color)
        case _:
            raise ValueError("Invalid color format.")