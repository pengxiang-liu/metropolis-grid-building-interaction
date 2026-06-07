# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script is used to export basemap as an image using the QGIS API.
"""

import os

from qgis.core import *
from qgis.gui import *
from qgis.PyQt.QtGui import QImage, QColor, QPainter
from qgis.PyQt.QtCore import QSize


# ----------------------------------------------------------------------- #
# export basemap to image
def export_basemap(extent, output_path, basemap = "Google Satellite", 
                   h = 512, w = 512, s = 1.0):
    """
    Export the basemap as an image using the QGIS API.
    Args:
    - extent: QgsRectangle, the extent of the basemap to export.
    - output_path: str, the file path to save the exported image.
    - basemap: str, the name of the basemap layer to export.
    - h: int, the height of the exported image in pixels.
    - w: int, the width of the exported image in pixels.
    - s: float, the scale factor for the exported image.
    Returns:
    - None
    """
    
    # create output directory if not exists
    if not os.path.exists(os.path.dirname(output_path)):
        os.makedirs(os.path.dirname(output_path), exist_ok = True)

    # get .qgz project file
    fp_qgz = os.path.join(
        os.path.dirname(__file__), "basemap.qgz"
    )
    # get the project instance
    project = QgsProject.instance()
    project.read(fp_qgz)

    # create image
    img = QImage(QSize(w, h), QImage.Format.Format_RGB32)

    # set background color
    color = QColor(255, 255, 255)
    img.fill(color.rgb())

    # create painter
    painter = QPainter()
    painter.begin(img)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)

    # create map settings
    map_settings = QgsMapSettings()
    map_settings.setBackgroundColor(color)

    # set layers to render
    layer = project.mapLayersByName(basemap)
    map_settings.setLayers([layer[0]])

    # create a new rectangle from the extent
    rect = QgsRectangle(extent)
    # scale the rectangle by the scale factor
    rect.scale(s)
    # set the extent to the map settings
    map_settings.setExtent(rect)

    # set ouptut size
    map_settings.setOutputSize(img.size())

    # setup qgis map renderer
    render = QgsMapRendererCustomPainterJob(map_settings, painter)
    render.start()
    render.waitForFinished()
    painter.end()

    # save the image
    if os.path.splitext(output_path)[-1] in [".jpg", ".png"]:
        img.save(output_path)
    
    if os.path.splitext(output_path)[-1] in [".tif"]:

        fp_tmp = os.path.splitext(output_path)[0] + "_00.tif"
        img.save(fp_tmp)

        from osgeo import gdal, osr
        gdal.UseExceptions()  # enable errors
        # opens source dataset
        src_ds = gdal.Open(fp_tmp)
        driver = gdal.GetDriverByName("GTiff")

        # open destination dataset
        dst_ds = driver.CreateCopy(output_path, src_ds, 0)

        # specify raster location through geotransform array
        x_min, x_max = extent.xMinimum(), extent.xMaximum()
        y_min, y_max = extent.yMinimum(), extent.yMaximum()
        geo_transform = [
            x_min, (x_max - x_min) / w, 0, 
            y_max, 0, (y_min - y_max) / h
        ]

        # set location
        dst_ds.SetGeoTransform(geo_transform)

        # get raster projection
        srs = osr.SpatialReference()
        srs.ImportFromEPSG(3857)
        dest_wkt = srs.ExportToWkt()

        # set projection
        dst_ds.SetProjection(dest_wkt)

        # close files
        dst_ds = None
        src_ds = None

        # remove temporary file
        os.remove(fp_tmp)