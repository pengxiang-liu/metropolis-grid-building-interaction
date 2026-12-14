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
import tempfile

from qgis.core import (
    Qgis,
    QgsCoordinateReferenceSystem,
    QgsMapRendererCustomPainterJob,
    QgsMapSettings,
    QgsProject,
    QgsRectangle,
)
from qgis.PyQt.QtGui import QImage, QColor, QPainter
from qgis.PyQt.QtCore import QSize


# ----------------------------------------------------------------------- #
# export basemap to image
def export_basemap(
    extent, output_path, basemap = "Google Satellite",
    h = 512, w = 512, s = 1.0, compress = None
):
    """
    Export the basemap as an image using the QGIS API.
    Args:
    - extent: QgsRectangle, the extent to export in EPSG:3857.
    - output_path: str, the file path to save the exported image.
    - basemap: str, the name of the basemap layer to export.
    - h: int, the height of the exported image in pixels.
    - w: int, the width of the exported image in pixels.
    - s: float, the scale factor applied to the geographic extent.
    - compress: str or None, GeoTIFF compression algorithm, e.g. "LZW",
      "DEFLATE" or "ZSTD" (case-insensitive). None disables compression
      (default). Ignored for JPEG and PNG output.
    Returns:
    - None
    Raises:
    - ValueError: unsupported output format or missing basemap layer.
    - RuntimeError: project loading, layer validation or rendering failed.
    - OSError: image saving failed.
    """
    output_path = os.fspath(output_path)
    suffix = os.path.splitext(output_path)[1].lower()
    formats = {
        ".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG",
        ".tif": "TIFF", ".tiff": "TIFF"
    }
    if suffix not in formats:
        raise ValueError(f"Unsupported output format: {suffix!r}")

    # create output directory if not exists
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok = True)

    project, layer = _load_basemap(basemap)

    # create image
    img = QImage(QSize(w, h), QImage.Format.Format_RGB32)
    if img.isNull():
        raise RuntimeError(f"Failed to create output image: {w} x {h}")

    # set background color
    color = QColor(255, 255, 255)
    img.fill(color.rgb())

    map_settings = _create_map_settings(
        project, layer, extent, img.size(), color, s
    )
    _render_image(img, map_settings)

    if formats[suffix] == "TIFF":
        _save_geotiff(img, output_path, map_settings, compress)
    else:
        _save_image(img, output_path, formats[suffix])


def _load_basemap(basemap):
    """Load the project and return the requested valid layer."""
    qgis_major_version = Qgis.QGIS_VERSION_INT // 10000
    if qgis_major_version not in (3, 4):
        raise RuntimeError(f"Unsupported QGIS version: {Qgis.QGIS_VERSION}")
    fp_qgz = os.path.join(
        os.path.dirname(__file__), f"basemap_qgis{qgis_major_version}.qgz"
    )
    project = QgsProject.instance()
    if not project.read(fp_qgz):
        raise RuntimeError(f"Failed to read basemap project: {fp_qgz}")

    layers = project.mapLayersByName(basemap)
    if not layers:
        raise ValueError(f"Basemap layer not found: {basemap!r}")
    if not layers[0].isValid():
        raise RuntimeError(f"Invalid basemap layer: {basemap!r}")
    return project, layers[0]


def _create_map_settings(project, layer, extent, size, color, scale):
    """Configure the layers, extent and output size for rendering."""
    map_settings = QgsMapSettings()
    map_settings.setBackgroundColor(color)
    crs = QgsCoordinateReferenceSystem("EPSG:3857")
    map_settings.setDestinationCrs(crs)
    map_settings.setTransformContext(project.transformContext())

    map_settings.setLayers([layer])

    rect = QgsRectangle(extent)
    rect.scale(scale)
    map_settings.setExtent(rect)
    map_settings.setOutputSize(size)
    if not map_settings.hasValidSettings():
        raise RuntimeError("Invalid map settings for basemap rendering")

    return map_settings


def _render_image(img, map_settings):
    """Render the image and release the painter even on failure."""
    painter = QPainter()
    if not painter.begin(img):
        raise RuntimeError("Failed to initialize basemap painter")
    render = None
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        render = QgsMapRendererCustomPainterJob(map_settings, painter)
        render.start()
        render.waitForFinished()
        errors = render.errors()
        if errors:
            details = "; ".join(error.message for error in errors)
            raise RuntimeError(f"Basemap rendering failed: {details}")
    finally:
        if render is not None and render.isActive():
            render.cancel()
        painter.end()


def _save_image(img, output_path, image_format):
    """Save an image, raising an error if Qt cannot write it."""
    if not img.save(output_path, image_format):
        raise OSError(f"Failed to save basemap image: {output_path}")


def _save_geotiff(img, output_path, map_settings, compress):
    """Stage a georeferenced image before replacing the output file."""
    from osgeo import gdal

    gdal.UseExceptions()
    if compress is not None and not isinstance(compress, str):
        raise TypeError("compress must be an algorithm name or None")
    compression = "NONE" if compress is None else compress.strip().upper()
    if not compression:
        raise ValueError("compress must be a non-empty algorithm name or None")
    options = [f"COMPRESS={compression}"]
    if compression in {"LZW", "DEFLATE", "ZSTD"}:
        options.append("PREDICTOR=2")

    # QGIS may expand the scaled extent to match the image aspect ratio.
    extent = map_settings.visibleExtent()
    geo_transform = [
        extent.xMinimum(), extent.width() / img.width(), 0,
        extent.yMaximum(), 0, -extent.height() / img.height()
    ]

    # Keep staged output on the same filesystem as the destination.
    output_dir = os.path.dirname(os.path.abspath(output_path))
    with tempfile.TemporaryDirectory(
        prefix = "basemap_", dir = output_dir
    ) as tmp_dir:
        fp_tmp = os.path.join(tmp_dir, "render.tif")
        fp_staged = os.path.join(tmp_dir, "completed.tif")
        _save_image(img, fp_tmp, "TIFF")
        src_ds = dst_ds = None
        try:
            src_ds = gdal.Open(fp_tmp)
            if src_ds is None:
                raise OSError(f"Failed to open temporary image: {fp_tmp}")
            driver = gdal.GetDriverByName("GTiff")
            if driver is None:
                raise RuntimeError("GDAL GTiff driver is unavailable")
            dst_ds = driver.CreateCopy(
                fp_staged, src_ds, 0, options = options
            )
            if dst_ds is None:
                raise OSError(f"Failed to create GeoTIFF: {output_path}")

            dst_ds.SetGeoTransform(geo_transform)
            dst_ds.SetProjection(map_settings.destinationCrs().toWkt())
            dst_ds.FlushCache()
        finally:
            dst_ds = None
            src_ds = None

        # Publish only after writing succeeds and both datasets are closed.
        os.replace(fp_staged, output_path)
