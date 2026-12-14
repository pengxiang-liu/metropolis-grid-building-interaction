# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script downloads and clips GlobalBuildingAtlas LoD1 buildings.
Footprints and height attributes are joined using the official tile data:
https://github.com/zhu-xlab/GlobalBuildingAtlas
"""

import os
import configparser
import argparse
import json
import sys
import re
import requests

from qgis.core import *
from qgis.PyQt import sip
from time import sleep
from tqdm import tqdm


# ----------------------------------------------------------------------- #
# main function
def request_atlas(config, args, processing, pqt):

    # get info
    city = args.city
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "collection", "atlas", city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_col = os.path.join(fp_dir, "collection")
    fp_bnd = os.path.join(fp_col, "boundary", f"{city}.geojson")
    fp_dmp = os.path.join(fp_col, "estate")
    fp_out = os.path.join(fp_dmp, "atlas.gpkg")
    for f in [fp_tmp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print("GBA.LoD1 data have already been collected.")
        return

    # prepare the boundary and select the intersecting tiles
    boundary = prepare_boundary(fp_bnd, processing)
    tiles = select_tiles(boundary, fp_tmp)
    if not tiles:
        print("No GBA.LoD1 tiles intersect the city boundary.")
        return

    # write tiles directly into one temporary geopackage
    fp_part = os.path.join(fp_dmp, "atlas.partial.gpkg")
    if os.path.exists(fp_part):
        os.remove(fp_part)
    layer = QgsVectorLayer(
        "MultiPolygon?crs=EPSG:4326&field=source:string&field=id:string"
        "&field=region:string&field=height:double(0,0)"
        "&field=var:double(0,0)",
        "atlas", "memory"
    )
    options = QgsVectorFileWriter.SaveVectorOptions()
    options.driverName = "GPKG"
    options.layerName = "atlas"
    options.fileEncoding = "UTF-8"
    writer = QgsVectorFileWriter.create(
        fp_part, layer.fields(), layer.wkbType(), layer.crs(),
        QgsProject.instance().transformContext(), options
    )
    count = 0
    try:
        if writer.hasError() != QgsVectorFileWriter.NoError:
            raise RuntimeError(writer.errorMessage())
        for i, tile in enumerate(tiles, 1):
            print(f"[{i}/{len(tiles)}] Processing tile: {tile}",
                  flush = True)
            paths = download_tile(tile, fp_tmp)
            clipped = [clip_tile(fp, boundary, processing)
                       for fp in paths[:2]]
            count += write_features(clipped, paths[2], layer, writer)
        if not writer.flushBuffer():
            raise RuntimeError(writer.lastError())
    finally:
        sip.delete(writer)

    # close and validate the result before publishing it
    result = QgsVectorLayer(fp_part, "atlas", "ogr")
    fields = ("source", "id", "region", "height", "var")
    valid = (result.isValid() and result.featureCount() == count
             and result.crs().authid() == "EPSG:4326"
             and all(name in result.fields().names() for name in fields))
    del result
    if not valid:
        raise RuntimeError("Invalid GBA.LoD1 output GeoPackage.")
    os.replace(fp_part, fp_out)
    print(f"Collected {count} GBA.LoD1 buildings for {city}.")


# ----------------------------------------------------------------------- #
# validate, repair and dissolve all city boundary features
def prepare_boundary(fp_bnd, processing):
    layer = QgsVectorLayer(fp_bnd, "boundary", "ogr")
    if not layer.isValid() or not layer.crs().isValid():
        raise ValueError(f"Invalid city boundary or CRS: {fp_bnd}")
    if layer.geometryType() != Qgis.GeometryType.Polygon:
        raise ValueError("City boundary must contain polygons.")
    layer = processing.run("native:fixgeometries", {
        "INPUT": layer, "OUTPUT": "memory:"
    })["OUTPUT"]
    layer = processing.run("native:dissolve", {
        "INPUT": layer, "OUTPUT": "memory:"
    })["OUTPUT"]
    layer = processing.run("native:reprojectlayer", {
        "INPUT": layer, "TARGET_CRS": "EPSG:3857", "OUTPUT": "memory:"
    })["OUTPUT"]
    if not any(not f.geometry().isEmpty() for f in layer.getFeatures()):
        raise ValueError("City boundary is empty.")
    return layer


# ----------------------------------------------------------------------- #
# download a file, reusing complete files and resuming partial downloads
def download_file(repository, relative, fp_tmp, progress = True):
    fp = os.path.join(fp_tmp, repository, *relative.split("/"))
    os.makedirs(os.path.dirname(fp), exist_ok = True)
    if os.path.exists(fp):
        return fp
    url = "https://huggingface.co/datasets/zhu-xlab/"
    url += f"{repository}/resolve/main/{relative}"
    for attempt in range(6):
        try:
            download_stream(url, fp, progress = progress)
            break
        except (requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
                requests.exceptions.ChunkedEncodingError):
            if attempt == 5:
                raise
            sleep(min(2 ** attempt, 30))
    return fp


# ----------------------------------------------------------------------- #
# stream a download to a partial file and resume it with HTTP byte ranges
def download_stream(url, fp, progress = True):
    partial = fp + ".part"
    offset = os.path.getsize(partial) if os.path.exists(partial) else 0
    headers = {"Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    response = requests.get(url, headers = headers, stream = True,
                            timeout = (10, 60))
    if response.status_code == 416 and offset:
        response.close()
        headers.pop("Range")
        offset = 0
        response = requests.get(url, headers = headers, stream = True,
                                timeout = (10, 60))
    with response:
        response.raise_for_status()
        encoding = response.headers.get("Content-Encoding", "identity")
        if encoding.lower() != "identity":
            raise ValueError("Cannot resume an encoded download.")
        if response.status_code == 206:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",
                                 response.headers.get("Content-Range", ""))
            if match is None:
                raise ValueError("Invalid download Content-Range.")
            start, end, total = map(int, match.groups())
            if start != offset or not start <= end < total:
                raise ValueError("Download range does not match offset.")
            expected = end + 1
        elif response.status_code == 200:
            offset = 0
            length = response.headers.get("Content-Length")
            total = int(length) if length is not None else None
            expected = total
        else:
            raise ValueError(f"Unexpected status: {response.status_code}")
        downloaded = offset
        with open(partial, "ab" if offset else "wb") as f:
            with tqdm(total = total, initial = offset, unit = "B",
                      unit_scale = True, unit_divisor = 1024,
                      desc = os.path.basename(fp),
                      file = sys.stdout, disable = not progress) as bar:
                for chunk in response.iter_content(1024 ** 2):
                    f.write(chunk)
                    downloaded += len(chunk)
                    bar.update(len(chunk))
        if any(n is not None and downloaded != n
               for n in (expected, total)):
            raise requests.exceptions.ChunkedEncodingError(
                "Download ended with an unexpected number of bytes.")
    os.replace(partial, fp)


# ----------------------------------------------------------------------- #
# display QGIS algorithm progress through tqdm
def run_processing(processing, tool, para, desc, **kwargs):
    feedback = QgsProcessingFeedback()
    with tqdm(total = 100, desc = desc, unit = "%",
              file = sys.stdout) as bar:
        feedback.progressChanged.connect(
            lambda value: bar.update(max(0, min(100, value) - bar.n))
        )
        result = processing.run(tool, para, feedback = feedback, **kwargs)
        bar.update(100 - bar.n)
    return result["OUTPUT"]


# ----------------------------------------------------------------------- #
# select tile paths using the official spatial index
def select_tiles(boundary, fp_tmp):
    fp = download_file("GBA.LoD1", "representative/lod1.geojson", fp_tmp,
                       progress = False)
    index = QgsVectorLayer(fp, "tiles", "ogr")
    if (not index.isValid() or not index.crs().isValid()
            or "tile" not in index.fields().names()):
        raise ValueError("Invalid GBA.LoD1 tile index.")
    geom = QgsGeometry.unaryUnion(
        [f.geometry() for f in boundary.getFeatures()]
    )
    geom.transform(QgsCoordinateTransform(
        boundary.crs(), index.crs(), QgsProject.instance()
    ))
    request = QgsFeatureRequest().setFilterRect(geom.boundingBox())
    return sorted({str(f["tile"]) for f in index.getFeatures(request)
                   if geom.intersects(f.geometry())})


# ----------------------------------------------------------------------- #
# download the two footprint sources and their shared height attributes
def download_tile(tile, fp_tmp):
    sources = [
        ("GBA.ODbLPolygon", f"{tile}.geojson"),
        ("GBA.LoD1", f"Polygon/{tile}.geojson"),
        ("GBA.LoD1", f"LoD1/{tile}.json")
    ]
    return [download_file(repo, path, fp_tmp) for repo, path in sources]


# ----------------------------------------------------------------------- #
# correct the source CRS, filter nearby buildings and clip their geometry
def clip_tile(fp, boundary, processing):
    layer = QgsVectorLayer(fp, "buildings", "ogr")
    if not layer.isValid():
        raise ValueError(f"Invalid GBA building tile: {fp}")
    # Official coordinates are meters, even when tagged as EPSG:4326.
    layer.setCrs(QgsCoordinateReferenceSystem("EPSG:3857"))
    if layer.featureCount() == 0:
        return layer
    context = QgsProcessingContext()
    context.setInvalidGeometryCheck(Qgis.InvalidGeometryCheck.NoCheck)
    layer = run_processing(processing, "native:extractbyextent", {
        "INPUT": layer, "EXTENT": boundary.extent(),
        "CLIP": False, "OUTPUT": "memory:"
    }, "Filtering buildings", context = context)
    layer = run_processing(processing, "native:fixgeometries", {
        "INPUT": layer, "OUTPUT": "memory:"
    }, "Repairing buildings")
    return run_processing(processing, "native:clip", {
        "INPUT": layer, "OVERLAY": boundary, "OUTPUT": "memory:"
    }, "Clipping buildings")


# ----------------------------------------------------------------------- #
# match the official string key, including absent or null properties
def building_values(feature):
    values = []
    for name in ("source", "id", "region"):
        value = feature[name] if name in feature.fields().names() else ""
        values.append(None if QgsVariantUtils.isNull(value) else value)
    return values


# ----------------------------------------------------------------------- #
# attach height attributes and append the clipped features to the output
def write_features(layers, fp_json, template, writer):
    features = (f for layer in layers for f in layer.getFeatures())
    keys = {"".join(map(str, building_values(f))) for f in features}
    if not keys:
        return 0
    # Only one full tile JSON is held in memory at a time.
    with open(fp_json, encoding = "utf-8") as f, tqdm(
        total = 1, desc = "Loading heights", unit = "file",
        file = sys.stdout
    ) as bar:
        data = json.load(f)
        bar.update(1)
    heights = {key: data[key] for key in keys if key in data}
    del data
    count = 0
    for layer in layers:
        transform = QgsCoordinateTransform(
            layer.crs(), template.crs(), QgsProject.instance()
        )
        for feature in tqdm(layer.getFeatures(),
                            total = layer.featureCount(),
                            desc = "Writing buildings", unit = "building",
                            file = sys.stdout):
            values = building_values(feature)
            attrs = heights.get("".join(map(str, values)), {})
            geom = feature.geometry()
            if geom.isEmpty():
                continue
            geom.convertToMultiType()
            geom.transform(transform)
            output = QgsFeature(template.fields())
            output.setGeometry(geom)
            output.setAttributes(values + [
                float(attrs[name]) if attrs.get(name) is not None else None
                for name in ("height", "var")
            ])
            if not writer.addFeature(output):
                raise RuntimeError(writer.lastError())
            count += 1
    return count


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "New_York",
                        help = "city name")

    # parse the arguments and return
    args = parser.parse_args()
    return args


# ----------------------------------------------------------------------- #
# entry point
if __name__ == "__main__":

    # read the configuration file
    config = configparser.ConfigParser()
    config.read("config.ini")
    # parse the command line arguments
    args = parse_option(config)

    # modify system path
    sys.path.append(config.get("qgis", "sys_plugins"))
    sys.path.append(config.get("qgis", "usr_plugins"))
    sys.path.append(os.path.join(config.get("path", "src"), "module"))
    from pyqgistool import shutdown_qgis
    
    # set temporary folder to store the intermediate files
    for v in ["TMP", "TEMP", "TMPDIR"]:
        os.environ[v] = config.get("qgis", "temp_dir")

    # set path to qgis install location
    QgsApplication.setPrefixPath(config.get("qgis", "app"), True)
    # create a reference to the QgsApplication without the GUI.
    qgis_app = QgsApplication([], False)
    try:
        # load providers
        qgis_app.initQgis()

        # load processing framework
        import processing
        from processing.core.Processing import Processing
        Processing.initialize()

        # import pyqgistool module
        import pyqgistool as pqt

        # main function
        request_atlas(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
