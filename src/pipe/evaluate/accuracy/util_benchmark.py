# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

import os
import re
from tempfile import TemporaryDirectory


MISSING_USES = {
    "", "n/a", "na", "nan", "none", "null", "<na>", "<null>",
    "not available", "unknown", "unspecified", "unavailable", "not known",
    "no data", "-"
}


# ----------------------------------------------------------------------- #
# retain benchmark attributes on the intersection, including on cached runs
def benchmark_intersection(fp_ben, fp_bld, fp_wsp, fields, use_candidates,
                           year_candidates, processing, pqt):

    from qgis.core import QgsVectorLayer

    fp_int = os.path.join(fp_wsp, "intersection.gpkg")
    source_fields = QgsVectorLayer(fp_ben, "benchmark", "ogr").fields().names()
    ut_fields = [name for name in use_candidates if name in source_fields]
    cy_fields = [name for name in year_candidates if name in source_fields]
    layer = None
    if os.path.isfile(fp_int):
        layer = QgsVectorLayer(fp_int, "intersection", "ogr")
        cached_fields = set(layer.fields().names())
        if ((ut_fields and cached_fields.isdisjoint(ut_fields)) or
                (cy_fields and cached_fields.isdisjoint(cy_fields))):
            layer = None

    if layer is None:
        with TemporaryDirectory(dir = fp_wsp) as tmp:
            fp_tmp = os.path.join(tmp, "intersection.gpkg")
            para = {"INPUT": fp_ben, "INPUT_FIELDS": fields + ut_fields + cy_fields,
                    "OVERLAY": fp_bld, "OVERLAY_FIELDS": ["uid", "area"], "OUTPUT": fp_tmp}
            processing.run("native:intersection", para, feedback = pqt.setup_progress_bar_feedback())
            os.replace(fp_tmp, fp_int)
        layer = QgsVectorLayer(fp_int, "intersection", "ogr")

    names = layer.fields().names()
    return (layer, [name for name in use_candidates if name in names],
            [name for name in year_candidates if name in names])


# ----------------------------------------------------------------------- #
# preserve the reported construction year or age band
def determine_con_year(*values):

    for value in values:
        text = str(value).strip()
        year = re.fullmatch(r"([1-9][0-9]{3})(?:\.0+)?", text)
        if year:
            return year[1]
        if re.fullmatch(r"pre-[0-9]{4}|[0-9]{4}-(?:[0-9]{4}|onwards)", text):
            return text
    return "N/A"


# ----------------------------------------------------------------------- #
# preserve the first reported property-use value, including cached aliases
def determine_use_type(*values):

    for value in values:
        if not isinstance(value, str):
            continue
        property_use = " ".join(value.split()).casefold()
        if property_use not in MISSING_USES:
            return value
    return "N/A"
