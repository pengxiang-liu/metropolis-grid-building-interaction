# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script processes the power data and outputs as a geopackage file.
"""

import os
import math
import configparser
import argparse

from qgis.core import *


# ----------------------------------------------------------------------- #
# main function
def create_power(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "preparation", "power", city)
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dmp = os.path.join(fp_dir, "preparation", "geopackage")
    fp_out = os.path.join(fp_dmp, "power.gpkg")
    for f in [fp_tmp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print("Geopackage data for power have already been prepared.")
        return
    
    # process the generator, line and cable data
    layers = []
    for i in ["generator", "line", "cable"]:
        exec(f"process_power_{i}(config, args, processing, pqt)")
        layers.append(os.path.join(fp_tmp, f"{i}.gpkg"))
    
    # package the layers into a single geopackage file
    print("Packaging the data into a single geopackage file ...")
    feedback = pqt.setup_progress_bar_feedback()
    tool = "native:package"
    para = {"LAYERS": layers, "OUTPUT": fp_out, "OVERWRITE": True,
            "SAVE_STYLES": False, "SAVE_METADATA": False}
    processing.run(tool, para, feedback = feedback)


# ----------------------------------------------------------------------- #
# process the power generator data
def process_power_generator(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "preparation", "power", city)
    fp_pow = os.path.join(config.get("path", "misc"), "electric",
                          "database")
    fp_tec = os.path.join(fp_pow, "world")
    fp_eco = os.path.join(fp_pow, "city", city)
    fp_cit = os.path.join(config.get("path", ".tmp"), "download",
                          "wikipedia", "cities_by_GDP")
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_col = os.path.join(fp_dir, "collection")
    fp_bnd = os.path.join(fp_col, "boundary", f"{city}.geojson")
    fp_wri = os.path.join(fp_col, "power", "wri")
    fp_gen = os.path.join(fp_wri, "global_power_plant_database.gpkg")
    fp_out = os.path.join(fp_tmp, "generator.gpkg")
    for f in [fp_tmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # read the reference data
    reference, economy = {}, {}
    for fn in sorted(os.listdir(fp_tec)):
        if fn.endswith(".csv"):
            reference[fn[:-4]] = pd.read_csv(os.path.join(fp_tec, fn))
            economy[fn[:-4]] = pd.read_csv(os.path.join(fp_eco, fn))

    # read the city data
    cities = []
    for i in ["selection", "remaining"]:
        fp = os.path.join(fp_cit, f"cities_{i}.gpkg")
        layer = QgsVectorLayer(fp, "temporary", "ogr")
        for f in layer.getFeatures():
            point = f.geometry().asPoint()
            gdp = float(f["gdp"])
            if f["city_ascii"] == city.replace("_", " "):
                point_cit, gdp_cit = point, gdp
            else:
                cities.append((point, gdp))

    # distance-area measurement
    qda = QgsDistanceArea()
    qda.setSourceCrs(QgsCoordinateReferenceSystem("EPSG:4326"),
                     QgsProject.instance().transformContext())
    qda.setEllipsoid("WGS84")

    # read the geopackage data
    layer_gen = QgsVectorLayer(fp_gen, "temporary", "ogr")
    layer_bnd = QgsVectorLayer(fp_bnd, "temporary", "ogr")
    if not layer_gen.isValid() or not layer_bnd.isValid():
        raise ValueError(f"Invalid power or boundary layer for {city}.")
    admin_boundary = next(layer_bnd.getFeatures()).geometry()
    
    # create the dataframe
    attrs, geoms = [], []
    for f in layer_gen.getFeatures():
        k = str(f["source"]).lower()
        if k not in reference:
            continue
        df_tec = reference[k]
        cap_uid = float(f["capacity"].split(" ")[0])
        cap_tec = df_tec["rated net capacity (MW)"].values
        idx_tec = (abs(cap_tec - cap_uid)).argmin()
        tec = df_tec.iloc[idx_tec]
        df_eco = economy[k]
        df_eco = df_eco[df_eco["no."] == tec["no."]]
        if len(df_eco) != 1:
            raise ValueError(f"No unique generation cost for {k} in {city}.")
        eco = df_eco.iloc[0]
        if eco["rated net capacity (MW)"] != cap_tec[idx_tec]:
            raise ValueError(f"Inconsistent generation capacity for {k} "
                             f"in {city}.")
        ratio = cap_uid / cap_tec[idx_tec]
        ramp = "maximum ramp rate (% of rated net capacity/min)"
        ci = "direct fossil CO2 intensity (tCO2/MWh)"
        point = f.geometry().asPoint()
        inside = admin_boundary.intersects(f.geometry())
        availability = 1.0
        if not inside:
            distance = 1.2 * qda.measureLine(point, point_cit)
            gdp = sum(g for p, g in cities
                      if qda.measureLine(point, p) < distance)
            availability = round(gdp_cit / (gdp_cit + gdp), 2)
        attrs.append({
            "uid": f["uid"],
            "lon": point.x(),
            "lat": point.y(),
            "inside": inside,
            "availability": availability,
            "fuel": k,
            "capacity (MW)": cap_uid,
            "p_min (p.u.)": tec["minimum stable net output (MW)"]
                           / cap_tec[idx_tec],
            "p_max (p.u.)": tec["maximum net output (MW)"]
                           / cap_tec[idx_tec],
            "min_ut (h)": tec["minimum up time (h)"],
            "min_dt (h)": tec["minimum down time (h)"],
            "max_ru (p.u./min)": tec[ramp] / 100,
            "max_rd (p.u./min)": tec[ramp] / 100,
            "annual_on_off": tec["annual start-up limit (starts/year)"],
            "carbon_intensity (tCO2/MWh)": tec[ci],
            "cost_gen ($/MWh)": eco["variable generation cost (2025 USD/MWh)"],
            "cost_su ($)": eco["start-up cost (2025 USD/start)"] * ratio,
            "cost_sd ($)": eco["shut-down cost (2025 USD/shutdown)"] * ratio,
        })
        geoms.append(f.geometry())

    # export the refactored layer as a new geopackage file
    export_power_layer(attrs, geoms, "Point", fp_out, pqt)


# ----------------------------------------------------------------------- #
# process the overhead power line data
def process_power_line(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "preparation", "power", city)
    fp_cit = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_ref = os.path.join(config.get("path", "misc"), "electric",
                          "database", "country")
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_col = os.path.join(fp_dir, "collection")
    fp_bnd = os.path.join(fp_col, "boundary", f"{city}.geojson")
    fp_osm = os.path.join(fp_col, "power", "quickosm")
    fp_pkg = os.path.join(fp_osm, "line.gpkg")
    fp_dif = os.path.join(fp_tmp, "line_difference.gpkg")
    fp_out = os.path.join(fp_tmp, "line.gpkg")
    for f in [fp_tmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # read the reference data
    cities = pd.read_csv(fp_cit)
    region = cities[cities["city_ascii"] == city]["country/region"].iloc[0]
    country, region = {
        "China": ("China", "mainland china"),
        "Hong Kong": ("China", "hong kong"),
    }.get(region, (region, "national"))
    fn = os.path.join(country.replace(" ", "_"), "transmission.csv")
    reference = pd.read_csv(os.path.join(fp_ref, fn))
    reference = reference[reference["applicable region"] == region]

    # difference and refactor the overhead line layer
    attrs, geoms = [], []
    uri = fp_pkg + "|layername=line_lines"
    layer = QgsVectorLayer(uri, "temporary", "ogr")
    if not layer.isValid():
        layer = QgsVectorLayer(fp_pkg, "temporary", "ogr")
        if not layer.isValid() or layer.featureCount() != 0:
            raise ValueError(f"Invalid power line layer: {uri}")
    if layer.featureCount() != 0:
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:difference"
        para = {"INPUT": layer, "OVERLAY": fp_bnd, "OUTPUT": fp_dif}
        processing.run(tool, para, feedback = feedback)
        layer = QgsVectorLayer(fp_dif, "temporary", "ogr")
        for f in layer.getFeatures():
            attr = get_power_transmission_attr(f, "line", reference)
            if attr is not None:
                attrs.append(attr)
                geoms.append(f.geometry())

    # export the refactored layer as a new geopackage file
    export_power_layer(attrs, geoms, "MultiLineString", fp_out, pqt)


# ----------------------------------------------------------------------- #
# process the underground power cable data
def process_power_cable(config, args, processing, pqt):

    # get the argument
    city = args.city
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox",
                          "preparation", "power", city)
    fp_cit = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_ref = os.path.join(config.get("path", "misc"), "electric",
                          "database", "country")
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_col = os.path.join(fp_dir, "collection")
    fp_bnd = os.path.join(fp_col, "boundary", f"{city}.geojson")
    fp_osm = os.path.join(fp_col, "power", "quickosm")
    fp_pkg = os.path.join(fp_osm, "cable.gpkg")
    fp_dif = os.path.join(fp_tmp, "cable_difference.gpkg")
    fp_out = os.path.join(fp_tmp, "cable.gpkg")
    for f in [fp_tmp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # read the reference data
    cities = pd.read_csv(fp_cit)
    region = cities[cities["city_ascii"] == city]["country/region"].iloc[0]
    country, region = {
        "China": ("China", "mainland china"),
        "Hong Kong": ("China", "hong kong"),
    }.get(region, (region, "national"))
    fn = os.path.join(country.replace(" ", "_"), "transmission.csv")
    reference = pd.read_csv(os.path.join(fp_ref, fn))
    reference = reference[reference["applicable region"] == region]

    # difference and refactor the underground cable layer
    attrs, geoms = [], []
    uri = fp_pkg + "|layername=cable_lines"
    layer = QgsVectorLayer(uri, "temporary", "ogr")
    if not layer.isValid():
        layer = QgsVectorLayer(fp_pkg, "temporary", "ogr")
        if not layer.isValid() or layer.featureCount() != 0:
            raise ValueError(f"Invalid power cable layer: {uri}")
    if layer.featureCount() != 0:
        feedback = pqt.setup_progress_bar_feedback()
        tool = "native:difference"
        para = {"INPUT": layer, "OVERLAY": fp_bnd, "OUTPUT": fp_dif}
        processing.run(tool, para, feedback = feedback)
        layer = QgsVectorLayer(fp_dif, "temporary", "ogr")
        for f in layer.getFeatures():
            attr = get_power_transmission_attr(f, "cable", reference)
            if attr is not None:
                attrs.append(attr)
                geoms.append(f.geometry())

    # export the refactored layer as a new geopackage file
    export_power_layer(attrs, geoms, "MultiLineString", fp_out, pqt)


# ----------------------------------------------------------------------- #
# get the first numeric value of an optional OSM attribute
def get_power_number(feature, name):

    if name not in feature.fields().names():
        return None
    try:
        value = float(str(feature[name]).split(";")[0])
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


# ----------------------------------------------------------------------- #
# get the transmission attributes from the regional reference data
def get_power_transmission_attr(feature, source, reference):

    voltage = get_power_number(feature, "voltage")
    frequency = get_power_number(feature, "frequency")
    if voltage is None or voltage < 60000 or frequency == 0:
        return None
    names = feature.fields().names()
    if "osm_id" not in names or feature["osm_id"] == None:
        return None
    if "current" in names and str(feature["current"]).lower() == "dc":
        return None
    location = str(feature["location"]).lower() if "location" in names \
               else ""
    line_type = "overhead" if source == "line" else "underground"
    locations = ["overhead", "overground"] if source == "line" \
                else ["underground"]
    if location not in ["", "none", "null"] + locations:
        return None
    df = reference[reference["line type"] == line_type]
    if df.empty:
        return None
    voltage = voltage / 1000
    ratings = df["nominal AC line-to-line voltage (kV)"].values
    row = df.iloc[(abs(ratings - voltage)).argmin()]

    # prefer circuit tags, then phase cables, then the regional default
    circuit = get_power_number(feature, "circuits")
    if circuit is None or circuit < 1 or not circuit.is_integer():
        cables = get_power_number(feature, "cables")
        if cables is not None and cables >= 3 and cables % 3 == 0:
            circuit = cables / 3
        else:
            circuit = row["typical circuits per route (circuits)"]
    capacity = "estimated thermal active power capacity per circuit (MW)"
    return {
        "uid": "osm_way_" + str(feature["osm_id"]),
        "circuit": int(circuit),
        "voltage (kV)": voltage,
        "capacity (MW)": row[capacity] * circuit,
    }


# ----------------------------------------------------------------------- #
# export a power layer, including an empty layer with the correct geometry
def export_power_layer(attrs, geoms, wkb, fp_out, pqt):

    if len(attrs) > 0:
        layer = pqt.create_layer_from_attr_geom(attrs, geoms, wkb = wkb)
    else:
        layer = pqt.create_empty_layer(wkb = wkb)
    pqt.layer_to_geopackage(layer, fp_out, crs = "EPSG:4326")


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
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
    import sys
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
        # import pandas after QGIS initialization
        import pandas as pd

        # main function
        create_power(config, args, processing, pqt)
    finally:
        shutdown_qgis(qgis_app)
