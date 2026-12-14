# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""EPW weather utilities."""

import csv
import json
import os
from contextlib import contextmanager
from io import BytesIO
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.parse import urlsplit
from zipfile import ZipFile, is_zipfile

import numpy as np
import pandas as pd
from pvlib.atmosphere import rh_from_tdew
from pvlib.irradiance import dni
from pvlib.location import Location


# ----------------------------------------------------------------------- #
# write a CEA EPW from two ERA5 CSVs on the same local hourly grid
def write_era5_epw(fp_era, fp_aux, fp_out, year):
    """Write a CEA EPW from two ERA5 CSVs on the same local hourly grid.

    Shortwave and longwave radiation are hourly accumulations in J/m²,
    indexed by the start of the accumulation interval.
    """
    source, supplement, hours = read_epw_inputs(fp_era, fp_aux, year)
    offset = hours[0].utcoffset().total_seconds() / 3600
    # The ERA5 time series does not provide grid elevation.
    meta = {"TZ": offset, "altitude": 0}
    weather, location = era5_to_weather(fp_era, meta)

    records = build_epw_records(source, supplement, hours, weather)
    header = build_epw_header(fp_era, fp_aux, hours[0], location, offset)
    with atomic_output(fp_out) as f:
        csv.writer(f).writerows(header)
        records.to_csv(
            f, index = False, header = False, lineterminator = "\n"
        )


# ----------------------------------------------------------------------- #
# load and validate ERA5 inputs on the same hourly grid
def read_epw_inputs(fp_era, fp_aux, year):

    grid = ["latitude", "longitude"]
    source_columns = ["time", "sp", "u10", "v10", *grid]
    supplement_columns = ["time", "d2m", "strd", "tcc", *grid]
    source = pd.read_csv(fp_era, usecols = source_columns)
    supplement = pd.read_csv(fp_aux, usecols = supplement_columns)
    hours = pd.DatetimeIndex(pd.to_datetime(source.pop("time")))
    expected = pd.date_range(
        f"{year}-01-01", f"{year + 1}-01-01",
        tz = hours.tz, freq = "h", inclusive = "left"
    )
    if hours.tz is None or not hours.equals(expected):
        raise ValueError(
            f"Expected complete local ERA5 hours for {year}: {fp_era}"
        )
    supplement_hours = pd.DatetimeIndex(
        pd.to_datetime(supplement.pop("time"))
    )
    if not supplement_hours.equals(hours):
        raise ValueError(
            f"ERA5 supplement hours differ from {fp_era}: {fp_aux}"
        )
    coordinates = source.loc[0, grid]
    if (not source[grid].eq(coordinates).all().all()
            or not supplement[grid].eq(coordinates).all().all()):
        raise ValueError(
            f"ERA5 inputs must use the same grid point: {fp_era}, {fp_aux}"
        )
    return source, supplement, hours


# ----------------------------------------------------------------------- #
# validate weather values and arrange them in EPW column order
def build_epw_records(source, supplement, hours, weather):

    if (not np.isfinite(source.to_numpy()).all()
            or not np.isfinite(supplement.to_numpy()).all()
            or not np.isfinite(weather.to_numpy()).all()
            or not supplement["strd"].gt(0).all()
            or not supplement["tcc"].between(0, 1).all()):
        raise ValueError("Invalid ERA5 weather data.")

    temperature = weather["temp_air"].to_numpy()
    dew_point = supplement["d2m"].to_numpy() - 273.15
    dew_point = np.minimum(dew_point, temperature)
    humidity = rh_from_tdew(temperature, dew_point)
    wind_angle = np.degrees(np.arctan2(source["v10"], source["u10"]))
    wind_direction = (270 - wind_angle) % 360
    wind_speed = weather["wind_speed"].to_numpy()
    wind_direction = wind_direction.mask(wind_speed == 0, 0)
    pressure = source["sp"].round().astype(int).to_numpy()
    sky_cover = (10 * supplement["tcc"].to_numpy()).round().astype(int)
    # Use the EPW missing value for auxiliary fields not present in ERA5.
    return pd.DataFrame({
        "year": hours.year,
        "month": hours.month,
        "day": hours.day,
        "hour": hours.hour + 1,
        "minute": 60,
        "data_source_unct": "?9" * 22,
        "temp_air": temperature.round(2),
        "temp_dew": dew_point.round(2),
        "relative_humidity": humidity.round(1),
        "atmospheric_pressure": pressure,
        "etr": 9999,
        "etrn": 9999,
        "ghi_infrared": (supplement["strd"].to_numpy() / 3600).round(3),
        "ghi": weather["ghi"].to_numpy().round(3),
        "dni": weather["dni"].to_numpy().round(3),
        "dhi": weather["dhi"].to_numpy().round(3),
        "global_hor_illum": 999999,
        "direct_normal_illum": 999999,
        "diffuse_horizontal_illum": 999999,
        "zenith_luminance": 9999,
        "wind_direction": wind_direction.round(1).to_numpy(),
        "wind_speed": wind_speed.round(2),
        "total_sky_cover": sky_cover,
        "opaque_sky_cover": 99,
        "visibility": 9999,
        "ceiling_height": 99999,
        "present_weather_observation": 9,
        "present_weather_codes": 999999999,
        "precipitable_water": 999,
        "aerosol_optical_depth": 0.999,
        "snow_depth": 999,
        "days_since_last_snowfall": 99,
        "albedo": 999,
        "liquid_precipitation_depth": 999,
        "liquid_precipitation_quantity": 99,
    })


# ----------------------------------------------------------------------- #
# build the EPW location, source and calendar header
def build_epw_header(fp_era, fp_aux, first_hour, location, offset):

    source_name = os.path.basename(fp_era)
    supplement_name = os.path.basename(fp_aux)
    start_day = first_hour.day_name()
    return [
        ["LOCATION", "ERA5 grid", "-", "-", "ERA5", "000000",
         location.latitude, location.longitude, offset, location.altitude],
        ["DESIGN CONDITIONS", 0],
        ["TYPICAL/EXTREME PERIODS", 0],
        ["GROUND TEMPERATURES", 0],
        ["HOLIDAYS/DAYLIGHT SAVINGS", "No", 0, 0, 0],
        ["COMMENTS 1", f"Hourly ERA5 weather: {source_name}."],
        [
            "COMMENTS 2",
            "ERA5 dew point, longwave radiation and cloud cover: "
            f"{supplement_name}.",
        ],
        ["DATA PERIODS", 1, 1, "Data", start_day, "1/1", "12/31"],
    ]


# ----------------------------------------------------------------------- #
# convert local ERA5 data to pvlib weather at the hourly midpoint
def era5_to_weather(fp_csv, meta):

    data = pd.read_csv(fp_csv, index_col = 0)
    data.index = pd.to_datetime(data.index) + pd.Timedelta(minutes = 30)
    location = Location(
        data["latitude"].iloc[0], data["longitude"].iloc[0],
        meta["TZ"], meta["altitude"]
    )
    solar_position = location.get_solarposition(data.index)
    weather = pd.DataFrame(index = data.index)
    weather["ghi"] = (data["ssrd"] / 3600).clip(lower = 0)
    direct = (data["fdir"] / 3600).clip(lower = 0, upper = weather["ghi"])
    weather["dhi"] = weather["ghi"] - direct
    weather["dni"] = dni(
        weather["ghi"], weather["dhi"], solar_position["zenith"]
    ).fillna(0)
    weather.loc[solar_position["zenith"] >= 90, ["ghi", "dhi", "dni"]] = 0
    weather["temp_air"] = data["t2m"] - 273.15
    weather["wind_speed"] = np.hypot(data["u10"], data["v10"])
    return weather, location


# ----------------------------------------------------------------------- #
# download missing ERA5 fields for the same hourly grid point
def ensure_era5_supplement(fp_era, fp_aux, fp_key):

    if os.path.isfile(fp_aux):
        return

    columns = ["time", "latitude", "longitude"]
    source = pd.read_csv(fp_era, usecols = columns)
    hours = pd.DatetimeIndex(pd.to_datetime(source["time"]))
    if (hours.empty or hours.tz is None
            or not hours.is_monotonic_increasing):
        raise ValueError(f"Expected ordered local ERA5 hours: {fp_era}")
    latitude = float(source.loc[0, "latitude"])
    longitude = float(source.loc[0, "longitude"])
    request = build_supplement_request(hours, latitude, longitude)
    client = create_copernicus_client(fp_key)

    folder = os.path.dirname(os.path.abspath(fp_aux))
    os.makedirs(folder, exist_ok = True)
    with TemporaryDirectory(dir = folder, prefix = "era5-") as scratch:
        fp_nc = os.path.join(scratch, "supplement.nc")
        source_name = os.path.basename(fp_era)
        print(
            f"Downloading ERA5 supplement for {source_name}", flush = True
        )
        dataset = "reanalysis-era5-single-levels-timeseries"
        client.retrieve(dataset, request, fp_nc)
        data = read_era5_supplement(fp_nc, latitude, longitude)

    data = data.sort_index().tz_convert(hours.tz)
    # CDS timestamps accumulated longwave radiation at the hour end.
    data["strd"] = data["strd"].shift(-1)
    data = data.reindex(hours)[["d2m", "strd", "tcc"]]
    if not np.isfinite(data.to_numpy()).all():
        raise ValueError(f"Incomplete ERA5 supplement for {fp_era}")
    data["latitude"] = latitude
    data["longitude"] = longitude
    with atomic_output(fp_aux) as f:
        data.to_csv(f, index_label = "time")


# ----------------------------------------------------------------------- #
# prepare a CDS request covering the local ERA5 hours
def build_supplement_request(hours, latitude, longitude):

    utc_hours = hours.tz_convert("UTC")
    last_hour_end = utc_hours[-1] + pd.Timedelta(hours = 1)
    return {
        "variable": [
            "2m_dewpoint_temperature",
            "surface_thermal_radiation_downwards",
            "total_cloud_cover",
        ],
        "location": {"latitude": latitude, "longitude": longitude},
        "date": [
            utc_hours[0].strftime("%Y-%m-%d"),
            last_hour_end.strftime("%Y-%m-%d"),
        ],
        "data_format": "netcdf",
    }


# ----------------------------------------------------------------------- #
# create a Copernicus CDS client from the project configuration
def create_copernicus_client(fp_key):

    import cdsapi

    with open(fp_key, encoding = "utf-8") as f:
        cds = json.load(f)["cdsapi"]
    url = urlsplit(cds["url"])
    if (url.scheme != "https"
            or url.hostname != "cds.climate.copernicus.eu"):
        raise ValueError("Expected an HTTPS URL for the Copernicus CDS.")
    return cdsapi.Client(
        url = cds["url"], key = cds["key"], quiet = True, timeout = 30
    )


# ----------------------------------------------------------------------- #
# read CDS variables from a NetCDF file or a ZIP of NetCDF files
def read_era5_supplement(fp_nc, latitude, longitude):

    import h5py

    def read_netcdf(source):
        with h5py.File(source, "r") as f:
            grid_lat = np.asarray(f["latitude"][()]).item()
            grid_lon = np.asarray(f["longitude"][()]).item()
            if (not np.isclose(grid_lat, latitude)
                    or not np.isclose(grid_lon, longitude)):
                raise ValueError(
                    "CDS returned a different ERA5 grid point."
                )
            timestamps = f["valid_time"][:].reshape(-1)
            hours = pd.to_datetime(timestamps, unit = "s", utc = True)
            values = {
                key: f[key][:].reshape(-1)
                for key in ("d2m", "strd", "tcc") if key in f
            }
        return pd.DataFrame(values, index = hours)

    if not is_zipfile(fp_nc):
        return read_netcdf(fp_nc)
    with ZipFile(fp_nc) as archive:
        return pd.concat([
            read_netcdf(BytesIO(archive.read(name)))
            for name in archive.namelist() if name.endswith(".nc")
        ], axis = 1)


# ----------------------------------------------------------------------- #
# write a weather file atomically
@contextmanager
def atomic_output(fp_out):

    folder = os.path.dirname(os.path.abspath(fp_out))
    os.makedirs(folder, exist_ok = True)
    fp_tmp = None
    try:
        with NamedTemporaryFile(
            dir = folder, suffix = ".partial", mode = "w",
            encoding = "utf-8", newline = "", delete = False
        ) as f:
            fp_tmp = f.name
            yield f
        os.replace(fp_tmp, fp_out)
    finally:
        if fp_tmp is not None and os.path.isfile(fp_tmp):
            os.remove(fp_tmp)
