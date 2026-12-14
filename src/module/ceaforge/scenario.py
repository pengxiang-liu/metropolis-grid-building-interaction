# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
Prepare CEA4 scenario input files and directories without GIS dependencies.
"""

import os
import glob
import shutil


# ----------------------------------------------------------------------- #
# copy a shapefile and its companion files
def copy_shapefile(fp_src, fp_out):
    """Copy required SHP/SHX/DBF/PRJ and available optional companion files.
    Create destination parents, overwrite files and return the absolute .shp path.

    Args:
    - fp_src (str or os.PathLike): Source .shp with required companion files.
    - fp_out (str or os.PathLike): Destination .shp path.
    """
    fp_src, fp_out = os.path.abspath(fp_src), os.path.abspath(fp_out)
    src, ext_src = os.path.splitext(fp_src)
    dst, ext_dst = os.path.splitext(fp_out)
    if ext_src.lower() != ".shp" or ext_dst.lower() != ".shp":
        raise ValueError("Shapefile paths must end with .shp.")
    files = {
        fp[len(src):].lower(): fp
        for fp in glob.glob(glob.escape(src) + ".*")
        if os.path.isfile(fp)
    }
    required = [".shp", ".shx", ".dbf", ".prj"]
    optional = [".cpg", ".qix", ".sbn", ".sbx", ".shp.xml"]
    for ext in required:
        if ext not in files:
            raise FileNotFoundError(
                f"Missing Shapefile component: {src + ext}"
            )
    for ext in required + optional:
        if ext in files:
            copy_file(files[ext], dst + ext)
    return dst + ".shp"


# ----------------------------------------------------------------------- #
# generate zone, surroundings and street geometries (reserved)
def create_geometry(*args, **kwargs):
    """Reserved for generating zone, surroundings and street geometries.

    Args:
    - *args: Reserved positional arguments.
    - **kwargs: Reserved keyword arguments.
    """
    raise NotImplementedError(
        "GIS geometry generation is not implemented."
    )


# ----------------------------------------------------------------------- #
# clip or generate terrain rasters (reserved)
def create_terrain(*args, **kwargs):
    """Reserved for clipping or generating terrain rasters.

    Args:
    - *args: Reserved positional arguments.
    - **kwargs: Reserved keyword arguments.
    """
    raise NotImplementedError("Terrain generation is not implemented.")


# ----------------------------------------------------------------------- #
# convert typology to the CEA4 schema (reserved)
def convert_typology(*args, **kwargs):
    """Reserved for converting typology to the CEA4 schema.

    Args:
    - *args: Reserved positional arguments.
    - **kwargs: Reserved keyword arguments.
    """
    raise NotImplementedError(
        "Typology version conversion is not implemented."
    )


# ----------------------------------------------------------------------- #
# copy a file, including when the source is already in the scenario
def copy_file(fp_src, fp_dst):
    """Copy a file and create parents, unless both paths identify the same file."""
    if not os.path.isfile(fp_src):
        raise FileNotFoundError(fp_src)
    os.makedirs(os.path.dirname(fp_dst), exist_ok = True)
    if not os.path.exists(fp_dst) or not os.path.samefile(fp_src, fp_dst):
        shutil.copyfile(fp_src, fp_dst)


# ----------------------------------------------------------------------- #
# copy a database directory
def copy_directory(fp_src, fp_dst):
    """Copy database contents into the destination, creating it as needed.
    Skip identical directories; reject destinations inside the source.
    """
    if not os.path.isdir(fp_src):
        raise NotADirectoryError(fp_src)
    src = os.path.normcase(os.path.realpath(fp_src))
    dst = os.path.normcase(os.path.realpath(fp_dst))
    if src == dst:
        return
    if dst.startswith(src.rstrip(os.sep) + os.sep):
        raise ValueError(
            "The database destination must not be inside its source."
        )
    shutil.copytree(
        fp_src, fp_dst, copy_function = shutil.copyfile,
        dirs_exist_ok = True
    )
