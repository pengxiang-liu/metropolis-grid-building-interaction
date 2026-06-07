# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

import os
import configparser
import argparse
import openpyxl
import re
import pandas as pd
import numpy as np
import bibtexparser as bp

from collections import Counter
from tqdm import tqdm


# ----------------------------------------------------------------------- #
# output assembly
def output_assembly(config, args):

    # get the arguments
    city = args.city  # city
    # set the path
    fp_ref = os.path.join(config.get("path", "misc"), "architecture", 
                          "TBD", f"{city}.xlsx")
    fp_tmp = os.path.join(config.get("path", ".tmp"), "sandbox", 
                          "decoration")
    fp_cit = os.path.join(config.get("path", "misc"), "citation")
    fp_csv = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_dmp = os.path.join(fp_tmp, f"{city}")
    fp_out = os.path.join(fp_dmp, "citation.bib")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print("Workbook for assembly have already been created,.")
        return

    print("Creating the workbook for assembly ...")
    
    # create the unique url mapper to identify the unique sources
    mapper = get_unique_url_mapper(config, args)
    
    # get the city code
    df = pd.read_csv(fp_csv)
    code = df[df["city_ascii"] == city]["airport"].values[0]

    # define the assembly functions
    functions = [
        create_envelope_category, create_envelope_wall, create_envelope_roof,
        create_envelope_floor, create_envelope_window,
        create_hvac_p1, create_hvac_p2, create_supply_feedstock
    ]

    # create the bibliography and get the cited sources
    bib = []
    for fun in tqdm(functions):
        bib = fun(mapper, fp_ref, fp_dmp, code, bib)

    # refactor the bibliography
    bib_out = bp.bibdatabase.BibDatabase()
    entries = []
    for key in ["envelope", "hvac", "supply"]:
        fp_bib = os.path.join(fp_cit, key, f"{city}.bib")
        with open(fp_bib, "r", encoding = "utf-8") as f:
            bib_db = bp.load(f)
        for entry in bib_db.entries:
            entry["ID"] = f"{code}-{key}-{entry["ID"].split("_")[-1]}"
            if entry["ID"] in bib:
                # customize the entry type for better visualization
                for k, v in entry.items():
                    if v.startswith("{{") and v.endswith("}}"):
                        entry[k] = v[1:-1]
                    if "}} and {{" in v:
                        entry[k] = v.replace("}} and {{", "} and {")
                    if v == "n.d.":
                        entry[k] = ""
                entries.append(entry)
    bib_out.entries = entries

    # output
    with open(fp_out, "w", encoding = "utf-8") as f:
        bp.dump(bib_out, f)


# ----------------------------------------------------------------------- #
# get unique url mapper
def get_unique_url_mapper(config, args):
    """
    Get the mapping between source keys and unique URLs to identify the 
    unique sources.
    """
    # set the path
    fp_csv = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_arc = os.path.join(config.get("path", "misc"), "architecture")

    # get the city list
    src_mapper, url_mapper = {}, {}
    df_csv = pd.read_csv(fp_csv)
    for _, row in df_csv.iterrows():
        city, code = row["city_ascii"], row["airport"]
        for key in ["envelope", "hvac", "supply"]:
            fp = os.path.join(fp_arc, key, f"{city}.xlsx")
            df = pd.read_excel(fp, sheet_name = "Sources")
            for n in range(len(df)):
                src = df.iloc[n]["Source key"]
                url = df.iloc[n]["URL"]
                uid = f"{code}-{key}-{src}"
                if url not in url_mapper:
                    url_mapper[url] = uid
                    src_mapper[uid] = uid
                else:
                    src_mapper[uid] = url_mapper[url]

    # return the mapping result (uid -> firstly appearing uid)
    return src_mapper


# ----------------------------------------------------------------------- #
# create the category sheet
def create_envelope_category(mapper, fp_ref, fp_dmp, code, bib, key = "envelope"):

    # set the output path
    fp_src = fp_ref.replace("TBD", key)
    fp_out = os.path.join(fp_dmp, "envelope_category.xlsx")
    # read the source file
    df_src = pd.read_excel(fp_src, sheet_name = "Categorization")
    styles = list(dict.fromkeys(df_src["Era"].tolist()))

    # create the dataframe
    data = []
    for n, style in enumerate(styles):
        df = df_src[df_src["Era"] == style]
        for i in range(2):
            time = "Historic" if n == 0 else style
            text = df.iloc[i]["Representative architectural style / massing"]
            info, sources = extract_pattern(text)
            cite = [mapper[f"{code}-{key}-{s}"] for s in sources]
            for c in cite:
                if c not in bib:
                    if c.startswith(code):
                        bib.append(c)
                    else:
                        bib.insert(0, c)
            index = [bib.index(c) for c in cite]
            order = [cite[i] for i in np.argsort(index)]
            data.append({
                "Era": time if i == 0 else "",
                "Types": "Res." if i == 0 else "Com.",
                "Architectural Styles and Characteristics": info,
                "Source(s)": f"cite[{','.join(order)}]",
            })
    
    # convert to dataframe and save
    df = pd.DataFrame(data)
    df.to_excel(fp_out, index = False)

    # merge cells for the era column
    wb = openpyxl.load_workbook(fp_out)
    ws = wb.active
    for i in range(2, len(df) + 2, 2):
        ws.merge_cells(
            start_row = i, start_column = 1, 
            end_row = i + 1, end_column = 1
        )
    wb.save(fp_out)

    # return the updated bibliography
    return bib


# ----------------------------------------------------------------------- #
# create the wall sheet
def create_envelope_wall(mapper, fp_ref, fp_dmp, code, bib, key = "envelope"):

    # set the output path
    fp_src = fp_ref.replace("TBD", key)
    fp_out = os.path.join(fp_dmp, "envelope_wall.xlsx")
    # read the source file
    df_src = pd.read_excel(fp_src, sheet_name = "Walls")
    styles = list(dict.fromkeys(df_src["Era"].tolist()))
    fields = [
        "Solar absorption coefficient", 
        "External surface emissivity",
        "Spectral reflectance", 
        "Thermal transmittance (W/m²K)"
    ]
    titles = [
        "Solar absorption", "",
        "Surface emissivity", "",
        "Spectral reflectance", "",
        "U-value (W/m²K)", ""
    ]

    # create the dataframe
    data, cite = [], []
    data.append(["Era"] + titles)
    data.append([""] + ["Res.", "Com."] * len(fields))
    for n, style in enumerate(styles):
        df = df_src[df_src["Era"] == style]
        row = ["Historic"] if n == 0 else [style]
        for field in fields:
            for text in df[field]:
                info, sources = extract_pattern(text)
                if "-" in info:
                    info = np.array(info.split("-")).astype(float).mean()
                    info = f"{info:.2f}"
                row.append(info)
                cite += [mapper[f"{code}-{key}-{s}"] for s in sources]
        data.append(row)
    
    # determine the key references
    total = len(styles) * len(fields) * 2
    acc, tmp = 0, []
    for (k, v) in Counter(cite).most_common():
        if k not in bib:
            bib.append(k) if k[:3] == code else bib.insert(0, k)
        tmp.append(k)
        acc += v
        if acc >= total * 0.8:
            break
    index = [bib.index(s) for s in tmp]
    order = [tmp[i] for i in np.argsort(index)]
    data.append([f"cite[{','.join(order)}]"] + [""] * len(fields) * 2)

    # convert to dataframe and save
    df = pd.DataFrame(data)
    df.to_excel(fp_out, index = False, header = False)

    # merge cells
    wb = openpyxl.load_workbook(fp_out)
    ws = wb.active
    ws.merge_cells(
        start_row = 1, start_column = 1, end_row = 2, end_column = 1
    )
    for i in range(len(fields)):
        ws.merge_cells(
            start_row = 1, start_column = 2 + i * 2, 
            end_row = 1, end_column = 3 + i * 2
        )
    wb.save(fp_out)

    # return the updated bibliography
    return bib


# ----------------------------------------------------------------------- #
# create the roof sheet
def create_envelope_roof(mapper, fp_ref, fp_dmp, code, bib, key = "envelope"):

    # set the output path
    fp_src = fp_ref.replace("TBD", key)
    fp_out = os.path.join(fp_dmp, "envelope_roof.xlsx")
    # read the source file
    df_src = pd.read_excel(fp_src, sheet_name = "Roofs")
    styles = list(dict.fromkeys(df_src["Era"].tolist()))
    fields = [
        "Solar absorption coefficient", 
        "External surface emissivity",
        "Spectral reflectance", 
        "Thermal transmittance (W/m²K)"
    ]
    titles = [
        "Solar absorption", "", 
        "Surface emissivity", "",
        "Spectral reflectance", "", 
        "U-value (W/m²K)", ""
    ]

    # create the dataframe
    data, cite = [], []
    data.append(["Era"] + titles)
    data.append([""] + ["Res.", "Com."] * len(fields))
    for n, style in enumerate(styles):
        df = df_src[df_src["Era"] == style]
        row = ["Historic"] if n == 0 else [style]
        for field in fields:
            for text in df[field]:
                info, sources = extract_pattern(text)
                if "-" in info:
                    info = np.array(info.split("-")).astype(float).mean()
                    info = f"{info:.2f}"
                row.append(info)
                cite += [mapper[f"{code}-{key}-{s}"] for s in sources]
        data.append(row)
    
    # determine the key references
    total = len(styles) * len(fields) * 2
    acc, tmp = 0, []
    for (k, v) in Counter(cite).most_common():
        if k not in bib:
            bib.append(k) if k[:3] == code else bib.insert(0, k)
        tmp.append(k)
        acc += v
        if acc >= total * 0.8:
            break
    index = [bib.index(s) for s in tmp]
    order = [tmp[i] for i in np.argsort(index)]
    data.append([f"cite[{','.join(order)}]"] + [""] * len(fields) * 2)

    # convert to dataframe and save
    df = pd.DataFrame(data)
    df.to_excel(fp_out, index = False, header = False)

    # merge cells
    wb = openpyxl.load_workbook(fp_out)
    ws = wb.active
    ws.merge_cells(
        start_row = 1, start_column = 1, end_row = 2, end_column = 1
    )
    for i in range(len(fields)):
        ws.merge_cells(
            start_row = 1, start_column = 2 + i * 2, 
            end_row = 1, end_column = 3 + i * 2
        )
    wb.save(fp_out)

    # return the updated bibliography
    return bib


# ----------------------------------------------------------------------- #
# create the floor sheet
def create_envelope_floor(mapper, fp_ref, fp_dmp, code, bib, key = "envelope"):

    # set the output path
    fp_src = fp_ref.replace("TBD", key)
    fp_out = os.path.join(fp_dmp, "envelope_floor.xlsx")
    # read the source file
    df_src = pd.read_excel(fp_src, sheet_name = "Floors")
    styles = list(dict.fromkeys(df_src["Era"].tolist()))
    fields = [
        "Ground floor thermal transmittance (W/m²K)",
        "Basement floor thermal transmittance (W/m²K)"
    ]
    titles = [
        "Ground floor U-value (W/m²K)", "",
        "Basement floor U-value (W/m²K)", ""
    ]

    # create the dataframe
    data, cite = [], []
    data.append(["Era"] + titles)
    data.append([""] + ["Res.", "Com."] * len(fields))
    for n, style in enumerate(styles):
        df = df_src[df_src["Era"] == style]
        row = ["Historic"] if n == 0 else [style]
        for field in fields:
            for text in df[field]:
                info, sources = extract_pattern(text)
                if "-" in info:
                    info = np.array(info.split("-")).astype(float).mean()
                    info = f"{info:.2f}"
                row.append(info)
                cite += [mapper[f"{code}-{key}-{s}"] for s in sources]
        data.append(row)
    
    # determine the key references
    total = len(styles) * len(fields) * 2
    acc, tmp = 0, []
    for (k, v) in Counter(cite).most_common():
        if k not in bib:
            bib.append(k) if k[:3] == code else bib.insert(0, k)
        tmp.append(k)
        acc += v
        if acc >= total * 0.8:
            break
    index = [bib.index(s) for s in tmp]
    order = [tmp[i] for i in np.argsort(index)]
    data.append([f"cite[{','.join(order)}]"] + [""] * len(fields) * 2)

    # convert to dataframe and save
    df = pd.DataFrame(data)
    df.to_excel(fp_out, index = False, header = False)

    # merge cells
    wb = openpyxl.load_workbook(fp_out)
    ws = wb.active
    ws.merge_cells(
        start_row = 1, start_column = 1, end_row = 2, end_column = 1
    )
    for i in range(len(fields)):
        ws.merge_cells(
            start_row = 1, start_column = 2 + i * 2, 
            end_row = 1, end_column = 3 + i * 2
        )
    wb.save(fp_out)

    # return the updated bibliography
    return bib


# ----------------------------------------------------------------------- #
# create the window sheet
def create_envelope_window(mapper, fp_ref, fp_dmp, code, bib, key = "envelope"):

    # set the output path
    fp_src = fp_ref.replace("TBD", key)
    fp_out = os.path.join(fp_dmp, "envelope_window.xlsx")
    # read the source file
    df_src = pd.read_excel(fp_src, sheet_name = "Windows")
    styles = list(dict.fromkeys(df_src["Era"].tolist()))
    fields = [
        "External surface emissivity",
        "Solar heat gain coefficient",
        "Window-to-wall ratio",
        "Thermal transmittance (W/m²K)"
    ]
    titles = [
        "Surface emissivity", "",
        "Solar heat gain coefficient", "",
        "Window-to-wall ratio", "",
        "U-value (W/m²K)", ""
    ]

    # create the dataframe
    data, cite = [], []
    data.append(["Era"] + titles)
    data.append([""] + ["Res.", "Com."] * len(fields))
    for n, style in enumerate(styles):
        df = df_src[df_src["Era"] == style]
        row = ["Historic"] if n == 0 else [style]
        for field in fields:
            for text in df[field]:
                info, sources = extract_pattern(text)
                if "-" in info:
                    info = np.array(info.split("-")).astype(float).mean()
                    info = f"{info:.2f}"
                row.append(info)
                cite += [mapper[f"{code}-{key}-{s}"] for s in sources]
        data.append(row)
    
    # determine the key references
    total = len(styles) * len(fields) * 2
    acc, tmp = 0, []
    for (k, v) in Counter(cite).most_common():
        if k not in bib:
            bib.append(k) if k[:3] == code else bib.insert(0, k)
        tmp.append(k)
        acc += v
        if acc >= total * 0.8:
            break
    index = [bib.index(s) for s in tmp]
    order = [tmp[i] for i in np.argsort(index)]
    data.append([f"cite[{','.join(order)}]"] + [""] * len(fields) * 2)

    # convert to dataframe and save
    df = pd.DataFrame(data)
    df.to_excel(fp_out, index = False, header = False)

    # merge cells
    wb = openpyxl.load_workbook(fp_out)
    ws = wb.active
    ws.merge_cells(
        start_row = 1, start_column = 1, end_row = 2, end_column = 1
    )
    for i in range(len(fields)):
        ws.merge_cells(
            start_row = 1, start_column = 2 + i * 2, 
            end_row = 1, end_column = 3 + i * 2
        )
    wb.save(fp_out)

    # return the updated bibliography
    return bib


# ----------------------------------------------------------------------- #
# create the hvac sheet
def create_hvac_p1(mapper, fp_ref, fp_dmp, code, bib, key = "hvac"):

    # set the output path
    fp_src = fp_ref.replace("TBD", key)
    fp_out = os.path.join(fp_dmp, "hvac_p1.xlsx")
    # read the source file
    sheets = {"Heating": None, "Cooling": None}
    for n, sheet in enumerate(sheets.keys()):
        df = pd.read_excel(fp_src, sheet_name = sheet)
        sheets[sheet] = df
        if n == 0:
            styles = list(dict.fromkeys(df["Era"].tolist()))
    
    # create the dataframe
    data, cite = [], []
    data.append(["Era", "Heating", "", "Cooling", ""])
    data.append([""] + ["Res.", "Com."] * len(sheets))
    for n, style in enumerate(styles):
        time = "Historic" if n == 0 else style
        row = [time]
        for df in sheets.values():
            df_style = df[df["Era"] == style]
            for c in ["Residential", "Commercial / Office"]:
                text = df_style.iloc[0][c]
                info, sources = extract_pattern(text)
                cite += [mapper[f"{code}-{key}-{s}"] for s in sources]
                row.append(info[0].upper() + info[1:])
        data.append(row)
    
    # determine the key references
    total = len(styles) * len(sheets) * 2
    acc, tmp = 0, []
    for (k, v) in Counter(cite).most_common():
        if k not in bib:
            bib.append(k) if k[:3] == code else bib.insert(0, k)
        tmp.append(k)
        acc += v
        if acc >= total * 0.8:
            break
    index = [bib.index(s) for s in tmp]
    order = [tmp[i] for i in np.argsort(index)]
    data.append([f"cite[{','.join(order)}]"] + [""] * len(sheets) * 2)

    # convert to dataframe and save
    df = pd.DataFrame(data)
    df.to_excel(fp_out, index = False, header = False)

    # merge cells
    wb = openpyxl.load_workbook(fp_out)
    ws = wb.active
    ws.merge_cells(
        start_row = 1, start_column = 1, end_row = 2, end_column = 1
    )
    for i in range(len(sheets)):
        ws.merge_cells(
            start_row = 1, start_column = 2 + i * 2, 
            end_row = 1, end_column = 3 + i * 2
        )
    wb.save(fp_out)

    # return the updated bibliography
    return bib


# ----------------------------------------------------------------------- #
# create the hvac sheet
def create_hvac_p2(mapper, fp_ref, fp_dmp, code, bib, key = "hvac"):

    # set the output path
    fp_src = fp_ref.replace("TBD", key)
    fp_out = os.path.join(fp_dmp, "hvac_p2.xlsx")
    # read the source file
    sheets = {"Ventilation": None, "Hot Water": None}
    for n, sheet in enumerate(sheets.keys()):
        df = pd.read_excel(fp_src, sheet_name = sheet)
        sheets[sheet] = df
        if n == 0:
            styles = list(dict.fromkeys(df["Era"].tolist()))
    
    # create the dataframe
    data, cite = [], []
    data.append(["Era", "Ventilation", "", "Domestic hot water", ""])
    data.append([""] + ["Res.", "Com."] * len(sheets))
    for n, style in enumerate(styles):
        time = "Historic" if n == 0 else style
        row = [time]
        for df in sheets.values():
            df_style = df[df["Era"] == style]
            for c in ["Residential", "Commercial / Office"]:
                text = df_style.iloc[0][c]
                info, sources = extract_pattern(text)
                cite += [mapper[f"{code}-{key}-{s}"] for s in sources]
                # modify info
                if "ventilation" in info:
                    info = info.replace("ventilation", "vent.")
                if "temperature" in info:
                    info = info.replace("temperature", "temp.")
                row.append(info[0].upper() + info[1:])
        data.append(row)
    
    # determine the key references
    total = len(styles) * len(sheets) * 2
    acc, tmp = 0, []
    for (k, v) in Counter(cite).most_common():
        if k not in bib:
            bib.append(k) if k[:3] == code else bib.insert(0, k)
        tmp.append(k)
        acc += v
        if acc >= total * 0.8:
            break
    index = [bib.index(s) for s in tmp]
    order = [tmp[i] for i in np.argsort(index)]
    data.append([f"cite[{','.join(order)}]"] + [""] * len(sheets) * 2)

    # convert to dataframe and save
    df = pd.DataFrame(data)
    df.to_excel(fp_out, index = False, header = False)

    # merge cells
    wb = openpyxl.load_workbook(fp_out)
    ws = wb.active
    ws.merge_cells(
        start_row = 1, start_column = 1, end_row = 2, end_column = 1
    )
    for i in range(len(sheets)):
        ws.merge_cells(
            start_row = 1, start_column = 2 + i * 2, 
            end_row = 1, end_column = 3 + i * 2
        )
    wb.save(fp_out)

    # return the updated bibliography
    return bib


# ----------------------------------------------------------------------- #
# create the supply sheet
def create_supply_feedstock(mapper, fp_ref, fp_dmp, code, bib, key = "supply"):

    # set the output path
    fp_src = fp_ref.replace("TBD", key)
    fp_ref = fp_ref.replace("TBD", "hvac")
    fp_out = os.path.join(fp_dmp, "supply_feedstock.xlsx")
    # read the source file
    sheets = {"Heating": None, "Cooling": None, "Hot Water": None}
    for n, sheet in enumerate(sheets.keys()):
        df = pd.read_excel(fp_src, sheet_name = sheet)
        sheets[sheet] = df
        if n == 0:
            styles = list(dict.fromkeys(df["Era"].tolist()))
    # read the hvac reference file
    refers = {
        "Heating": pd.read_excel(fp_ref, sheet_name = "Heating"),
        "Cooling": pd.read_excel(fp_ref, sheet_name = "Cooling"),
        "Hot Water": pd.read_excel(fp_ref, sheet_name = "Hot Water")
    }

    # create the dataframe
    data, cite = [], []
    data.append(["Era", "Heating", "", "Cooling", "", 
                 "Domestic hot water", ""])
    data.append([""] + ["Res.", "Com."] * len(sheets))
    for n, style in enumerate(styles):
        time = "Historic" if n == 0 else style
        row = [time]
        for name, df in sheets.items():
            df_style = df[df["Era"] == style]
            for c in ["Residential", "Commercial / Office"]:
                text = df_style.iloc[0][c]
                info, sources = extract_pattern(text)
                cite += [mapper[f"{code}-{key}-{s}"] for s in sources]
                # modify info
                refer = refers[name]
                x, _ = extract_pattern(refer[refer["Era"] == style][c].values[0])
                match x:
                    case _ if x == "none":
                        info = "none"
                    case _ if x != "none":
                        if x in ["radiator", "high temperature water", "medium temperature water"]:
                            info = "natural gas-fired boiler"
                        else:
                            info = "electricity"
                # standardize the fuel types
                match info:
                    case "none":
                        info = "none"
                    case "coal-fired furnace":
                        info = "coal"
                    case "oil-fired boiler":
                        info = "oil"
                    case "natural gas-fired boiler":
                        info = "natural-gas"
                    case _:
                        info = "electricity"
                row.append(info[0].upper() + info[1:])
        data.append(row)
    
    # determine the key references
    total = len(styles) * len(sheets) * 2
    acc, tmp = 0, []
    for (k, v) in Counter(cite).most_common():
        if k not in bib:
            bib.append(k) if k[:3] == code else bib.insert(0, k)
        tmp.append(k)
        acc += v
        if acc >= total * 0.8:
            break
    index = [bib.index(s) for s in tmp]
    order = [tmp[i] for i in np.argsort(index)]
    data.append([f"cite[{','.join(order)}]"] + [""] * len(sheets) * 2)

    # convert to dataframe and save
    df = pd.DataFrame(data)
    df.to_excel(fp_out, index = False, header = False)

    # merge cells
    wb = openpyxl.load_workbook(fp_out)
    ws = wb.active
    ws.merge_cells(
        start_row = 1, start_column = 1, end_row = 2, end_column = 1
    )
    for i in range(len(sheets)):
        ws.merge_cells(
            start_row = 1, start_column = 2 + i * 2, 
            end_row = 1, end_column = 3 + i * 2
        )
    wb.save(fp_out)

    # return the updated bibliography
    return bib


# ----------------------------------------------------------------------- #
# extract pattern from the text
def extract_pattern(text):

    MAIN_RE = re.compile(r"""
        ^\s*
        (?P<info>.*?)
        (?:\s*\((?P<note>[^()]*)\))?
        \s*
        (?P<sources>(?:\[[^\[\]]+\]\s*(?:[,;]\s*)?)+)
        \s*$
    """, re.VERBOSE)

    BRACKET_RE = re.compile(r"\[([^\[\]]+)\]")

    m = MAIN_RE.match(text)
    if not m:
        return None

    info = m.group("info").strip()
    note = m.group("note")
    sources_part = m.group("sources")

    sources = []
    for chunk in BRACKET_RE.findall(sources_part):
        parts = re.split(r"\s*[,;]\s*", chunk.strip())
        sources.extend(p for p in parts if p)

    return info, sources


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

    # disable the GUI for remote execution
    if "SSH_CONNECTION" in os.environ:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"

    # main function
    output_assembly(config, args)