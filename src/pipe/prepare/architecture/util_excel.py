# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script customizes the Excel template.
"""

import os
import openpyxl


# ----------------------------------------------------------------------- #
# main function
def customize_excel(fp):
    # check if the file exists
    if not os.path.exists(fp):
        raise FileNotFoundError(f"Excel file not found: {fp}")
    
    # customize the excel file
    wb = openpyxl.load_workbook(fp)
    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        # fill color for the first row and first column
        for cell in ws["1:1"]:
            cell.fill = openpyxl.styles.PatternFill(
                start_color = "5B9BD5", end_color = "5B9BD5",
                fill_type = "solid"
            )
        for cell in ws["A"]:
            cell.fill = openpyxl.styles.PatternFill(
                start_color = "5B9BD5", end_color = "5B9BD5",
                fill_type = "solid"
            )
        # change the text color for the first row and first column
        for cell in ws["1:1"]:
            cell.font = openpyxl.styles.Font(color = "FFFFFF")
        for cell in ws["A"]:
            cell.font = openpyxl.styles.Font(color = "FFFFFF")
        # auto-fit column width
        for col in ws.columns:
            max_length = 0
            column = col[0].column_letter  # get the column name
            for cell in col:
                try:  # necessary to avoid error on empty cells
                    if len(str(cell.value)) > max_length:
                        max_length = len(str(cell.value))
                except:
                    pass
            adjusted_width = (max_length + 2)  # adding a little extra space
            ws.column_dimensions[column].width = adjusted_width
        # format cells
        for row in ws.iter_rows():
            for cell in row:
                cell.number_format = "General"
                cell.alignment = openpyxl.styles.Alignment(
                    horizontal = "center", vertical = "center"
                )

    # save the customized excel file
    wb.save(fp)