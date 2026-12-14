# Installation of QGIS

This document introduces how to install QGIS and setup environments for different operating systems.

## Windows

1. Install QGIS using [OSGeo4W Network Installer](https://qgis.org/en/site/forusers/alldownloads.html#osgeo4w-installer)
2. Set the **PYTHONPATH** environment variable to **C:\Users\Pengxiang\AppData\Local\Programs\OSGeo4W\apps\qgis\python**
3. Add the following paths to system environment variable:
   - **C:\OSGeo4W\bin**
   - **C:\OSGeo4W\apps\Python312**
   - **C:\OSGeo4W\apps\Python312\Scripts**
4. Add Python interpreter path to your IDLE. If you install QGIS with default settings, the interpreter is located in **C:\OSGeo4W\apps\Python312\python.exe**
5. Open **OSGeo4W Shell** and run `pip install beautifulsoup4 geopy mercantile openai openpyxl opencv-python osmium rasterio tqdm xmltodict unidecode`
6. Install QGIS Plugins **QuickMapService**, **QuickOSM**, and **TianDiTu Tools**.

Note: 'pyproj' library may fail to find its internal database file 'proj.db', it is recommended to reinstall the library for collecting MS-Buildings dataset.