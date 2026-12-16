<p align="center">
  <img src="https://template.cityu.edu.hk/template/logo/ds/ds_logo_eng_cmyk.svg" width="420" alt="City University of Hong Kong Department of Data Science logo">
</p>

<div align="center">
<h1>Metropolis: Grid-Building Interaction</h1>
<p align="center">
  <a href="https://pengxiang-liu.github.io/">Pengxiang Liu</a>
  &middot;
  <a href="https://scholars.cityu.edu.hk/en/persons/zijzhang/">Zijun Zhang*</a>
  <br/>
  Department of Data Science, City University of Hong Kong
</p>
<a href="https://pengxiang-liu.github.io/publications"><img src="https://img.shields.io/badge/Manuscript-Under%20Review-blue"></a>
<a href="https://mit-license.org/"><img src="https://img.shields.io/badge/License-MIT-green"></a>
</div>

## 🌟 Overview

Welcome to **Metropolis: Grid-Building Interaction**.

This is the official repository for the manuscript **"Accelerating Clean Energy Transition of Global Metropolises via Grid-Building Interaction"**, currently under review at *Nature Communications*. The project develops a data-knowledge-fusion framework to quantify demand flexibility in metropolitan building stocks and evaluate how such flexibility can support urban decarbonization through grid-building interaction.

## 🔥 News

- **[2026-12]** Major updates to the codebase and database.
- **[2026-06]** Initial public repository structure.

## 🚀 Getting Started

### Installation

**1. Clone the repository**

```bash
git clone https://github.com/pengxiang-liu/metropolis-grid-building-interaction.git
cd metropolis-grid-building-interaction
```

**2. Prepare the Python environment**

```bash
conda env create -f environment.yaml
conda activate metro
python -m amplpy.modules install gurobi scip copt
python -m amplpy.modules activate <license-uuid>
python -m playwright install chromium
```

The Python dependencies include packages for geospatial analysis and scientific computing, PyTorch, Pyomo, and renewable-energy simulation libraries.

The AMPL commands install the solver modules (e.g., Gurobi, SCIP, COPT) used by Pyomo and activate your AMPL license (replace `<license-uuid>` with your own license UUID from [AMPL](https://ampl.com/)). The Playwright command installs the Chromium browser required for property data collection.

**3. Initialize local paths**

Run the setup utility from the project root:

```bash
python src/utility/setup.py
```

This script writes `config.ini` with platform-specific defaults for local paths, QGIS, City Energy Analyst, and cleanup scripts.

**4. Prepare third-party software**

Several workflow stages call external tools:

- [QGIS](https://qgis.org/) / OSGeo4W, used for geospatial processing and map export;
- [City Energy Analyst](https://cityenergyanalyst.com/), used for building energy-use simulation;
- [R](https://www.r-project.org/) and [RStudio](https://posit.co/download/rstudio-desktop/) with `rayshader`, used for selected 3D map visualizations.

Installation notes for third-party software are provided under `docs/installation/`, including [QGIS.md](docs/installation/QGIS.md) and [CEA.md](docs/installation/CEA.md). Make sure the corresponding executables are available and correctly referenced in `config.ini`.

**5. Configure external API access**

The data collection stage may call external APIs. To reproduce this part of the workflow, add your own API keys and related credentials to the corresponding files under `res/private/`. This step can be skipped if you use the data already collected by our team.

### Data Availability

The data collected and generated for this study exceed **7.5 TB** in total. As we have yet to identify a cost-effective cloud storage solution for the entire collection, we make the data available in two tiers, **core data** and **additional data**.

**1. Core Data**

The minimum data required to reproduce the figures and tables are available in this repository for both the [main manuscript](docs/ncomms/manuscript/data/) and the [supplementary information](docs/ncomms/appendix/data/).

The remaining core data are available on [Google Drive](https://drive.google.com/drive/folders/1vHXBSVT7lLoRSiU1oVdp4WV5tEmbpTE4?usp=share_link), with a separate folder for each of the 12 metropolises ([Beijing](https://drive.google.com/drive/folders/1FgZ7QZ-reN8iERQPOO2Bz_1doX7oaG5V), [Chicago](https://drive.google.com/drive/folders/1JisMT6ykG_P7WryLo_uG9wVSptlG2PG_), [Hong Kong](https://drive.google.com/drive/folders/1NuxF1Zwl3EHIfBQYmh4RbjBZbpNpkfF_), [London](https://drive.google.com/drive/folders/1L2_SJ0xwNhgJTvOMb1IVyPMa7UpjPGun), [Los Angeles](https://drive.google.com/drive/folders/1lNJQHis5SDDlnNUPjzGmqmfGeDA2iDCy), [Melbourne](https://drive.google.com/drive/folders/1qZPaC4t5TTxoX195kIBbNOWxVKjhMmV1), [New York](https://drive.google.com/drive/folders/18U69S1qZZqmLe7A53JdMc9S-JBW_awZ_), [Paris](https://drive.google.com/drive/folders/1CvrX5K7KovtHJJ73NbCLdOXys6jH9a2-), [Shanghai](https://drive.google.com/drive/folders/1-_XlYs4l_7XsK3kTOV1PJlKUGhjTG7JN), [Singapore](https://drive.google.com/drive/folders/1h_WbUXIN2G0Gh-AApDsAsaZDteulV122), [Tokyo](https://drive.google.com/drive/folders/1ugMDKJ7FXN49TLDatRwF9nJVKdPRd-xB), and [Toronto](https://drive.google.com/drive/folders/1YbYuTbUa0HUiDUnBDgFuTTJfwBhL7Eq_)).

**2. Additional Data**

We recommend using the scripts provided in this repository to download or generate these data locally. If access to the original data is required, please contact the authors.

| Output folder | Data | Scripts |
| --- | --- | --- |
| `collection/imagery/` | Google Satellite and Esri World Imagery | [`get_satellite_imagery.py`](src/pipe/collect/imagery/get_satellite_imagery.py) |
| `preparation/imagery/` | Building footprints and satellite image crops | [`set_metadata.py`](src/pipe/prepare/imagery/set_metadata.py)<br>[`export_footprint.py`](src/pipe/prepare/imagery/export_footprint.py)<br>[`export_satellite.py`](src/pipe/prepare/imagery/export_satellite.py) |
| `simulation/` | CEA simulation results | [`workflow.py`](src/pipe/simulate/workflow.py) |

### Supported Metropolises

The current workflow is configured for 12 metropolitan areas across Asia, Europe, North America, and Oceania.

<p align="center">
  <img src="res/public/metropolises.png" width="850" alt="Supported global metropolises">
</p>

The study covers Beijing, Chicago, Hong Kong, London, Los Angeles, Melbourne, New York, Paris, Shanghai, Singapore, Tokyo, and Toronto. We selected these cities to capture the diversity of climates, power systems, urban forms, and building stocks across metropolitan areas. Most of the code can be reused across cities, but the city-specific information in [`misc`](misc/) covers only these 12 cities. To apply the full workflow to another city, users can refer to the 12 existing examples to prepare the necessary city-specific inputs and adapt the relevant scripts.

## ⚙️ Full Pipeline Run

After configuration is complete, all pipeline modules can be launched with a single command:

```bash
python src/main.py --city <city_name>
```

This entry point runs collection, preparation, annotation, simulation, estimation, optimization, evaluation, and decoration in sequence. A single end-to-end run can take a very long time because it involves external data collection, CEA simulations, training and inference with deep learning models, and optimization. We strongly recommend running the pipeline module by module as described below, especially when setting it up for the first time, debugging it, or reproducing only part of the study.

## 📚 Step-by-Step Pipeline Execution

The project pipeline is organized under `src/pipe/`. Once the required upstream stages are complete, you can run each module independently.

1. **Collect raw urban data**  
   Collect urban boundary, OSM, building, imagery, power, elevation, and weather data.  
   Command: `python src/pipe/collect/workflow.py --city <city_name>`  
   Output: `data/<city_name>/collection/`

2. **Prepare model-ready data**  
   Prepare geospatial layers, model parameters, archetypes, datasets, renewables, prototypes, and samples.  
   Command: `python src/pipe/prepare/workflow.py --city <city_name>`  
   Output: `data/<city_name>/preparation/`

3. **Annotate building attributes**  
   Infer and merge use type, construction year, height, and footprint features.  
   Command: `python src/pipe/annotate/workflow.py --city <city_name>`  
   Output: `data/<city_name>/annotation/`

4. **Simulate building operation**  
   Run CEA simulations under typical, efficient, and excessive operating modes.  
   Command: `python src/pipe/simulate/workflow.py --city <city_name>`  
   Output: `data/<city_name>/simulation/`

5. **Estimate demand flexibility**  
   Build expert databases, train and run MUBEX, aggregate predicted loads, and fit thermal resistance-capacitance models.  
   Command: `python src/pipe/estimate/workflow.py --city <city_name>`  
   Output: `data/<city_name>/estimation/`

6. **Optimize grid-building interaction**  
   Solve rolling-horizon Pyomo unit-commitment models for baseline and flexible operation.  
   Command: `python src/pipe/optimize/workflow.py --city <city_name>`  
   Output: `data/<city_name>/optimization/`

7. **Evaluate model performance**  
   Evaluate demand-estimation accuracy where benchmarks are available, assess sensitivity to building attributes, envelope properties, and HVAC settings, and compare model variants.  
   Command: `python src/pipe/evaluate/workflow.py --city <city_name>`  
   Output: `data/<city_name>/evaluation/`

8. **Generate research outputs**  
   Generate geospatial layers and tables for the manuscript.  
   Command: `python src/pipe/decorate/workflow.py --city <city_name>`  
   Output: `data/<city_name>/decoration/`

## 📌 Findings

This repository supports the manuscript's core finding that coordinated grid-building interaction can turn metropolitan building stocks into a meaningful source of demand flexibility, helping integrate renewable generation and reduce urban carbon emissions.

Please refer to the manuscript for the full quantitative results, scenario definitions, and interpretation. Publication metadata will be updated after the review process is complete.

## 🛠️ Methodology

<p align="center">
  <img src="res/public/model_structure.png" width="850" alt="Data-knowledge-fusion model structure">
</p>

The core methodology is a **data-knowledge-fusion** framework for predicting building energy use at the city scale. The model uses satellite imagery and building footprint maps as multimodal inputs, extracts building-level features such as morphology, height, use type, and year of construction, and maps these features to hourly building load profiles.

Instead of treating machine learning as a purely data-driven black box, the framework incorporates knowledge from urban building energy modeling (UBEM). We use building energy simulation software to generate input-output pairs for multiple operating modes and embed these simulation-derived patterns into the learning process through expert representations. In this way, the UBEM process becomes part of the machine-learning framework, helping the model preserve physical consistency while scaling to millions of buildings.

The predicted typical, efficient, and excessive load curves are then used to estimate comfort-constrained demand flexibility. Aggregated city-level flexibility is further evaluated through grid-building interaction analysis to quantify its potential contribution to renewable energy integration and carbon-emission reduction.

## 📖 Knowledge

The knowledge base documents the assumptions used to simulate building demand and model grid operation across the 12 study cities. Each collection pairs parameter tables in `database/` with notes in `knowledge/` that explain the values and cite their sources. Supporting source excerpts are available in `screenshot/`.

| Collection | Coverage | Modeling role |
| --- | --- | --- |
| [Architecture](misc/architecture/) | Building archetypes, occupancy schedules, envelopes, and HVAC | Simulate hourly building demand in CEA |
| [Electricity](misc/electric/) | Generator limits and costs, emissions, renewables, and transmission | Evaluate dispatch under flexible demand |

## 📁 Repository Structure

```text
metropolis-grid-building-interaction/
├── data/                   # Per-city workspace for raw data and pipeline outputs
├── docs/                   # Installation guides and manuscript materials
├── misc/                   # City metadata, model inputs, and references
├── res/                    # Service configuration files and project images
├── script/                 # Cleanup scripts for Windows, macOS, and Linux
├── src/
│   ├── main.py             # Entry point for the full pipeline
│   ├── module/             # Reusable Python packages
│   │   ├── ceaforge/       # CEA scenario setup and building energy simulation
│   │   ├── deepvision/     # Computer vision models and training utilities
│   │   └── pyqgistool/     # Geospatial processing and map export with QGIS
│   ├── pipe/               # Pipeline stages in execution order
│   │   ├── collect/        # Collect raw urban data
│   │   ├── prepare/        # Prepare model inputs
│   │   ├── annotate/       # Infer building attributes
│   │   ├── simulate/       # Simulate building operation in CEA
│   │   ├── estimate/       # Estimate demand flexibility
│   │   ├── optimize/       # Optimize grid-building interaction
│   │   ├── evaluate/       # Evaluate model performance
│   │   └── decorate/       # Generate geospatial layers and tables
│   ├── prompt/             # Prompt templates for Baidu and Wikipedia data
│   └── utility/            # Setup, data management, and maintenance scripts
├── config.ini              # Local configuration generated by src/utility/setup.py
└── environment.yaml        # Conda environment and Python dependencies
```

## 📝 To-Do List

- Launch a dedicated documentation website with installation and usage guides and a detailed description of the project's methodology.

## 🤝 Acknowledgment

This project was developed at the Department of Data Science, City University of Hong Kong.

We are grateful to the open-source communities behind [QGIS](https://qgis.org/) and [City Energy Analyst](https://www.cityenergyanalyst.com/) for developing the tools that made our project possible.
We also sincerely thank everyone who helped build and maintain the data resources used in this study, including [OpenStreetMap](https://www.openstreetmap.org/), [Tianditu](https://www.tianditu.gov.cn/), [Microsoft Global ML Building Footprints](https://github.com/microsoft/globalmlbuildingfootprints), [Wikipedia](https://en.wikipedia.org/), [Esri World Imagery](https://www.arcgis.com/home/item.html?id=10df2279f9684e4a9f6a7f08febac2a9), [Google Satellite](https://www.google.com/maps?basemap=satellite), [NOAA Integrated Surface Database](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database), [Copernicus ERA5](https://doi.org/10.24381/cds.adbb2d47), [SRTM elevation data](https://www.usgs.gov/centers/eros/science/usgs-eros-archive-digital-elevation-shuttle-radar-topography-mission-srtm-1), [Global Power Plant Database](https://datasets.wri.org/dataset/globalpowerplantdatabase), and [GeoMermaids World Infrastructures Dataset](https://parquetry.geomermaids.com/gmwid/latest/power_line.parquet).

## 🙌 Contributing

Feel free to open issues or pull requests in this repository. We welcome contributions to the project.

## ⚖️ License

This repository is released under the [MIT License](LICENSE).
