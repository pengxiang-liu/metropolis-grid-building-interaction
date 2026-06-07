<p align="center">
  <img src="res/public/logo_cityuhk_ds.svg" width="420" alt="City University of Hong Kong Department of Data Science logo">
</p>

<div align="center">
<h1>Metropolis: Grid-Building Interaction</h1>
<p align="center">
  <a href="https://pengxiang-liu.github.io/">Pengxiang Liu</a>
  &middot;
  <a href="https://scholars.cityu.edu.hk/en/persons/zijzhang/">Zijun Zhang</a>
  <br/>
  Department of Data Science, City University of Hong Kong
</p>
<a href="https://pengxiang-liu.github.io/publications"><img src="https://img.shields.io/badge/Manuscript-Under%20Review-blue"></a>
<a href="https://mit-license.org/"><img src="https://img.shields.io/badge/License-MIT-green"></a>
</div>

## 🌟 Overview

Welcome to **Metropolis: Grid-Building Interaction**.

This is the official repository for the manuscript **"Accelerating Clean Energy Transition of Global Metropolises via Grid-Building Interaction"**, which is currently under external review at *Nature Communications*. The project develops a data-knowledge-fusion framework to quantify demand flexibility in metropolitan building stocks and evaluate how such flexibility can support urban decarbonization through grid-building interaction.

## 🔥 News

- **[2026-06]** Initial Commit.

## 🚀 Getting Started

### Installation

**1. Clone the repository**

```bash
git clone https://github.com/pengxiang-liu/metropolis-grid-building-interaction.git
cd metropolis-grid-building-interaction
```

**2. Prepare the Python environment**

Python 3.12 is recommended.

```bash
conda create -n metropolis python=3.12
conda activate metropolis
pip install -r requirements.txt
```

The Python dependencies include geospatial/scientific computing packages, PyTorch, Pyomo, renewable-energy simulation libraries, and the Gurobi Python interface.

**3. Initialize local paths**

Run the setup utility from the project root:

```bash
python src/utility/setup.py
```

This script initializes `config.ini`, creates the project-local `.tmp` subdirectories, and fills platform-specific defaults for local paths, QGIS, City Energy Analyst, and cleanup scripts.

**4. Prepare third-party software**

Several workflow stages call external tools:

- [QGIS](https://qgis.org/) / OSGeo4W, used for geospatial processing and map export;
- [City Energy Analyst](https://cityenergyanalyst.com/), used for building energy-use simulation;
- [Gurobi](https://www.gurobi.com/) or another Pyomo-compatible MILP solver, used for grid-operation optimization;
- [R](https://www.r-project.org/) and [RStudio](https://posit.co/download/rstudio-desktop/) with `rayshader`, used for selected 3D map visualizations.

Installation notes for third-party software are provided under `doc/installation/`, including [QGIS.md](doc/installation/QGIS.md) and [CEA.md](doc/installation/CEA.md). `gurobipy` is installed through `requirements.txt`, but users need to apply for and activate their own Gurobi license, such as an academic license. Make sure the corresponding executables are available and correctly referenced in `config.ini`.

**5. Configure external API access**

The data collection stage may call external APIs. To reproduce this part of the workflow, add your own API keys and related credentials to the corresponding files under `res/private/`. This step can be skipped if you use the data already collected by our team.

### Supported Metropolises

The current workflow is configured for 12 metropolitan areas across Asia, Europe, North America, and Oceania.

<p align="center">
  <img src="res/public/metropolises.png" width="760" alt="Supported global metropolises">
</p>

The default city set includes Beijing, Chicago, Hong Kong, London, Los Angeles, Melbourne, New York, Paris, Shanghai, Singapore, Tokyo, and Toronto. These cities were selected to cover diverse climates, power-system contexts, urban morphologies, and building-stock characteristics.

The workflow can also be extended to other cities with modest code and metadata updates. To start, add a new city record to `misc/cities.csv` by following the existing city examples, including fields such as city name, location, country/region, OSM identifiers, Geofabrik source, representative urban centers, and weather-file source. We welcome users to try adapting the pipeline to additional cities.

## ⚙️ Full Pipeline Run

After configuration is complete, all pipeline modules can be launched with a single command:

```bash
python src/main.py --city <city_name>
```

This entry point runs collection, preparation, annotation, simulation, estimation, optimization, evaluation, and decoration in sequence. A single end-to-end run can take a very long time because it involves external data collection, CEA simulations, deep-learning inference/training, and optimization. We strongly recommend running the pipeline module by module as described below, especially for first-time setup, debugging, or partial reproduction.

## 📚 Step-by-Step Pipeline Execution

The project pipeline is organized under `src/pipe/`. Each module can be run independently after completing the required upstream stages.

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
   Run CEA simulations under baseline, efficient, and wasteful operating modes.  
   Command: `python src/pipe/simulate/workflow.py --city <city_name>`  
   Output: `data/<city_name>/simulation/`

5. **Estimate demand flexibility**  
   Build expert databases, train/invoke MuBEX models, calibrate demand, and distill flexible load curves.  
   Command: `python src/pipe/estimate/workflow.py --city <city_name>`  
   Output: `data/<city_name>/estimation/`

6. **Optimize grid-building interaction**  
   Solve Pyomo unit-commitment models for baseline, midpoint, and flexible demand scenarios.  
   Command: `python src/pipe/optimize/workflow.py --city <city_name>`  
   Output: `data/<city_name>/optimization/`

7. **Evaluate model performance**  
   Evaluate morphology, envelope, technology, occupant, and demand-estimation accuracy.  
   Command: `python src/pipe/evaluate/workflow.py --city <city_name>`  
   Output: `data/<city_name>/evaluation/`

8. **Generate research outputs**  
   Generate manuscript-ready geospatial, imagery, and tabular outputs.  
   Command: `python src/pipe/decorate/workflow.py --city <city_name>`  
   Output: `data/<city_name>/decoration/`, `doc/natcommun/`

## 📌 Findings

This repository supports the manuscript's core finding that coordinated grid-building interaction can turn metropolitan building stocks into a meaningful source of demand flexibility, helping integrate renewable generation and reduce urban carbon emissions.

Please refer to the manuscript for the full quantitative results, scenario definitions, and interpretation. Publication metadata will be updated after the review process is complete.

## 🛠️ Methodology

<p align="center">
  <img src="res/public/model_structure.png" width="820" alt="Data-knowledge-fusion model structure">
</p>

The core methodology is a **data-knowledge-fusion** framework for city-scale building energy-use prediction. The model uses satellite imagery and building footprint maps as multimodal inputs, extracts building-level features such as morphology, height, use type, and construction-year information, and maps these features to hourly building load profiles.

Instead of treating machine learning as a purely data-driven black box, the framework incorporates knowledge from urban building energy modeling. We use building energy simulation software to generate input-output pairs under multiple operating modes, and embed these simulation-derived patterns into the learning process through expert representations. In this way, the UBEM process becomes part of the machine-learning framework, helping the model preserve physical consistency while scaling to millions of buildings.

The predicted baseline, efficient, and wasteful load curves are then used to estimate comfort-constrained demand flexibility. Aggregated city-level flexibility is further evaluated through grid-building interaction analysis to quantify its potential contribution to renewable energy integration and carbon-emission reduction.

## 📁 Repository Structure

```text
metropolis-grid-building-interaction/
├── config.ini          # Local path and tool configuration
├── data/               # City-level data workspace
├── demo/               # Demo workspace
├── doc/                # Manuscript, appendix, and generated research assets
├── misc/               # City metadata, standardization tables, and references
├── res/                # Public/private resource files
├── script/             # Utility shell/batch scripts
├── src/
│   ├── main.py         # High-level pipeline entry point
│   ├── module/         # Reusable modules, including deepvision and QGIS helpers
│   ├── pipe/           # Research workflow stages
│   ├── prompt/         # Prompt templates and knowledge-source tables
│   └── utility/        # Utility scripts
└── test/               # Test workspace
```

## 📝 To-Do List

- Release the complete experimental dataset. The full data archive is larger than 10 TB, and we are currently looking for an economically feasible cloud storage solution.
- Release a dedicated documentation website with complete guidance on installation, usage, and the methodological system behind this project.

## 🤝 Acknowledgment

This project was developed by the Data Analytics and Computational Intelligence Laboratory, Department of Data Science, City University of Hong Kong.

We gratefully acknowledge the open-source software projects [QGIS](https://qgis.org/) and [City Energy Analyst](https://www.cityenergyanalyst.com/), which support the geospatial processing and urban building energy simulation workflows in this project. We also thank the providers of open geospatial data, satellite imagery, weather and elevation data, and power-system data used in this work, including [OpenStreetMap](https://www.openstreetmap.org/), [Tianditu](https://www.tianditu.gov.cn/), [Microsoft Global ML Building Footprints](https://github.com/microsoft/globalmlbuildingfootprints), [Esri World Imagery](https://www.esri.com/en-us/arcgis/products/arcgis-living-atlas), [NOAA Integrated Surface Database](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database), [SRTM Digital Elevation](https://www.usgs.gov/centers/eros/science/usgs-eros-archive-digital-elevation-shuttle-radar-topography-mission-srtm-1), and the [Global Power Plant Database](https://datasets.wri.org/dataset/globalpowerplantdatabase).

## 🙌 Contributing

Feel free to open issues or pull requests in this repository. We welcome contributions to the project.

## ⚖️ License

This repository is released under the [MIT License](LICENSE).
