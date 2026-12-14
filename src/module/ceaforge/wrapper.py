# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
Wrap CEA4 scenario preparation, workflows and result correction.
"""

import os

from .workflow import set_workflow, run_workflow
from .correction import correct_final_energy, correct_emissions
from .scenario import copy_shapefile, copy_file, copy_directory


# ----------------------------------------------------------------------- #
# CEA4 wrapper
class CEA4Wrapper(object):
    """Prepare scenario inputs, run CEA4 and locate corrected analysis results.

    Args:
    - workspace (str or os.PathLike): Scenario directory within a project.
    - zone (str or os.PathLike): Zone Shapefile with CEA4 typology fields.
    - surroundings (str or os.PathLike): Surrounding-building Shapefile.
    - streets (str or os.PathLike): Street-network Shapefile.
    - weather (str or os.PathLike): EPW weather file.
    - terrain (str or os.PathLike): TIFF terrain raster.
    - database (str or os.PathLike): CEA4 database root with ARCHETYPES,
      ASSEMBLIES and COMPONENTS directories.
    - executable (str, os.PathLike or list): CEA4 executable path/name or
      command-prefix list; defaults to "cea".
    """

    version = 4

    def __init__(
        self, workspace, zone, surroundings, streets, weather,
        terrain, database, executable = "cea"
    ):
        """Record source paths; run_workflow checks CEA4 before execution."""
        self.fp_scn = os.path.abspath(workspace)
        self.fp_prj = os.path.dirname(self.fp_scn)
        self.scenario_name = os.path.basename(self.fp_scn)
        self.executable = executable
        self.inputs = {
            name: os.path.abspath(fp)
            for name, fp in {
                "zone": zone, "surroundings": surroundings,
                "streets": streets, "weather": weather,
                "terrain": terrain, "database": database,
            }.items()
        }

    def run(
        self, multiprocessing = False, what_if_name = None,
        correct_losses = True, max_loss_ratio = 0.2
    ):
        """Prepare inputs, run CEA and return checked absolute result paths.
        Write standalone corrections to the correction folder.

        Args:
        - multiprocessing (bool): Parallel radiation, occupancy and demand;
          defaults to False.
        - what_if_name (str or None): Analysis name; None uses the scenario name.
        - correct_losses (bool): Correct runtime heating/cooling losses;
          defaults to True.
        - max_loss_ratio (float): Finite positive emission/control loss/load
          limit; defaults to 0.2.
        """
        self.prepare_inputs()
        workflow = self.build_workflow(multiprocessing, what_if_name)
        fp_yml = set_workflow(
            workflow, os.path.join(self.fp_scn, "workflow.yml")
        )
        run_workflow(
            self.executable, fp_yml, correct_losses = correct_losses,
            max_loss_ratio = max_loss_ratio
        )
        paths = self.get_result_paths(what_if_name)
        self._check_results({
            name: fp for name, fp in paths.items()
            if not name.endswith("_corrected")
        })
        correct_final_energy(self.fp_scn, what_if_name)
        correct_emissions(self.fp_scn, what_if_name)
        self._check_results(paths)
        return paths

    def _check_results(self, paths):
        """Raise RuntimeError with the log path if an expected result is missing."""
        missing = [fp for fp in paths.values() if not os.path.isfile(fp)]
        if missing:
            fp_out = os.path.join(self.fp_scn, "stdout.txt")
            raise RuntimeError(
                f"Missing CEA results: {', '.join(missing)}; see {fp_out}"
            )

    def prepare_inputs(self):
        """Copy source inputs into the scenario and return their absolute paths."""
        for name, fp in self.inputs.items():
            if name == "database":
                if not os.path.isdir(fp):
                    raise NotADirectoryError(fp)
            elif not os.path.isfile(fp):
                raise FileNotFoundError(fp)
        paths = self.get_input_paths()
        for name in ["zone", "surroundings", "streets"]:
            copy_shapefile(self.inputs[name], paths[name])
        for name in ["terrain", "weather"]:
            copy_file(self.inputs[name], paths[name])
        copy_directory(self.inputs["database"], paths["database"])
        return paths

    def build_workflow(self, multiprocessing = False, what_if_name = None):
        """Return ordered CEA workflow steps through final energy and emissions.
        run() applies corrections after the workflow completes.

        Args:
        - multiprocessing (bool): Parallel radiation, occupancy and demand;
          defaults to False.
        - what_if_name (str or None): Analysis name; None uses the scenario name.
        """
        workflow = [{
            "config": "default",
            "general:project": self.fp_prj,
            "general:scenario-name": self.scenario_name,
        }]
        workflow.append({
            "script": "archetypes-mapper",
            "parameters": {
                "input-databases": [
                    "comfort", "architecture", "air-conditioning",
                    "internal-loads", "supply", "schedules"
                ],
            }
        })
        scripts = ["radiation", "occupancy", "demand"]
        for script in scripts:
            parameters = {"multiprocessing": multiprocessing}
            if script == "radiation":
                parameters["write-sensor-data"] = False
            if script == "demand":
                parameters["overheating-warning"] = False
            workflow.append({"script": script, "parameters": parameters})
        name = (
            self.scenario_name if what_if_name is None else what_if_name
        )
        workflow.append({
            "script": "final-energy",
            "parameters": {"what-if-name": name}
        })
        workflow.append({
            "script": "emissions",
            "parameters": {"what-if-name": [name]}
        })
        return workflow

    def get_result_paths(self, what_if_name = None):
        """Return absolute total-demand, analysis and corrected-result paths.
        <name>_corrected keys point to correction/corr_<name>.csv.

        Args:
        - what_if_name (str or None): Analysis name; None uses the scenario name.
        """
        paths = {
            "total_demand": os.path.join(
                self.fp_scn, "outputs", "data", "demand",
                "Total_demand.csv"
            ),
        }
        name = (
            self.scenario_name if what_if_name is None else what_if_name
        )
        fp_analysis = os.path.join(
            self.fp_scn, "outputs", "data", "analysis", name
        )
        for key, folder in [
            ("final_energy", "final-energy"),
            ("final_energy_buildings", "final-energy"),
            ("emissions_buildings", "emissions"),
            ("emissions_operational", "emissions"),
            ("emissions_timeline", "emissions"),
        ]:
            paths[key] = os.path.join(fp_analysis, folder, key + ".csv")
            paths[key + "_corrected"] = os.path.join(
                fp_analysis, "correction", "corr_" + key + ".csv"
            )
        return paths

    def get_input_paths(self):
        """Return absolute scenario input paths keyed by input type."""
        fp_inp = os.path.join(self.fp_scn, "inputs")
        fp_shp = os.path.join(fp_inp, "building-geometry")
        fp_ter = os.path.join(fp_inp, "topography", "terrain.tif")
        fp_str = os.path.join(fp_inp, "networks", "streets.shp")
        paths = {
            "zone": os.path.join(fp_shp, "zone.shp"),
            "surroundings": os.path.join(fp_shp, "surroundings.shp"),
            "streets": fp_str,
            "terrain": fp_ter,
            "weather": os.path.join(fp_inp, "weather", "weather.epw"),
        }
        paths["database"] = os.path.join(fp_inp, "database")
        return paths
