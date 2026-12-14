# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
Check the external CEA4 executable and prepare its command environment.
"""

import os
import subprocess
import re
import shlex
import shutil


# ----------------------------------------------------------------------- #
# check the external CEA version
def check_executable(executable, env = None):
    """Return the reported CEA4 version after a CLI check (30-second timeout).
    Raise ValueError for an empty command or another major version, and
    RuntimeError if the version query fails.

    Args:
    - executable (str, os.PathLike or list): CEA4 executable path/name or
      command-prefix list.
    - env (dict or None): Subprocess environment; None copies os.environ.
    """
    cmd = get_command(executable)
    try:
        result = subprocess.run(
            cmd + ["--version"], capture_output = True, text = True,
            encoding = "utf-8", errors = "replace", timeout = 30,
            env = get_environment(env)
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(
            f"Cannot verify CEA4 executable {cmd[0]}: {error}"
        ) from error
    output = (result.stdout + "\n" + result.stderr).strip()
    if result.returncode != 0:
        raise RuntimeError(
            f"CEA version check failed (exit code {result.returncode}): "
            f"{cmd[0]}; {output}"
        )
    match = re.search(
        r"^\s*(?:City Energy Analyst|CEA)\s+(?:version\s+)?"
        r"v?(\d+\.\d+\.\d+[A-Za-z0-9.+_-]*)\s*$",
        output, flags = re.IGNORECASE | re.MULTILINE
    )
    if match is None:
        raise RuntimeError(
            f"Cannot determine CEA version for {cmd[0]}: {output}"
        )
    version = match.group(1)
    if int(version.split(".")[0]) != 4:
        raise ValueError(
            f"CEA4 is required; {cmd[0]} reports CEA {version}."
        )
    return version


# ----------------------------------------------------------------------- #
# isolate CEA from the calling Python installation
def get_environment(env = None):
    """Copy env, or the process environment, excluding PYTHONHOME and PYTHONPATH."""
    env = dict(os.environ if env is None else env)
    # Importing QGIS can set these to OSGeo4W's Python installation.
    # Passing them to CEA hides the packages in its own environment.
    for key in list(env):
        if key.upper() in {"PYTHONHOME", "PYTHONPATH"}:
            env.pop(key)
    return env


# ----------------------------------------------------------------------- #
# normalize the executable path or command prefix
def get_command(executable):
    """Normalize a path/name or command-prefix list; reject an empty command."""
    if isinstance(executable, (str, os.PathLike)):
        cmd = [os.fspath(executable)]
    else:
        cmd = [os.fspath(arg) for arg in executable]
    if not cmd or not cmd[0].strip():
        raise ValueError("The CEA executable must not be empty.")
    return cmd


# ----------------------------------------------------------------------- #
# resolve the Python command used by the CEA launcher
def get_python_command(executable, env = None):
    """Resolve a native CEA shebang or an explicit Python -m CLI prefix.
    Read embedded shebangs in Windows console launchers as well as Unix
    scripts. Reject opaque wrapper commands instead of skipping the hook.
    """
    cmd = get_command(executable)
    if len(cmd) >= 3 and cmd[-2:] == ["-m", "cea.interfaces.cli.cli"]:
        return cmd[:-2]
    fp_exe = shutil.which(cmd[0], path = get_environment(env).get("PATH"))
    if len(cmd) == 1 and fp_exe:
        with open(fp_exe, "rb") as f:
            data = f.read() if fp_exe.lower().endswith(".exe") else f.readline()
        matches = re.findall(rb"#!([^\r\n]+)", data)
        if matches:
            python = [
                arg.strip('"') for arg in shlex.split(
                    matches[-1].decode("utf-8"), posix = os.name != "nt"
                )
            ]
            if python and (
                re.fullmatch(r"python(?:\d+(?:\.\d+)*)?(?:\.exe)?",
                             os.path.basename(python[0]), re.IGNORECASE)
                or (os.path.basename(python[0]) == "env" and any(
                    re.fullmatch(r"python(?:\d+(?:\.\d+)*)?", arg)
                    for arg in python[1:]
                ))
            ):
                return python
    raise ValueError(
        "Cannot resolve CEA's Python interpreter. Use an explicit command "
        "[python, '-m', 'cea.interfaces.cli.cli'] or set correct_losses=False."
    )
