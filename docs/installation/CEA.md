# City Energy Analyst v4.0.0-beta.8 Installation Guide

This guide describes how to install **City Energy Analyst (CEA) v4.0.0-beta.8** on Windows, macOS, and Linux.

| Platform | Installation Method |
|---|---|
| Windows | Official CEA Desktop installer |
| macOS | Official CEA Desktop package |
| Linux | Source installation with Micromamba |

## 1. Windows

### 1.1 Download

Download **CEA v4.0.0-beta.8 for Windows** from:

https://www.cityenergyanalyst.com/

The installer is distributed as an `.exe` file, for example:

```text
Setup_CityEnergyAnalyst_4.0.0-beta.8.exe
```

### 1.2 Install

1. Run the downloaded `.exe` file.
2. Follow the installation wizard.
3. Launch **CEA Desktop** from the Start menu or desktop shortcut.

No separate Python, Conda, CMake, or compiler installation is required.

---

## 2. macOS

### 2.1 Download

Download **CEA v4.0.0-beta.8 for macOS** from:

https://www.cityenergyanalyst.com/

For Apple Silicon Macs, the package is distributed as a `.dmg` file, for example:

```text
CEA-4-Desktop-4.0.0-beta.8-arm64.dmg
```

### 2.2 Install

1. Open the downloaded `.dmg` file.
2. Drag **CEA** into the **Applications** folder.
3. Launch CEA from Applications.

No separate Python or development environment is required.

---

## 3. Linux

On Linux, CEA can be installed from source using **Micromamba**. This approach is suitable for local workstations, remote servers, and systems without `sudo` privileges.

### 3.1 Install Micromamba

```bash
mkdir -p $HOME/software/micromamba
cd $HOME/software/micromamba
curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj bin/micromamba
export PATH="$HOME/software/micromamba/bin:$PATH"
export MAMBA_ROOT_PREFIX="$HOME/.micromamba"
eval "$(micromamba shell hook --shell bash)"
```

### 3.2 Download CEA

```bash
mkdir -p $HOME/software/src
cd $HOME/software/src
git clone --branch v4.0.0-beta.8 --depth 1 https://github.com/architecture-building-systems/CityEnergyAnalyst.git
cd CityEnergyAnalyst
```

### 3.3 Create the Environment

Create the CEA environment using the provided `conda-lock.yml`:

```bash
micromamba create -y -n cea --file conda-lock.yml
micromamba activate cea
```

### 3.4 Install CEA

```bash
cd $HOME/software/src/CityEnergyAnalyst
python -m pip install -e .
```

On some Linux systems, `cea-external-tools` may need to be compiled locally. If the installation fails, follow Sections 3.5 and 3.6.

### 3.5 CMake Version Too Old

If the installation fails with:

```text
CMake 3.27.2 or higher is required.
You are running version 3.22.1
```

install a newer CMake inside the CEA environment:

```bash
micromamba install -n cea -c conda-forge "cmake>=3.27.2" ninja -y
export PATH="$CONDA_PREFIX/bin:$PATH"
hash -r
```

Then retry:

```bash
cd $HOME/software/src/CityEnergyAnalyst
python -m pip install -e .
```

### 3.6 Missing C++20 `<format>`

If CRAX compilation fails with:

```text
fatal error: format: No such file or directory
#include <format>
```

the system compiler is too old to provide the required C++20 standard library support.

Install GCC/G++ 13:

```bash
micromamba install -n cea -c conda-forge "gcc_linux-64=13" "gxx_linux-64=13" -y
```

Configure CMake to use the newer compiler:

```bash
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
export CMAKE_ARGS="-DCMAKE_C_COMPILER=$CC -DCMAKE_CXX_COMPILER=$CXX"
```

Install `cea-external-tools` separately:

```bash
python -m pip install --no-cache-dir "cea-external-tools==0.2.3"
```

Then install CEA again:

```bash
cd $HOME/software/src/CityEnergyAnalyst
python -m pip install -e .
```

---

## 4. Verify the Installation

### 4.1 Windows

Launch **CEA Desktop** from the Start menu or desktop shortcut.

The installation is successful if the CEA Desktop interface opens normally.

### 4.2 macOS

Launch **CEA** from the Applications folder.

The installation is successful if the CEA Desktop interface opens normally.

### 4.3 Linux

Run:

```bash
cea --help
```

The installation is successful if the CEA command-line help is displayed.

You can also check the installed version:

```bash
python -c "import cea; print(cea.__version__)"
```

For CEA v4.0.0-beta.8, the expected version is:

```text
4.0.0b8
```