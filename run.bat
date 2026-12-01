@echo off
chcp 65001 >nul
setlocal EnableExtensions

set "BASE_DIR=%~dp0"
if "%BASE_DIR:~-1%"=="\" set "BASE_DIR=%BASE_DIR:~0,-1%"

REM Pin all model/cache paths inside this portable folder
set "HF_HOME=%BASE_DIR%\models\hf_cache"
set "HUGGINGFACE_HUB_CACHE=%BASE_DIR%\models\hf_cache\hub"
set "TORCH_HOME=%BASE_DIR%\models\torch_cache"
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "PATH=%BASE_DIR%\bin;%PATH%"

set "PORTABLE_PY=%BASE_DIR%\python\python.exe"

REM 1) If bundled portable Python does not exist yet (e.g. freshly cloned from GitHub),
REM    automatically download standalone Python 3.11 + PyTorch CUDA + dependencies once.
if not exist "%PORTABLE_PY%" (
    echo ======================================================================
    echo  [First-Time Setup] Setting up Portable Python 3.11 + CUDA PyTorch...
    echo  (No system Python installation required - everything stays in folder)
    echo ======================================================================
    set "PY_TAR=%BASE_DIR%\_py_standalone.tar.gz"
    set "PY_URL=https://github.com/astral-sh/python-build-standalone/releases/download/20261124/cpython-3.11.18%%2B20261124-x86_64-pc-windows-msvc-install_only.tar.gz"

    echo [1/4] Downloading standalone Python 3.11...
    curl -L --fail -o "%PY_TAR%" "%PY_URL%"
    if errorlevel 1 (
        echo [Error] Failed to download standalone Python. Check your internet connection.
        pause
        exit /b 1
    )

    echo [2/4] Extracting Python...
    tar -xzf "%PY_TAR%" -C "%BASE_DIR%"
    del /f /q "%PY_TAR%" >nul 2>&1

    echo [3/4] Installing PyTorch...
    where nvidia-smi >nul 2>&1
    if not errorlevel 1 (
        echo  -> NVIDIA GPU detected! Installing PyTorch CUDA 12.4...
        "%PORTABLE_PY%" -m pip install --no-cache-dir torch==2.6.0+cu124 torchvision==0.21.0+cu124 torchaudio==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
    ) else (
        echo  -> NVIDIA GPU not detected. Installing CPU PyTorch...
        "%PORTABLE_PY%" -m pip install --no-cache-dir torch torchvision torchaudio
    )
    if errorlevel 1 (
        echo [Error] Failed to install PyTorch.
        pause
        exit /b 1
    )

    echo [4/4] Installing application dependencies...
    "%PORTABLE_PY%" -m pip install --no-cache-dir -r "%BASE_DIR%\requirements.txt"
    if errorlevel 1 (
        echo [Error] Failed to install requirements.
        pause
        exit /b 1
    )

    REM Install prebuilt Windows KenLM .pyd if included in repo
    if exist "%BASE_DIR%\prebuilt\kenlm.cp311-win_amd64.pyd" (
        copy /y "%BASE_DIR%\prebuilt\kenlm.cp311-win_amd64.pyd" "%BASE_DIR%\python\Lib\site-packages\" >nul
        echo  -> Installed prebuilt KenLM 5-gram native module!
    )
    echo Setup complete!
    echo.
)

echo [Portable] Launching EmbeddingGemma-2 Timeline Analyzer...
"%PORTABLE_PY%" "%BASE_DIR%\main.py" %*
if errorlevel 1 (
    echo.
    echo [Error] Application exited with code %errorlevel%.
    pause
)
exit /b %errorlevel%
