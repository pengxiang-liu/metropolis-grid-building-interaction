@echo off
setlocal DisableDelayedExpansion

REM Resolve the project's .tmp directory relative to this script.
for %%I in ("%~dp0..\.tmp") do set "TMP_PATH=%%~fI"

if not exist "%TMP_PATH%\" (
    md "%TMP_PATH%"
    if errorlevel 1 (
        echo Failed to create "%TMP_PATH%". Script exiting.
        exit /b 1
    )
)

REM Include hidden entries. Pass names through a variable to preserve special characters.
for /f "eol=| delims=" %%I in ('dir /b /a "%TMP_PATH%"') do (
    set "ITEM_NAME=%%I"
    call :cleanup_item
    if errorlevel 1 exit /b 1
)

REM Empty trash without deleting its .gitkeep placeholder.
set "TRASH_PATH=%TMP_PATH%\trash"
REM Recreate a linked trash directory without cleaning its target.
for %%I in ("%TRASH_PATH%") do set "TRASH_ATTRIBUTES=%%~aI"
if not defined TRASH_ATTRIBUTES set "TRASH_ATTRIBUTES=-"
if not "%TRASH_ATTRIBUTES:l=%"=="%TRASH_ATTRIBUTES%" (
    set "ITEM_PATH=%TRASH_PATH%"
    call :delete_item
    if errorlevel 1 exit /b 1
)

if not exist "%TRASH_PATH%\" (
    echo Creating "%TRASH_PATH%"...
    md "%TRASH_PATH%"
    if errorlevel 1 (
        echo Failed to create "%TRASH_PATH%". Script exiting.
        exit /b 1
    )
)

for /f "eol=| delims=" %%I in ('dir /b /a "%TRASH_PATH%"') do (
    set "ITEM_NAME=%%I"
    call :cleanup_trash_item
    if errorlevel 1 exit /b 1
)

echo Successfully cleaned "%TMP_PATH%" and emptied trash.
exit /b 0

:cleanup_item
set "ITEM_PATH=%TMP_PATH%\%ITEM_NAME%"
if exist "%ITEM_PATH%\" (
    for %%K in (archive bench download image logging model sandbox trash) do (
        if /i "%ITEM_NAME%"=="%%K" exit /b 0
    )
)
call :delete_item
exit /b %errorlevel%

:cleanup_trash_item
if /i "%ITEM_NAME%"==".gitkeep" exit /b 0
set "ITEM_PATH=%TRASH_PATH%\%ITEM_NAME%"
call :delete_item
exit /b %errorlevel%

:delete_item
echo Deleting "%ITEM_PATH%"...
if exist "%ITEM_PATH%\" (
    rd /s /q "%ITEM_PATH%"
) else (
    del /f /q /a "%ITEM_PATH%"
)
if exist "%ITEM_PATH%" (
    echo Failed to delete "%ITEM_PATH%". Script exiting.
    exit /b 1
)
exit /b 0
