@echo off
setlocal

REM Set the folder name to operate on
set FOLDER_NAME=.\.tmp\trash

REM Check if the folder exists, and delete it if it does
if exist "%FOLDER_NAME%" (
    echo Deleting the %FOLDER_NAME% folder...
    rd /s /q "%FOLDER_NAME%"
    if errorlevel 1 (
        echo Failed to delete the %FOLDER_NAME% folder. Script exiting.
        exit /b 1
    )
)

REM Create a new folder
echo Creating the %FOLDER_NAME% folder...
md "%FOLDER_NAME%"
if errorlevel 1 (
    echo Failed to create the %FOLDER_NAME% folder. Script exiting.
    exit /b 1
)

echo The %FOLDER_NAME% folder has been successfully cleaned up and recreated.