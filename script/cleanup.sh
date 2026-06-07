#!/bin/bash

# Set the folder name to operate on
FOLDER_NAME=".tmp/trash"

# Check if the folder exists, and delete it if it does
if [ -d "$FOLDER_NAME" ]; then
    echo "Deleting the $FOLDER_NAME folder..."
    rm -rf "$FOLDER_NAME"
    if [ $? -ne 0 ]; then
        echo "Failed to delete the $FOLDER_NAME folder. Script exiting."
        exit 1
    fi
fi

# Create a new folder
echo "Creating the $FOLDER_NAME folder..."
mkdir "$FOLDER_NAME"
if [ $? -ne 0 ]; then
    echo "Failed to create the $FOLDER_NAME folder. Script exiting."
    exit 1
fi

echo "The $FOLDER_NAME folder has been successfully cleaned up and recreated."