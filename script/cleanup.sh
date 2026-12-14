#!/bin/bash

# Resolve the project's .tmp directory relative to this script.
PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1
TMP_PATH="$PROJECT_ROOT/.tmp"

if ! mkdir -p -- "$TMP_PATH"; then
    echo "Failed to create $TMP_PATH. Script exiting." >&2
    exit 1
fi

# Include hidden entries and ignore unmatched globs when .tmp is empty.
shopt -s dotglob nullglob
for item in "$TMP_PATH"/*; do
    if [[ -d "$item" ]]; then
        case "${item##*/}" in
            archive|bench|download|image|logging|model|sandbox|trash) continue ;;
        esac
    fi

    echo "Deleting $item..."
    if ! rm -rf -- "$item"; then
        echo "Failed to delete $item. Script exiting." >&2
        exit 1
    fi
done

# Empty trash without deleting its .gitkeep placeholder.
FOLDER_NAME="$TMP_PATH/trash"
# Recreate a linked trash directory without cleaning its target.
if [[ -L "$FOLDER_NAME" ]]; then
    echo "Deleting $FOLDER_NAME..."
    if ! rm -f -- "$FOLDER_NAME"; then
        echo "Failed to delete $FOLDER_NAME. Script exiting." >&2
        exit 1
    fi
fi

if ! mkdir -p -- "$FOLDER_NAME"; then
    echo "Failed to create the $FOLDER_NAME folder. Script exiting." >&2
    exit 1
fi

for item in "$FOLDER_NAME"/*; do
    [[ "${item##*/}" == ".gitkeep" ]] && continue

    echo "Deleting $item..."
    if ! rm -rf -- "$item"; then
        echo "Failed to delete $item. Script exiting." >&2
        exit 1
    fi
done

echo "Successfully cleaned $TMP_PATH and emptied trash."
