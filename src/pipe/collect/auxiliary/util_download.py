# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script stores the utility functions for downloading the files from 
the open data portals.
"""

import os
import re
import time

import requests
from tqdm import tqdm


# ----------------------------------------------------------------------- #
# download the file with progress bar
def tqdm_downloader(url, filename, progress = True, *, max_retries = 5,
                    timeout = (10, 60)):
    """
    Download through ``filename.part`` and resume it on the next call.

    Interrupted downloads retain their temporary file. Servers that ignore
    Range requests are downloaded from scratch. Only complete downloads 
    replace the destination. A URL must refer to the same resource when 
    resuming; remove its .part file to force a fresh download.

    Retry connection failures, timeouts and interrupted streams up to
    ``max_retries`` times, with exponential backoff capped at 30 seconds.
    ``timeout`` specifies connection and read inactivity limits in seconds.
    Exhausted retries raise the last error and retain the partial download.
    """
    if not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError("max_retries must be a non-negative integer")
    for attempt in range(max_retries + 1):
        try:
            _download_once(url, filename, progress, timeout)
            return
        except (requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
                requests.exceptions.ChunkedEncodingError):
            if attempt == max_retries:
                raise
            time.sleep(min(2 ** min(attempt, 5), 30))


def _download_once(url, filename, progress, timeout):
    """Attempt a download using the latest on-disk resume position."""
    temporary = os.fspath(filename) + ".part"
    offset = os.path.getsize(temporary) if os.path.exists(temporary) else 0
    # Byte ranges must refer to the same bytes that are written to disk.
    headers = {"Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    response = requests.get(url, headers = headers, stream = True,
                            timeout = timeout)
    # A stale or already complete partial file can be outside the server's
    # range. Re-download rather than assuming that the local file is complete.
    if response.status_code == 416 and offset:
        response.close()
        headers.pop("Range")
        response = requests.get(url, headers = headers, stream = True,
                                timeout = timeout)
        offset = 0

    with response:
        response.raise_for_status()
        if response.headers.get("Content-Encoding", "identity").lower() != "identity":
            raise ValueError("Cannot resume a download with encoded content")
        if response.status_code == 206:
            content_range = re.fullmatch(
                r"bytes (\d+)-(\d+)/(\d+)",
                response.headers.get("Content-Range", ""))
            if content_range is None:
                raise ValueError("Missing or invalid Content-Range for download")
            start, end, total = map(int, content_range.groups())
            if start != offset or not start <= end < total:
                raise ValueError("Download range does not match the temporary file")
            expected = end + 1
        elif response.status_code == 200:
            offset = 0
            length = response.headers.get("Content-Length")
            total = int(length) if length is not None else None
            expected = total
        else:
            raise ValueError(f"Unexpected download status: {response.status_code}")

        downloaded = offset
        with open(temporary, "ab" if offset else "wb") as f:
            with tqdm(total = total, initial = offset, unit = "B",
                      unit_scale = True, unit_divisor = 1024,
                      disable = not progress) as bar:
                for chunk in response.iter_content(chunk_size = 1024 ** 2):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        bar.update(len(chunk))
        if expected is not None and downloaded != expected:
            raise requests.exceptions.ChunkedEncodingError(
                "Download ended with an unexpected number of bytes")
        if total is not None and downloaded != total:
            raise requests.exceptions.ChunkedEncodingError(
                "Download is incomplete")
    os.replace(temporary, filename)
