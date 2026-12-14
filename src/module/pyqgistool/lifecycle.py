# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""Explicit lifecycle management for caller-owned standalone QGIS apps."""

from qgis.core import QgsProject
from qgis.PyQt import sip
from qgis.PyQt.QtCore import QCoreApplication, QEvent, QThreadPool


def shutdown_qgis(qgis_app) -> None:
    """Release QGIS and Qt resources before Python tears down its modules.

    Call from a finally block covering initQgis() and all application work,
    on the thread which created the standalone application. The caller must
    finish rendering and release its local QGIS objects first. Do not use
    this to shut down an application owned by a QGIS desktop host.

    None and already destroyed applications are safe to pass. Destruction
    is attempted even when provider or deferred-event cleanup raises.
    """
    if qgis_app is None or sip.isdeleted(qgis_app):
        return

    try:
        QThreadPool.globalInstance().waitForDone()
        QgsProject.instance().clear()
        qgis_app.exitQgis()
    finally:
        try:
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        finally:
            # exitQgis() releases registries, but leaves QApplication alive.
            # Destroy it while Qt is still initialized, including main-thread
            # thread-local storage used by QGIS and its providers.
            sip.delete(qgis_app)
