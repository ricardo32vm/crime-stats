"""
Plugin principal — Crime Stats CBA
Integración con QGIS: menú, diálogo principal, conexión con capas vectoriales.
"""

import os
from qgis.PyQt.QtWidgets import QAction, QMessageBox
from qgis.PyQt.QtGui import QIcon
from qgis.core import QgsProject

from .ui.dialogo_principal import DialogoPrincipal


class CrimeStatsCBA:
    """Clase principal del plugin registrada por QGIS."""

    def __init__(self, iface):
        self.iface = iface
        self.acciones = []
        self.menu = "Crime Stats CBA"
        self.dialogo = None

    def initGui(self):
        """Crea las entradas de menú y botones en la barra de herramientas."""
        icono_path = os.path.join(os.path.dirname(__file__), 'resources', 'icon.png')
        icono = QIcon(icono_path) if os.path.exists(icono_path) else QIcon()

        accion = QAction(icono, "Crime Stats CBA", self.iface.mainWindow())
        accion.triggered.connect(self.ejecutar)
        accion.setEnabled(True)
        self.iface.addPluginToMenu(self.menu, accion)
        self.iface.addToolBarIcon(accion)
        self.acciones.append(accion)

    def unload(self):
        """Limpia el menú y la barra al descargar el plugin."""
        for accion in self.acciones:
            self.iface.removePluginMenu(self.menu, accion)
            self.iface.removeToolBarIcon(accion)

    def ejecutar(self):
        """Abre el diálogo principal."""
        if self.dialogo is None:
            self.dialogo = DialogoPrincipal(self.iface)
        self.dialogo.show()
        self.dialogo.raise_()
        self.dialogo.activateWindow()
