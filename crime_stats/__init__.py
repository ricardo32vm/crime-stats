"""
Crime Stats CBA — Plugin de Estadística Criminológica
Universidad Nacional de Villa María — Licenciatura en Seguridad
Cátedra: Nuevas Tecnologías Aplicadas a la Gestión de la Seguridad

Basado en crimepy (Andrew Wheeler, Crime De-Coder LLC)
Adaptado para datos DPAD — Policía de la Provincia de Córdoba
"""


def classFactory(iface):
    from .plugin import CrimeStatsCBA
    return CrimeStatsCBA(iface)
