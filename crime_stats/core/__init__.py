"""Módulos estadísticos del plugin Crime Stats CBA."""

from .aoristic import (
    agregar_dia_hora, agregar_hora, resumen_aoristic,
    DIAS_SEMANA, DIA_DICT,
)
from .wdd import (
    wdd, wdd_danio, wdd_acumulado, interpretar_wdd,
    ResultadoWDD, ResultadoWDDDanio,
)
from .sppt import (
    sppt, resumen_sppt, contornos_poisson,
)
from .series_temporales import (
    ytd_stats, datos_semanales,
    etest, etest_exposicion, denominador_recomendado,
    DENOMINADORES_RECOMENDADOS,
    scan_temporal,
)
from .estadistica_dia import (
    test_exacto_dia_semana, resumen_por_dia, tabla_hora_dia,
)

__all__ = [
    # Aorístico
    "agregar_dia_hora", "agregar_hora", "resumen_aoristic",
    "DIAS_SEMANA", "DIA_DICT",
    # WDD
    "wdd", "wdd_danio", "wdd_acumulado", "interpretar_wdd",
    "ResultadoWDD", "ResultadoWDDDanio",
    # SPPT
    "sppt", "resumen_sppt", "contornos_poisson",
    # Series temporales
    "ytd_stats", "datos_semanales", "scan_temporal",
    # E-test (con denominadores criminológicos — Fix C)
    "etest", "etest_exposicion", "denominador_recomendado",
    "DENOMINADORES_RECOMENDADOS",
    # Estadística por día
    "test_exacto_dia_semana", "resumen_por_dia", "tabla_hora_dia",
]
