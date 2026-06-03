"""
Módulo de Estadística Exacta por Día de Semana
Adaptado de crimepy (Andrew Wheeler) para análisis de patrones temporales
con muestras pequeñas.

Permite testear si la distribución de delitos por día de semana es uniforme
(o cualquier distribución esperada), usando el test exacto en vez de chi-cuadrado
(más confiable con menos de ~30 delitos).
"""

import numpy as np
from math import comb
from scipy.stats import chi2, chisquare
from scipy.special import gammaln
import pandas as pd


# ---------------------------------------------------------------------------
# Composiciones (distribuciones de n en m bins)
# ---------------------------------------------------------------------------

def composiciones(n, m):
    """
    Genera todas las composiciones posibles de n elementos en m categorías
    (equivalente a "todas las formas de distribuir n delitos en m días").

    Parámetros
    ----------
    n : int — total de eventos (delitos)
    m : int — número de categorías (días de semana = 7)

    Retorna
    -------
    np.ndarray de forma (num_composiciones, m)
    """
    if n == 0:
        return np.zeros((1, m), dtype=int)
    if m == 1:
        return np.array([[n]], dtype=int)

    from itertools import combinations
    total = comb(n + m - 1, m - 1)
    resultado = np.zeros((total, m), dtype=int)
    posiciones = list(range(n + m - 1))
    idx = 0
    for divisores in combinations(posiciones, m - 1):
        divisores = [-1] + list(divisores) + [n + m - 1]
        comp = [divisores[i + 1] - divisores[i] - 1 for i in range(m)]
        resultado[idx] = comp
        idx += 1
    return resultado


# ---------------------------------------------------------------------------
# Test exacto de distribución uniforme
# ---------------------------------------------------------------------------

def _log_multinomial(counts, probs):
    """Log-probabilidad multinomial de una distribución de conteos."""
    n = int(counts.sum())
    log_p = np.sum(counts * np.log(np.where(probs > 0, probs, 1e-300)))
    # gammaln(k+1) == log(k!) — evita el error de np.log sobre int de Python
    log_coef = gammaln(n + 1) - np.sum(gammaln(counts.astype(float) + 1))
    return log_coef + log_p


def test_exacto_dia_semana(conteos, probs_esperadas=None, alpha=0.05):
    """
    Test exacto de uniformidad por día de semana.

    Útil cuando n < 30 y el chi-cuadrado puede no ser confiable.

    Parámetros
    ----------
    conteos          : array-like de 7 enteros — delitos por día (Lun a Dom)
    probs_esperadas  : array-like de 7 floats o None
                       None → distribución uniforme (1/7 por día)
    alpha            : float — nivel de significancia

    Retorna
    -------
    dict con: estadistico_obs, p_valor_exacto, p_valor_chi2,
              significativo, interpretacion
    """
    conteos = np.array(conteos, dtype=int)
    n = conteos.sum()
    m = len(conteos)

    if probs_esperadas is None:
        probs_esperadas = np.full(m, 1.0 / m)
    else:
        probs_esperadas = np.array(probs_esperadas, dtype=float)
        probs_esperadas = probs_esperadas / probs_esperadas.sum()

    # Log-prob observada
    log_p_obs = _log_multinomial(conteos, probs_esperadas)

    # Generar todas las posibles distribuciones y calcular p-valor exacto
    # Solo factible para n pequeño (≤ 30) y m = 7
    if n > 40:
        # Demasiado costoso → usar chi-cuadrado
        stat, p_chi2 = chisquare(conteos, f_exp=probs_esperadas * n)
        return {
            'estadistico_obs': round(stat, 4),
            'p_valor_exacto': None,
            'p_valor_chi2': round(p_chi2, 4),
            'n': n,
            'significativo': p_chi2 < alpha,
            'interpretacion': _interpretar_dia(p_chi2, alpha, metodo='chi2')
        }

    todas_comp = composiciones(n, m)
    log_p_all = np.array([
        _log_multinomial(comp, probs_esperadas) for comp in todas_comp
    ])

    # p-valor = P(log_p ≤ log_p_obs)
    p_exacto = float(np.sum(log_p_all <= log_p_obs + 1e-10) / len(log_p_all))

    # También calcular chi-cuadrado para comparación
    stat_chi2, p_chi2 = chisquare(conteos, f_exp=probs_esperadas * n)

    return {
        'estadistico_obs': round(-log_p_obs, 4),
        'p_valor_exacto': round(p_exacto, 4),
        'p_valor_chi2': round(p_chi2, 4),
        'n': n,
        'significativo': p_exacto < alpha,
        'interpretacion': _interpretar_dia(p_exacto, alpha, metodo='exacto')
    }


def _interpretar_dia(p_valor, alpha, metodo='exacto'):
    if p_valor < alpha:
        return (f"Los delitos NO se distribuyen uniformemente por día de semana "
                f"(p = {p_valor:.4f}, test {metodo}). Hay días con concentración significativa.")
    return (f"No hay evidencia de concentración por día de semana "
            f"(p = {p_valor:.4f}, test {metodo}).")


# ---------------------------------------------------------------------------
# Resumen descriptivo por día
# ---------------------------------------------------------------------------

def resumen_por_dia(df, col_fecha, col_tipo=None):
    """
    Genera tabla de conteos y proporciones por día de semana.

    Parámetros
    ----------
    df       : pd.DataFrame
    col_fecha: str — columna datetime
    col_tipo : str o None — si se especifica, desglosa por tipo de delito

    Retorna
    -------
    pd.DataFrame con Día, Conteo, Proporción (%), PoissonZ vs uniforme
    """
    DIAS = ['Lunes', 'Martes', 'Miércoles', 'Jueves', 'Viernes', 'Sábado', 'Domingo']

    d = df[~df[col_fecha].isna()].copy()
    d[col_fecha] = pd.to_datetime(d[col_fecha], errors='coerce')
    d = d[~d[col_fecha].isna()].copy()
    d['_dia_num'] = d[col_fecha].dt.dayofweek

    if col_tipo:
        grupo = ['_dia_num', col_tipo]
    else:
        grupo = ['_dia_num']

    conteos = d.groupby(grupo).size().reset_index(name='Conteo')
    conteos['Día'] = conteos['_dia_num'].map({i: d for i, d in enumerate(DIAS)})
    total = conteos['Conteo'].sum() if col_tipo is None else conteos.groupby(col_tipo)['Conteo'].transform('sum')
    conteos['Proporcion_pct'] = (conteos['Conteo'] / total * 100).round(1)

    # Z Poisson vs uniforme
    esperado_uniforme = total / 7
    conteos['PoissonZ'] = 2 * (np.sqrt(conteos['Conteo']) - np.sqrt(esperado_uniforme))

    return conteos.drop('_dia_num', axis=1)


def tabla_hora_dia(df, col_fecha_hora, normalizar=True):
    """
    Tabla cruzada hora × día de semana (heatmap de delitos).

    Parámetros
    ----------
    df            : pd.DataFrame
    col_fecha_hora: str — columna datetime con hora
    normalizar    : bool — si True, proporciones en vez de conteos

    Retorna
    -------
    pd.DataFrame (24 filas × 7 columnas)
    """
    DIAS = ['Lun', 'Mar', 'Mié', 'Jue', 'Vie', 'Sáb', 'Dom']
    d = df[~df[col_fecha_hora].isna()].copy()
    d[col_fecha_hora] = pd.to_datetime(d[col_fecha_hora], errors='coerce')
    d = d[~d[col_fecha_hora].isna()].copy()
    d['_hora'] = d[col_fecha_hora].dt.hour
    d['_dia'] = d[col_fecha_hora].dt.dayofweek

    tabla = d.groupby(['_hora', '_dia']).size().unstack(fill_value=0)
    tabla.columns = [DIAS[c] for c in tabla.columns]
    tabla.index.name = 'Hora'

    # Asegurar todas las horas y días
    tabla = tabla.reindex(range(24), fill_value=0)
    for d_col in DIAS:
        if d_col not in tabla.columns:
            tabla[d_col] = 0
    tabla = tabla[DIAS]

    if normalizar:
        total = tabla.values.sum()
        if total > 0:
            tabla = (tabla / total * 100).round(2)

    return tabla
