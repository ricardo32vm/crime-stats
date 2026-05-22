"""
Módulo SPPT — Spatial Point Pattern Test
Adaptado de crimepy (Andrew Wheeler) para comparación espacial de delitos
en la Provincia de Córdoba.

Permite comparar si la distribución espacial del delito cambió entre dos períodos
(ej. antes y después de un dispositivo, o entre dos años).

Referencia
----------
Wheeler, Steenbeek & Andresen (2018). Transactions in GIS, 22(3), 760-774.
"""

import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency, false_discovery_control


def _chi2_celda(fila, correccion=True):
    """Chi-cuadrado para una celda de la tabla de contingencia 2×2."""
    tabla = fila.values.astype(float).reshape((2, 2)).T
    _, p, _, _ = chi2_contingency(tabla, correction=correccion)
    return p


def sppt(df, col_periodo1, col_periodo2, metodo='by', correccion=True, eliminar_cero=True):
    """
    Test SPPT: compara la distribución espacial del delito entre dos períodos.

    Cada fila del DataFrame representa una unidad de área (celda, radio censal,
    cuadrícula, barrio, comisaría, etc.).

    Parámetros
    ----------
    df           : pd.DataFrame — una fila por unidad espacial
    col_periodo1 : str — conteos del período base (ej. '2023')
    col_periodo2 : str — conteos del período a comparar (ej. '2024')
    metodo       : str — corrección FDR: 'by' (correlación arbitraria, más conservador)
                   o 'bh' (Benjamini-Hochberg, más liberal)
    correccion   : bool — aplicar corrección de Yates al chi-cuadrado
    eliminar_cero: bool — excluir áreas con cero en ambos períodos

    Retorna
    -------
    pd.DataFrame con columnas: col_periodo1, col_periodo2, Prop1, Prop2,
                                Diferencia, p_valor, q_valor (FDR)

    Interpretación
    --------------
    - q_valor < 0.05 → el área cambió significativamente su participación
    - Diferencia > 0 → el área concentra MÁS delito en período 2 respecto al total
    - Diferencia < 0 → el área concentra MENOS delito en período 2
    """
    datos = df[[col_periodo1, col_periodo2]].copy()

    if eliminar_cero:
        datos = datos[datos[[col_periodo1, col_periodo2]].sum(axis=1) > 0].copy()

    total1 = df[col_periodo1].sum()
    total2 = df[col_periodo2].sum()

    datos['_R1'] = total1 - datos[col_periodo1]
    datos['_R2'] = total2 - datos[col_periodo2]

    datos['p_valor'] = datos[[col_periodo1, col_periodo2, '_R1', '_R2']].apply(
        _chi2_celda, correccion=correccion, axis=1
    )
    datos['q_valor'] = false_discovery_control(datos['p_valor'], method=metodo)
    datos['Prop1'] = datos[col_periodo1] / total1
    datos['Prop2'] = datos[col_periodo2] / total2
    datos['Diferencia'] = datos['Prop2'] - datos['Prop1']

    return datos[[col_periodo1, col_periodo2, 'Prop1', 'Prop2',
                  'Diferencia', 'p_valor', 'q_valor']]


def resumen_sppt(resultado_sppt, alpha_q=0.05):
    """
    Genera resumen del SPPT: cuántas áreas aumentaron, bajaron o no cambiaron.

    Parámetros
    ----------
    resultado_sppt : pd.DataFrame — salida de sppt()
    alpha_q        : float — umbral de q_valor para significancia

    Retorna
    -------
    dict con claves: total_areas, sin_cambio, aumento, reduccion,
                     indice_similaridad (S), interpretacion
    """
    total = len(resultado_sppt)
    sig = resultado_sppt[resultado_sppt['q_valor'] < alpha_q]
    aumento = (sig['Diferencia'] > 0).sum()
    reduccion = (sig['Diferencia'] < 0).sum()
    sin_cambio = total - len(sig)

    # Índice S de Andresen: proporción de áreas sin cambio significativo
    s = sin_cambio / total if total > 0 else 0

    if s >= 0.90:
        interp = "Distribución espacial muy similar (S ≥ 0.90)"
    elif s >= 0.75:
        interp = "Distribución espacial moderadamente similar (0.75 ≤ S < 0.90)"
    else:
        interp = "Distribución espacial sustancialmente diferente (S < 0.75)"

    return {
        'total_areas': total,
        'sin_cambio': sin_cambio,
        'aumento': int(aumento),
        'reduccion': int(reduccion),
        'indice_similaridad_S': round(s, 4),
        'interpretacion': interp
    }


def contornos_poisson(df, col_pre, col_post, niveles=(-3, 0, 3),
                      min_x=5, max_x=None, pasos=1000):
    """
    Calcula contornos de referencia Poisson para el diagrama pre vs post.

    Útil para identificar áreas "outliers" respecto a la tendencia global.

    Retorna pd.DataFrame en formato wide (columnas = niveles de z).
    """
    ratio_global = df[col_post].sum() / df[col_pre].sum()
    niveles = np.array(niveles)
    max_x = df[col_pre].max() * 1.05 if max_x is None else max_x

    x = np.linspace(np.sqrt(min_x), np.sqrt(max_x), pasos) ** 2
    datos_cont = np.tile(x, niveles.shape[0])
    datos_niv = np.repeat(niveles, x.shape[0])
    cont = pd.DataFrame({'x': datos_cont, 'nivel': datos_niv})
    cont['esperado'] = cont['x'] * ratio_global
    cont['var'] = cont['x'] * (ratio_global ** 2)
    cont['y'] = (cont['esperado'] + cont['nivel'] * np.sqrt(cont['var'])).clip(0)

    return cont.pivot(index='x', values='y', columns='nivel')
