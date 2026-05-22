"""
Módulo de Análisis Aorístico
Adaptado de crimepy (Andrew Wheeler) para datos DPAD - Policía Pcia. Córdoba

El análisis aorístico distribuye la probabilidad de ocurrencia de un delito
en el rango temporal incierto entre hora_inicio y hora_fin.
Útil cuando solo se conoce que el hecho ocurrió "entre las 20 y las 23hs".
"""

import pandas as pd
import numpy as np

# --- Constantes ---
DIAS_SEMANA = ['Lun', 'Mar', 'Mié', 'Jue', 'Vie', 'Sáb', 'Dom']
DIA_DICT = {i: d for i, d in enumerate(DIAS_SEMANA)}
WEEK_HOUR_TUPLES = [(dia, hr) for dia in range(7) for hr in range(24)]
WEEK_HOUR_DF = pd.DataFrame(WEEK_HOUR_TUPLES, columns=['dia_semana', 'hora'])
WEEKDAY_HOUR_INDEX = {(d, h): idx for idx, (d, h) in enumerate(WEEK_HOUR_TUPLES)}
WEEK_EQUAL = np.full(168, 1.0 / 168)

# Colores para el gráfico (escala de calor rojo-crema)
COLORES_SEMANA = ['#BABABA', '#878787', '#3F0001', '#7F0103', '#D6604D', '#F4A582', '#FDDBC7']


def calcular_pesos_fila(inicio, fin):
    """
    Calcula el vector de 168 pesos (7 días × 24 horas) para un evento.

    Si inicio == fin o fin es nulo → peso 1.0 en esa hora exacta.
    Si duración > 7 días → distribución uniforme.
    """
    if pd.isna(inicio):
        return None

    if pd.isna(fin):
        fin = inicio

    if inicio > fin:
        inicio, fin = fin, inicio

    duracion_min = (fin - inicio).total_seconds() / 60
    if duracion_min > 10080:  # más de 7 días → uniforme
        return WEEK_EQUAL.copy()

    beg = inicio.floor('h')
    end = fin.floor('h')
    rango = pd.date_range(beg, end, freq='1h')

    if len(rango) == 1:
        result = np.zeros(168)
        result[WEEKDAY_HOUR_INDEX[(beg.weekday(), beg.hour)]] = 1.0
        return result

    total_min = (fin - inicio).total_seconds() / 60
    if total_min <= 0:
        result = np.zeros(168)
        result[WEEKDAY_HOUR_INDEX[(beg.weekday(), beg.hour)]] = 1.0
        return result

    result = np.zeros(168)
    for j, hora_dt in enumerate(rango):
        if j == 0:
            mins = 60 - (inicio - beg).total_seconds() / 60
        elif j == len(rango) - 1:
            mins = (fin - end).total_seconds() / 60
        else:
            mins = 60.0
        weight = mins / total_min
        key = (hora_dt.weekday(), hora_dt.hour)
        if key in WEEKDAY_HOUR_INDEX:
            result[WEEKDAY_HOUR_INDEX[key]] += weight

    return result


def calcular_pesos_serie(serie_inicio, serie_fin):
    """
    Procesa dos Series de pandas (inicio y fin) y devuelve
    una matriz numpy (n_filas × 168).
    """
    n = len(serie_inicio)
    matriz = np.zeros((n, 168))
    for i in range(n):
        pesos = calcular_pesos_fila(serie_inicio.iloc[i], serie_fin.iloc[i])
        if pesos is not None:
            matriz[i] = pesos
    return matriz


def agregar_dia_hora(df, col_inicio, col_fin, grupo=None):
    """
    Agrega los pesos aorísticos por día-hora, opcionalmente por grupo.

    Parámetros
    ----------
    df : pd.DataFrame
    col_inicio : str  — columna datetime de inicio del hecho
    col_fin    : str  — columna datetime de fin del hecho (puede tener nulos)
    grupo      : str o list, opcional — campo(s) para agrupar (ej. 'tipo_delito')

    Retorna
    -------
    pd.DataFrame con columnas [grupo], dia_semana, hora, peso
    """
    serie_ini = pd.to_datetime(df[col_inicio], errors='coerce')
    serie_fin = pd.to_datetime(df[col_fin], errors='coerce')
    matriz = calcular_pesos_serie(serie_ini, serie_fin)

    if grupo is None:
        totales = matriz.sum(axis=0)
        res = WEEK_HOUR_DF.copy()
        res['peso'] = totales
        return res

    if isinstance(grupo, str):
        grupo = [grupo]

    resultados = []
    for vals, sub_mask in df.groupby(grupo).groups.items():
        indices = df.index.get_indexer(sub_mask if hasattr(sub_mask, '__iter__') else [sub_mask])
        # Manejo robusto: sub_mask puede ser índices del df original
        mask = df.index.isin(sub_mask if hasattr(sub_mask, '__iter__') else [sub_mask])
        fila_indices = np.where(mask)[0]
        pesos_grupo = matriz[fila_indices].sum(axis=0)
        sub_df = WEEK_HOUR_DF.copy()
        if isinstance(vals, tuple):
            for col, val in zip(grupo, vals):
                sub_df[col] = val
        else:
            sub_df[grupo[0]] = vals
        sub_df['peso'] = pesos_grupo
        resultados.append(sub_df)

    if resultados:
        final = pd.concat(resultados, ignore_index=True)
        cols_orden = grupo + ['dia_semana', 'hora', 'peso']
        return final[cols_orden].sort_values(grupo + ['dia_semana', 'hora']).reset_index(drop=True)
    return WEEK_HOUR_DF.copy()


def agregar_hora(df, col_inicio, col_fin, grupo=None):
    """
    Versión simplificada: solo por hora (suma sobre días).
    """
    res = agregar_dia_hora(df, col_inicio, col_fin, grupo)
    if grupo:
        return res.groupby(grupo + ['hora'], as_index=False)['peso'].sum()
    return res.groupby('hora', as_index=False)['peso'].sum()


def resumen_aoristic(df, col_inicio, col_fin, grupo=None):
    """
    Genera un resumen legible con etiquetas en español.

    Retorna DataFrame con dia_nombre, hora, peso.
    """
    res = agregar_dia_hora(df, col_inicio, col_fin, grupo)
    res['dia_nombre'] = res['dia_semana'].map(DIA_DICT)
    return res
