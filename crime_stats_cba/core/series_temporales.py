"""
Módulo de Series Temporales
Adaptado de crimepy (Andrew Wheeler) para monitoreo de tendencias delictivas
en la Provincia de Córdoba.

Incluye:
- ytd_stats: comparación año a la fecha vs años anteriores
- datos_semanales: tendencia semanal con bandas de confianza
- scan_temporal: detección de picos anómalos (estadístico de Naus)
- etest: test exacto de igualdad de tasas Poisson
"""

import pandas as pd
import numpy as np
from datetime import timedelta
from scipy.stats import norm, poisson
from scipy.special import logsumexp
import math


# ---------------------------------------------------------------------------
# YTD — Año a la Fecha
# ---------------------------------------------------------------------------

def ytd_stats(df, col_fecha, col_grupo=None, anios_previos=1, promedio=True, recortar_ultimo=True):
    """
    Estadísticas YTD (Year-To-Date): compara el año actual contra años anteriores
    hasta la misma fecha.

    Parámetros
    ----------
    df             : pd.DataFrame
    col_fecha      : str — columna de fechas (datetime)
    col_grupo      : str, list o None — variable(s) de agrupación (ej. 'tipo_delito',
                     'comisaria'). None o lista vacía → sin agrupación, total general.
    anios_previos  : int — cuántos años anteriores incluir
    promedio       : bool — si True, calcula promedio de años anteriores
    recortar_ultimo: bool — excluir el último día (evitar días parciales)

    Retorna
    -------
    (pd.DataFrame con estadísticas YTD, str con la fecha de corte)
    """
    d = df[~df[col_fecha].isna()].copy()
    d[col_fecha] = pd.to_datetime(d[col_fecha], errors='coerce')
    d = d[~d[col_fecha].isna()].copy()
    d[col_fecha] = pd.to_datetime(d[col_fecha].dt.date)

    # Normalizar col_grupo: None / '' / lista vacía → sin agrupación
    if col_grupo is None or col_grupo == '':
        col_grupo_l = []
    elif isinstance(col_grupo, str):
        col_grupo_l = [col_grupo]
    else:
        col_grupo_l = [c for c in col_grupo if c]  # filtra vacíos dentro de la lista

    ultima_fecha = d[col_fecha].max()
    if recortar_ultimo:
        ultima_fecha -= pd.Timedelta(days=1)

    anio_act, mes_act, dia_act = ultima_fecha.year, ultima_fecha.month, ultima_fecha.day

    d2 = d[[col_fecha] + col_grupo_l].copy()
    d2['_anio'] = d2[col_fecha].dt.year
    d2['_mes'] = d2[col_fecha].dt.month
    d2['_dia'] = d2[col_fecha].dt.day
    # Excluir 29 de febrero: al normalizar al año base 2000 (bisiesto)
    # pandas falla con "duplicate keys" en años que tienen ese día.
    # Solución: descartarlo antes de la normalización.
    es_feb29 = (d2['_mes'] == 2) & (d2['_dia'] == 29)
    d2 = d2[~es_feb29].copy()
    d2['_fecha_norm'] = pd.to_datetime(
        {'year': 2000, 'month': d2['_mes'], 'day': d2['_dia']},
        errors='coerce'
    )
    d2 = d2[~d2['_fecha_norm'].isna()].copy()

    limite = pd.to_datetime(f'2000-{mes_act:02d}-{dia_act:02d}')
    d2 = d2[d2['_fecha_norm'] <= limite].copy()

    anios_incluir = list(range(anio_act - anios_previos, anio_act + 1))
    d2 = d2[d2['_anio'].isin(anios_incluir)]

    conteos = d2.groupby(col_grupo_l + ['_anio'], as_index=False)[col_fecha].size()
    if col_grupo_l:
        # Con agrupación: index = columna(s) de grupo
        pivot_index = col_grupo_l if len(col_grupo_l) > 1 else col_grupo_l[0]
        tabla = conteos.pivot(index=pivot_index, columns='_anio', values='size').fillna(0)
        cols_anio = sorted(tabla.columns, reverse=True)
        tabla = tabla[cols_anio].reset_index()
    else:
        # Sin agrupación: una sola fila con el total general
        tabla = conteos.pivot_table(index=None, columns='_anio', values='size',
                                    aggfunc='sum').fillna(0)
        cols_anio = sorted(tabla.columns, reverse=True)
        tabla = tabla[cols_anio].reset_index(drop=True)
    anio_actual = cols_anio[0]
    anios_prev = cols_anio[1:]

    if promedio and len(anios_prev) > 1:
        etiqueta_prom = f'Promedio {len(anios_prev)} años anteriores'
        tabla[etiqueta_prom] = tabla[anios_prev].mean(axis=1)
        tabla['Diferencia'] = tabla[anio_actual] - tabla[etiqueta_prom]
        tabla['PoissonZ'] = 2 * (np.sqrt(tabla[anio_actual]) - np.sqrt(tabla[etiqueta_prom]))
    else:
        anio_ref = anios_prev[0] if anios_prev else anio_actual
        tabla['Diferencia'] = tabla[anio_actual] - tabla[anio_ref]
        tabla['PoissonZ'] = 2 * (np.sqrt(tabla[anio_actual]) - np.sqrt(tabla[anio_ref]))

    return tabla, ultima_fecha.strftime('%Y-%m-%d')


# ---------------------------------------------------------------------------
# Tendencia Semanal con Bandas de Control
# ---------------------------------------------------------------------------

def datos_semanales(df, col_fecha, inicio_semana=None, fin_semana=None, suavizado=8, z=3):
    """
    Agrega los delitos por semana y calcula bandas de control estadístico.

    Parámetros
    ----------
    df             : pd.DataFrame
    col_fecha      : str
    inicio_semana  : str o None — fecha de inicio (lunes), o automático
    fin_semana     : str o None
    suavizado      : int — número de semanas para calcular la media móvil
    z              : float — ancho de las bandas (z=3 → 99.7% bajo normalidad)

    Retorna
    -------
    pd.DataFrame con columnas: Semana, Conteo, MediaMovil, BandaInf, BandaSup, Anomalo
    """
    d = df[~df[col_fecha].isna()].copy()
    d[col_fecha] = pd.to_datetime(d[col_fecha], errors='coerce')
    d = d[~d[col_fecha].isna()].copy()
    fecha_min = d[col_fecha].min().date()

    if inicio_semana is None:
        inicio_semana = fecha_min + timedelta(7 - fecha_min.weekday())
    else:
        inicio_semana = pd.to_datetime(inicio_semana).date()

    if fin_semana is None:
        fin_semana = d[col_fecha].max().date() + timedelta(1)
        semanas = pd.date_range(inicio_semana, fin_semana, freq='7D', inclusive='both')[:-1]
    else:
        fin_semana = pd.to_datetime(fin_semana).date() + timedelta(1)
        semanas = pd.date_range(inicio_semana, fin_semana, freq='7D', inclusive='both')[:-1]

    df_sem = pd.DataFrame(semanas, columns=['Semana'])

    # Asignar cada delito a su semana
    dias_desde_inicio = np.floor(
        (d[col_fecha] - pd.Timestamp(inicio_semana)).dt.days / 7
    ).astype(int)
    conteos_semana = dias_desde_inicio.value_counts()
    df_sem['Conteo'] = df_sem.index.map(conteos_semana).fillna(0).astype(int)

    # Media móvil (ventana cerrada izquierda = solo semanas anteriores)
    df_sem['MediaMovil'] = df_sem['Conteo'].rolling(suavizado, closed='left').mean()
    df_sem['StdMovil'] = df_sem['Conteo'].rolling(suavizado, closed='left').std()

    # Bandas de control Poisson (raíz de la media como estimación de varianza)
    df_sem['BandaSup'] = df_sem['MediaMovil'] + z * np.sqrt(df_sem['MediaMovil'])
    df_sem['BandaInf'] = (df_sem['MediaMovil'] - z * np.sqrt(df_sem['MediaMovil'])).clip(0)

    # Marcar semanas anómalas
    df_sem['Anomalo'] = (
        (df_sem['Conteo'] > df_sem['BandaSup']) |
        (df_sem['Conteo'] < df_sem['BandaInf'])
    )

    return df_sem


# ---------------------------------------------------------------------------
# E-test: igualdad de tasas Poisson
# ---------------------------------------------------------------------------

def _min_pmf(r, log_eps=-500):
    if r < 10:
        x = np.arange(0, int(np.ceil(r)) * 40 + 1)
    elif r < 100:
        x = np.arange(0, int(np.ceil(r)) * 10 + 1)
    elif r < 1000:
        x = np.arange(0, int(np.ceil(r)) * 3 + 1)
    else:
        x = np.arange(0, int(np.ceil(r)) * 2 + 1)
    rv = poisson.logpmf(x, mu=r)
    mask = rv > log_eps
    return rv[mask], x[mask]


def etest(k1, k2, n1=1, n2=1, d=0, log_eps=-500):
    """
    E-test: contraste exacto de igualdad de tasas Poisson.
    Contrasta H0: k1/n1 = k2/n2 + d

    Parámetros
    ----------
    k1, k2 : int/float — conteos observados
    n1, n2 : float — denominadores de exposición (ver etest_exposicion()
             para selección criminológicamente correcta del denominador)
    d      : float — diferencia bajo H0 (normalmente 0)

    Retorna: float — p-valor bilateral

    Nota
    ----
    La superficie rara vez es el mejor denominador de exposición.
    Ver etest_exposicion() y denominador_recomendado() para comparaciones
    criminológicamente correctas (Boggs, 1965; Weisburd et al., 2012).
    """
    if (k1 + k2) == 0:
        return None
    if k1 < 0 or k2 < 0:
        return None

    r1, r2 = k1 / float(n1), k2 / float(n2)
    lhat = (k1 + k2) / (float(n1) + float(n2)) - (d * float(n1)) / (float(n1) + float(n2))
    if lhat <= 0:
        return 1.0 if d == 0 else None

    Tk = abs((r1 - r2 - d) / math.sqrt(lhat))
    d1 = float(n2) * lhat
    d2 = float(n1) * (lhat + d)

    log_p1, x1 = _min_pmf(d2, log_eps)
    log_p2, x2 = _min_pmf(d1, log_eps)

    exp_p1 = np.tile(log_p1, log_p2.shape[0])[1:]
    exp_p2 = np.repeat(log_p2, log_p1.shape[0])[1:]
    x1t = np.tile(x1, log_p2.shape[0])[1:]
    x2t = np.repeat(x2, log_p1.shape[0])[1:]

    rp = np.sqrt((x1t + x2t) / (float(n1) + float(n2)))
    Tx = np.abs((x1t / float(n1)) - (x2t / float(n2)) - d) / rp
    gt = Tx >= Tk

    log_probs = exp_p1[gt] + exp_p2[gt]
    if log_probs.shape[0] == 0:
        return 0.0
    return math.exp(logsumexp(log_probs))


# ---------------------------------------------------------------------------
# Denominadores de exposición criminológicamente correctos
# FIX: observación Policía de Santa Fe (2026)
# ---------------------------------------------------------------------------

# Denominador recomendado por tipo de delito (Boggs, 1965; Weisburd et al., 2012)
DENOMINADORES_RECOMENDADOS = {
    "robo_via_publica":    ("flujo_peatonal",          "Flujo peatonal diario estimado"),
    "robo_automotor":      ("vehiculos_registrados",   "Vehículos registrados o estacionados"),
    "hurto_comercio":      ("comercios",               "Número de locales comerciales"),
    "robo_domicilio":      ("hogares",                 "Número de hogares/viviendas"),
    "lesiones":            ("poblacion",               "Población residente"),
    "violencia_familiar":  ("hogares",                 "Número de hogares"),
    "daño":                ("poblacion",               "Población residente"),
    "amenazas":            ("poblacion",               "Población residente"),
    "generico":            ("poblacion",               "Población residente (por defecto)"),
}

_DESC_DENOMINADOR = {
    "poblacion":            "habitante",
    "hogares":              "hogar",
    "comercios":            "local comercial",
    "flujo_peatonal":       "persona/día",
    "vehiculos_registrados":"vehículo registrado",
    "longitud_vial_km":     "km de calle",
    "superficie_km2":       "km²",
}


def denominador_recomendado(tipo_delito: str) -> tuple:
    """
    Retorna (clave, descripción) del denominador criminológicamente correcto
    para el tipo de delito especificado.

    Ejemplos
    --------
    denominador_recomendado("robo_via_publica")
    # → ("flujo_peatonal", "Flujo peatonal diario estimado")

    denominador_recomendado("hurto_comercio")
    # → ("comercios", "Número de locales comerciales")
    """
    clave, desc = DENOMINADORES_RECOMENDADOS.get(
        tipo_delito.lower().replace(" ", "_"),
        DENOMINADORES_RECOMENDADOS["generico"]
    )
    print(f"[E-TEST] Denominador recomendado para '{tipo_delito}': {clave} — {desc}")
    return clave, desc


def etest_exposicion(k1: float, k2: float,
                     n1: float, n2: float,
                     tipo_denominador: str = "poblacion",
                     tipo_delito: str = None,
                     alpha: float = 0.05,
                     nombre_zona1: str = "Zona 1",
                     nombre_zona2: str = "Zona 2") -> dict:
    """
    E-test con denominador de exposición criminológicamente correcto.

    FIX aplicado (observación Policía de Santa Fe, 2026):
    La superficie rara vez es el mejor denominador de exposición porque el
    delito ocurre donde hay personas, bienes y oportunidades — no donde
    hay suelo. Esta función formaliza la elección correcta del denominador
    según el tipo de delito y advierte cuando la elección puede ser
    criminológicamente inadecuada.

    Parámetros
    ----------
    k1, k2           : conteos de delitos en zona 1 y zona 2
    n1, n2           : valores del denominador de exposición en cada zona
    tipo_denominador : qué representan n1/n2:
                       'poblacion'           → habitantes
                       'hogares'             → viviendas
                       'comercios'           → locales comerciales
                       'flujo_peatonal'      → personas/día estimadas
                       'vehiculos_registrados'
                       'longitud_vial_km'    → km de calles
                       'superficie_km2'      → solo si no hay mejor opción
    tipo_delito      : str opcional — muestra advertencia si el denominador
                       elegido no es el recomendado para este tipo
    alpha            : nivel de significancia
    nombre_zona1/2   : etiquetas para el reporte

    Retorna
    -------
    dict con: p_valor, tasa1, tasa2, significativo, denominador_usado,
              denominador_recomendado, interpretacion, advertencia (si aplica)

    Ejemplos
    --------
    # Robos en vía pública — usar flujo peatonal
    etest_exposicion(15, 4, n1=12000, n2=3000,
                     tipo_denominador="flujo_peatonal",
                     tipo_delito="robo_via_publica",
                     nombre_zona1="Comisaría 1", nombre_zona2="Comisaría 2")

    # Hurtos en comercios — usar cantidad de locales
    etest_exposicion(8, 2, n1=150, n2=40,
                     tipo_denominador="comercios",
                     tipo_delito="hurto_comercio")

    # Robos domiciliarios — usar hogares
    etest_exposicion(5, 3, n1=800, n2=400,
                     tipo_denominador="hogares",
                     tipo_delito="robo_domicilio")

    Referencias
    -----------
    Boggs, S. L. (1965). Urban crime patterns. American Sociological Review.
    Weisburd, D. et al. (2012). The criminology of place. Oxford Univ. Press.
    Ratcliffe, J. H. (2010). Crime mapping. SAGE Publications.
    """
    p = etest(k1, k2, n1=n1, n2=n2)
    tasa1 = k1 / n1 if n1 > 0 else float("inf")
    tasa2 = k2 / n2 if n2 > 0 else float("inf")

    rec_clave, rec_desc = DENOMINADORES_RECOMENDADOS.get(
        (tipo_delito or "generico").lower().replace(" ", "_"),
        DENOMINADORES_RECOMENDADOS["generico"]
    )

    advertencia = None
    if tipo_denominador == "superficie_km2":
        advertencia = (
            "ATENCIÓN: la superficie es el denominador menos adecuado "
            "criminológicamente. El delito ocurre donde hay personas y "
            "objetivos, no donde hay suelo. Usar solo si no se dispone "
            "de ningún otro indicador de exposición."
        )
    elif tipo_delito and tipo_denominador != rec_clave:
        advertencia = (
            f"Para '{tipo_delito}' el denominador recomendado es "
            f"'{rec_clave}' ({rec_desc}). '{tipo_denominador}' puede "
            f"producir comparaciones engañosas si las zonas difieren en "
            f"su {rec_clave}."
        )

    desc = _DESC_DENOMINADOR.get(tipo_denominador, tipo_denominador)
    sig = p is not None and p < alpha
    mayor = nombre_zona1 if tasa1 > tasa2 else nombre_zona2

    interp_lineas = [
        f"{nombre_zona1}: {tasa1:.4f} delitos/{desc}",
        f"{nombre_zona2}: {tasa2:.4f} delitos/{desc}",
        f"p-valor: {p:.4f}" if p is not None else "p-valor: N/D",
    ]
    if sig:
        interp_lineas.append(
            f"Diferencia significativa al {int((1-alpha)*100)}%: "
            f"{mayor} tiene mayor tasa."
        )
    else:
        interp_lineas.append(
            f"No hay diferencia significativa al {int((1-alpha)*100)}%."
        )

    resultado = {
        "p_valor":                  p,
        "tasa_zona1":               round(tasa1, 6),
        "tasa_zona2":               round(tasa2, 6),
        "significativo":            sig,
        "denominador_usado":        tipo_denominador,
        "denominador_recomendado":  rec_clave,
        "descripcion_recomendado":  rec_desc,
        "interpretacion":           "\n".join(interp_lineas),
    }
    if advertencia:
        resultado["advertencia"] = advertencia
    return resultado


def _Fns(mu, n, s):
    if n < s:
        return 0
    return poisson.cdf(n - s, mu)


def _fns(mu, n, s):
    if n < s:
        return 0
    return poisson.pmf(n - s, mu)


def _p2(mu, n):
    Fn2 = _Fns(mu, n, 1) ** 2
    p1 = (n - 1) * poisson.pmf(n, mu) * _fns(mu, n, 2)
    p2_val = (n - 1 - mu) * poisson.pmf(n, mu)
    Fn3 = _Fns(mu, n, 3)
    return Fn2 - p1 - p2_val * Fn3


def _p3(mu, n):
    Fn3 = _Fns(mu, n, 1) ** 3
    a11 = 2 * poisson.pmf(n, mu) * _Fns(mu, n, 1)
    a12 = (n - 1) * _Fns(mu, n, 2) - mu * _Fns(mu, n, 3)
    A1 = a11 * a12
    a21 = 0.5 * poisson.pmf(n, mu) ** 2
    a22 = (n - 1) * (n - 2) * _Fns(mu, n, 3) - 2 * (n - 2) * mu * _Fns(mu, n, 4)
    a23 = mu ** 2 * _Fns(mu, n, 5)
    A2 = a21 * (a22 + a23)
    A3 = sum(_fns(mu, 2 * n, i) * _Fns(mu, i, 1) ** 2 for i in range(1, n))
    A4 = sum(_fns(mu, 2 * n, i) * poisson.pmf(i, mu) *
             ((i - 1) * _Fns(mu, i, 2) - mu * _Fns(mu, i, 3))
             for i in range(1, n - 1))
    return Fn3 - A1 + A2 + A3 - A4


def scan_temporal(L, k, mu, n):
    """
    Estadístico de scan de Naus: probabilidad de observar n o más eventos
    en una ventana móvil de k períodos, dentro de un total de L períodos.

    Útil para detectar "rachas" de delitos en cualquier ventana temporal,
    sin necesidad de fijar a priori la semana o el mes a analizar.

    Parámetros
    ----------
    L  : int   — número total de períodos (ej. 52 semanas en un año)
    k  : int   — tamaño de la ventana de scan (ej. 4 semanas)
    mu : float — tasa esperada por período bajo H0
    n  : int   — conteo observado en la ventana más cargada

    Retorna
    -------
    float: probabilidad (p-valor aproximado)

    Ejemplo
    -------
    # Media histórica = 2 robos/semana. En las últimas 4 semanas = 14 robos.
    # ¿Qué tan anómalo es esto en un año de monitoreo (52 semanas)?
    scan_temporal(L=52, k=4, mu=2*4, n=14)
    """
    pn2 = _p2(mu, n)
    pn3 = _p3(mu, n)
    if pn2 <= 0:
        return 0.0
    pnr = pn3 / pn2
    res = pn2 * (pnr ** (L - k))
    return 1 - res
