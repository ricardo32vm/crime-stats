"""
Módulo WDD — Weighted Displacement Difference
Adaptado de crimepy (Andrew Wheeler) para evaluación de intervenciones
policiales en la Provincia de Córdoba.

Permite evaluar si una operación, dispositivo o política redujo el delito,
controlando por posible desplazamiento geográfico a zonas linderas.

Referencias
-----------
Wheeler & Ratcliffe (2018). Crime Science, 7(1), 11.
"""

import math
import numpy as np
import pandas as pd
from collections import namedtuple
from scipy.stats import poisson, norm
from scipy.special import logsumexp


# --- Estructuras de resultado ---

ResultadoWDD = namedtuple('ResultadoWDD', [
    'Est_Local', 'SE_Local',
    'Est_Desplazamiento', 'SE_Desplazamiento',
    'Est_Total', 'SE_Total',
    'Z', 'IC_Inferior', 'IC_Superior'
])

ResultadoWDDDanio = namedtuple('ResultadoWDDDanio', [
    'Est_Danio', 'SE_Danio', 'Z', 'IC_Inferior', 'IC_Superior'
])


def wdd(control, tratado, control_desp=(0, 0), tratado_desp=(0, 0),
        pesos_tiempo=(1, 1), pesos_area=(1, 1, 1, 1),
        alpha=0.1, silencioso=True):
    """
    Test WDD: Diferencia en Diferencias Ponderada.

    Compara la variación de delitos en una zona tratada versus una zona control,
    antes y después de una intervención policial.

    Parámetros
    ----------
    control      : tuple (antes, después)  — conteos zona control
    tratado      : tuple (antes, después)  — conteos zona intervenida
    control_desp : tuple (antes, después)  — conteos zona buffer control (desplazamiento)
    tratado_desp : tuple (antes, después)  — conteos zona buffer tratada
    pesos_tiempo : tuple (antes, después)  — pesos por período (ej. duración en días)
    pesos_area   : tuple (4,) — pesos por área (ej. superficie en km²)
    alpha        : float — nivel de significancia (0.1 = IC 90%)
    silencioso   : bool  — si False, imprime resultado en consola

    Retorna
    -------
    ResultadoWDD (namedtuple)

    Ejemplo
    -------
    # Robos en zona intervenida vs zona control
    # Período pre: 90 días, período post: 90 días
    res = wdd(
        control=(45, 42),
        tratado=(38, 22),
        pesos_tiempo=(90, 90)
    )
    # Est_Total negativo = reducción, Z < -1.64 = significativo al 90%
    """
    # Pesos combinados
    w_cp = pesos_tiempo[0] * pesos_area[0]
    w_ca = pesos_tiempo[1] * pesos_area[0]
    w_tp = pesos_tiempo[0] * pesos_area[1]
    w_ta = pesos_tiempo[1] * pesos_area[1]
    w_dcp = pesos_tiempo[0] * pesos_area[2]
    w_dca = pesos_tiempo[1] * pesos_area[2]
    w_dtp = pesos_tiempo[0] * pesos_area[3]
    w_dta = pesos_tiempo[1] * pesos_area[3]

    # Estimación local
    est_local = (tratado[1] / w_ta - tratado[0] / w_tp) - \
                (control[1] / w_ca - control[0] / w_cp)
    var_local = (tratado[1] * (1 / w_ta) ** 2 + tratado[0] * (1 / w_tp) ** 2 +
                 control[1] * (1 / w_ca) ** 2 + control[0] / (w_cp) ** 2)

    # Estimación desplazamiento
    est_desp = (tratado_desp[1] / w_dta - tratado_desp[0] / w_dtp) - \
               (control_desp[1] / w_dca - control_desp[0] / w_dcp)
    var_desp = (tratado_desp[1] * (1 / w_dta) ** 2 + tratado_desp[0] * (1 / w_dtp) ** 2 +
                control_desp[1] * (1 / w_dca) ** 2 + control_desp[0] * (1 / w_dcp) ** 2)

    est_total = est_local + est_desp
    var_total = var_local + var_desp

    nivel = norm.ppf(1 - alpha / 2)
    z = est_total / math.sqrt(var_total)
    ic_inf = est_total - nivel * math.sqrt(var_total)
    ic_sup = est_total + nivel * math.sqrt(var_total)

    if not silencioso:
        print(f"\n  === Resultado WDD ===")
        print(f"  Efecto local:         {est_local:.2f} (SE: {math.sqrt(var_local):.2f})")
        print(f"  Desplazamiento:       {est_desp:.2f} (SE: {math.sqrt(var_desp):.2f})")
        print(f"  Efecto total:         {est_total:.2f} (SE: {math.sqrt(var_total):.2f})")
        print(f"  Z:                    {z:.3f}")
        print(f"  IC {100*(1-alpha):.0f}%:  [{ic_inf:.2f}, {ic_sup:.2f}]\n")

    return ResultadoWDD(
        Est_Local=round(est_local, 4),
        SE_Local=round(math.sqrt(var_local), 4),
        Est_Desplazamiento=round(est_desp, 4),
        SE_Desplazamiento=round(math.sqrt(var_desp), 4),
        Est_Total=round(est_total, 4),
        SE_Total=round(math.sqrt(var_total), 4),
        Z=round(z, 4),
        IC_Inferior=round(ic_inf, 4),
        IC_Superior=round(ic_sup, 4)
    )


def wdd_danio(estimaciones, errores_std, pesos, alpha=0.1, silencioso=True):
    """
    WDD ponderado por daño: combina resultados de múltiples tipos de delito
    usando pesos de severidad.

    Parámetros
    ----------
    estimaciones : array-like — Est_Total de cada tipo de delito
    errores_std  : array-like — SE_Total de cada tipo de delito
    pesos        : array-like — peso de gravedad (ej. homicidio=10, robo=3, hurto=1)
    alpha        : float
    silencioso   : bool

    Ejemplo
    -------
    import pandas as pd
    resultados = pd.DataFrame({
        'tipo': ['homicidio', 'robo', 'hurto'],
        'est': [-2.1, -5.3, -8.0],
        'se':  [1.2,  2.1,  3.0],
        'peso': [10, 3, 1]
    })
    res = wdd_danio(resultados['est'], resultados['se'], resultados['peso'])
    """
    est = np.asarray(estimaciones, dtype=float)
    se = np.asarray(errores_std, dtype=float)
    w = np.asarray(pesos, dtype=float)

    est_danio = np.sum(est * w)
    var_danio = np.sum((se ** 2) * (w ** 2))
    se_danio = math.sqrt(var_danio)

    nivel = norm.ppf(1 - alpha / 2)
    z = est_danio / se_danio
    ic_inf = est_danio - nivel * se_danio
    ic_sup = est_danio + nivel * se_danio

    if not silencioso:
        print(f"\n  === WDD Ponderado por Daño ===")
        print(f"  Estimación total:  {est_danio:.2f} (SE: {se_danio:.2f})")
        print(f"  Z:                 {z:.3f}")
        print(f"  IC {100*(1-alpha):.0f}%: [{ic_inf:.2f}, {ic_sup:.2f}]\n")

    return ResultadoWDDDanio(
        Est_Danio=round(est_danio, 4),
        SE_Danio=round(se_danio, 4),
        Z=round(z, 4),
        IC_Inferior=round(ic_inf, 4),
        IC_Superior=round(ic_sup, 4)
    )


def wdd_acumulado(df, col_tratado, col_control, alpha=0.1):
    """
    WDD acumulado en el tiempo: permite ver la evolución período a período.

    Útil para visualizar si la reducción se mantiene o revierte en el tiempo.

    Parámetros
    ----------
    df           : pd.DataFrame con una fila por período (semana, mes, etc.)
    col_tratado  : str — columna con conteos zona tratada
    col_control  : str — columna con conteos zona control
    alpha        : float

    Retorna
    -------
    pd.DataFrame con estimaciones acumuladas, IC y tasa de cambio porcentual.
    """
    resultado = df[[col_tratado, col_control]].copy()

    resultado['AcumTratado'] = resultado[col_tratado].cumsum()
    resultado['AcumControl'] = resultado[col_control].cumsum()
    resultado['DifAcum'] = resultado['AcumTratado'] - resultado['AcumControl']
    resultado['SE'] = np.sqrt(resultado['AcumTratado'] + resultado['AcumControl'])

    z = norm.ppf(1 - alpha / 2)
    resultado['IC_Inf'] = resultado['DifAcum'] - z * resultado['SE']
    resultado['IC_Sup'] = resultado['DifAcum'] + z * resultado['SE']

    # Normalizado por unidad de tiempo
    n = np.arange(1, len(resultado) + 1)
    resultado['DifNorm'] = resultado['DifAcum'] / n
    resultado['SE_Norm'] = np.sqrt((resultado['AcumTratado'] + resultado['AcumControl'])) / n
    resultado['IC_Inf_Norm'] = resultado['DifNorm'] - z * resultado['SE_Norm']
    resultado['IC_Sup_Norm'] = resultado['DifNorm'] + z * resultado['SE_Norm']

    # IRR (Incidence Rate Ratio) → cambio porcentual
    resultado['LogIRR'] = np.log(resultado['AcumTratado'] / resultado['AcumControl'].clip(1))
    resultado['SE_LogIRR'] = np.sqrt(1 / resultado['AcumTratado'].clip(1) +
                                     1 / resultado['AcumControl'].clip(1))
    resultado['IRR'] = np.exp(resultado['LogIRR'])
    resultado['CambioPct'] = (1 - resultado['IRR']) * 100
    resultado['IC_Inf_Pct'] = (1 - np.exp(resultado['LogIRR'] + z * resultado['SE_LogIRR'])) * 100
    resultado['IC_Sup_Pct'] = (1 - np.exp(resultado['LogIRR'] - z * resultado['SE_LogIRR'])) * 100

    return resultado


def interpretar_wdd(resultado, alpha=0.1):
    """
    Genera un texto de interpretación automática del resultado WDD.

    Retorna str con la interpretación en español.
    """
    z_critico = norm.ppf(1 - alpha / 2)
    dir_efecto = "reducción" if resultado.Est_Total < 0 else "aumento"
    signif = abs(resultado.Z) >= z_critico

    texto = (
        f"La intervención se asocia con una {dir_efecto} estimada de "
        f"{abs(resultado.Est_Total):.1f} delitos (Z = {resultado.Z:.2f}). "
    )
    if signif:
        texto += (
            f"El efecto es estadísticamente significativo al {int((1-alpha)*100)}% "
            f"(IC: [{resultado.IC_Inferior:.1f}, {resultado.IC_Superior:.1f}]). "
        )
        if resultado.Est_Desplazamiento != 0:
            dir_desp = "positivo" if resultado.Est_Desplazamiento > 0 else "negativo"
            texto += f"Se detecta desplazamiento {dir_desp} hacia zonas adyacentes."
    else:
        texto += (
            f"El efecto NO es estadísticamente significativo al {int((1-alpha)*100)}% "
            f"(IC: [{resultado.IC_Inferior:.1f}, {resultado.IC_Superior:.1f}])."
        )
    return texto
