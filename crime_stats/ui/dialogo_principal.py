"""
Diálogo principal del plugin Crime Stats CBA.
Contiene pestañas para cada módulo estadístico.
"""

import traceback
import pandas as pd
import numpy as np

from qgis.PyQt.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QTabWidget, QWidget,
    QLabel, QComboBox, QPushButton, QSpinBox, QDoubleSpinBox,
    QGroupBox, QFormLayout, QTextEdit, QTableWidget, QTableWidgetItem,
    QSplitter, QMessageBox, QCheckBox, QFileDialog, QSizePolicy,
    QHeaderView
)
from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtGui import QFont
from qgis.core import QgsProject, QgsVectorLayer

from ..core import (
    agregar_dia_hora, agregar_hora,
    wdd, wdd_acumulado, interpretar_wdd,
    sppt, resumen_sppt,
    ytd_stats, datos_semanales,
    etest, etest_exposicion, denominador_recomendado, DENOMINADORES_RECOMENDADOS,
    scan_temporal,
    test_exacto_dia_semana, resumen_por_dia, tabla_hora_dia,
)


def _capa_a_dataframe(capa):
    """Convierte una QgsVectorLayer a pandas DataFrame."""
    campos = [f.name() for f in capa.fields()]
    filas = []
    for feat in capa.getFeatures():
        fila = {campo: feat[campo] for campo in campos}
        filas.append(fila)
    return pd.DataFrame(filas)


def _cols_datetime(df):
    """Detecta columnas que podrían ser fechas/horas."""
    candidatas = []
    for col in df.columns:
        if df[col].dtype == object:
            muestra = df[col].dropna().head(5)
            for val in muestra:
                try:
                    pd.to_datetime(str(val))
                    candidatas.append(col)
                    break
                except Exception:
                    pass
        elif 'datetime' in str(df[col].dtype):
            candidatas.append(col)
    return candidatas


class DialogoPrincipal(QDialog):
    """Ventana principal con pestañas por módulo."""

    def __init__(self, iface, parent=None):
        super().__init__(parent)
        self.iface = iface
        self.setWindowTitle("Crime Stats CBA — Análisis Estadístico de Delitos")
        self.setMinimumSize(820, 620)
        self._construir_ui()

    # ------------------------------------------------------------------
    # Construcción de la interfaz
    # ------------------------------------------------------------------

    def _construir_ui(self):
        layout_principal = QVBoxLayout(self)

        # Encabezado
        lbl_titulo = QLabel("Crime Stats CBA — UNVM / Licenciatura en Seguridad")
        fuente = QFont()
        fuente.setBold(True)
        fuente.setPointSize(10)
        lbl_titulo.setFont(fuente)
        lbl_titulo.setAlignment(Qt.AlignCenter)
        layout_principal.addWidget(lbl_titulo)

        # Selector de capa (global)
        grp_capa = QGroupBox("Capa de datos")
        form_capa = QFormLayout()
        self.combo_capa = QComboBox()
        self.combo_capa.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        btn_cargar = QPushButton("Cargar campos")
        btn_cargar.clicked.connect(self._cargar_capa)
        fila_capa = QHBoxLayout()
        fila_capa.addWidget(self.combo_capa)
        fila_capa.addWidget(btn_cargar)
        form_capa.addRow("Capa vectorial:", fila_capa)
        grp_capa.setLayout(form_capa)
        layout_principal.addWidget(grp_capa)

        # Pestañas
        self.tabs = QTabWidget()
        self.tabs.addTab(self._tab_aoristic(), "🕐 Análisis Aorístico")
        self.tabs.addTab(self._tab_wdd(), "📊 Test WDD")
        self.tabs.addTab(self._tab_sppt(), "🗺 SPPT")
        self.tabs.addTab(self._tab_ytd(), "📅 Series Temporales")
        self.tabs.addTab(self._tab_dia(), "📆 Estadística por Día")
        layout_principal.addWidget(self.tabs)

        # Botonera inferior
        btn_cerrar = QPushButton("Cerrar")
        btn_cerrar.clicked.connect(self.close)
        layout_principal.addWidget(btn_cerrar, alignment=Qt.AlignRight)

        self._poblar_capas()

    # ------------------------------------------------------------------
    # Pestaña 1: Análisis Aorístico
    # ------------------------------------------------------------------

    def _tab_aoristic(self):
        w = QWidget()
        layout = QVBoxLayout(w)

        grp = QGroupBox("Parámetros")
        form = QFormLayout()
        self.aor_combo_inicio = QComboBox()
        self.aor_combo_fin = QComboBox()
        self.aor_combo_grupo = QComboBox()
        self.aor_combo_grupo.addItem("(ninguno)")
        form.addRow("Campo inicio del hecho:", self.aor_combo_inicio)
        form.addRow("Campo fin del hecho:", self.aor_combo_fin)
        form.addRow("Agrupar por (opcional):", self.aor_combo_grupo)
        grp.setLayout(form)
        layout.addWidget(grp)

        btn = QPushButton("Calcular distribución aorística")
        btn.clicked.connect(self._ejecutar_aoristic)
        layout.addWidget(btn)

        self.aor_resultado = QTextEdit()
        self.aor_resultado.setReadOnly(True)
        self.aor_resultado.setPlaceholderText(
            "El resultado mostrará la distribución de probabilidad por hora y día de semana...\n\n"
            "Útil cuando el horario exacto del delito es desconocido (solo se sabe que ocurrió "
            "entre la hora A y la hora B)."
        )
        layout.addWidget(self.aor_resultado)
        return w

    # ------------------------------------------------------------------
    # Pestaña 2: Test WDD
    # ------------------------------------------------------------------

    def _tab_wdd(self):
        w = QWidget()
        layout = QVBoxLayout(w)

        lbl_desc = QLabel(
            "Evalúa si una intervención policial redujo el delito, comparando zona tratada "
            "vs. zona control antes y después de la operación."
        )
        lbl_desc.setWordWrap(True)
        layout.addWidget(lbl_desc)

        grp = QGroupBox("Conteos de delitos")
        form = QFormLayout()

        def spin():
            s = QSpinBox()
            s.setRange(0, 99999)
            return s

        self.wdd_cp = spin(); self.wdd_ca = spin()
        self.wdd_tp = spin(); self.wdd_ta = spin()
        self.wdd_dcp = spin(); self.wdd_dca = spin()
        self.wdd_dtp = spin(); self.wdd_dta = spin()

        form.addRow("Control — ANTES:", self.wdd_cp)
        form.addRow("Control — DESPUÉS:", self.wdd_ca)
        form.addRow("Tratado — ANTES:", self.wdd_tp)
        form.addRow("Tratado — DESPUÉS:", self.wdd_ta)
        form.addRow("Buffer control — ANTES:", self.wdd_dcp)
        form.addRow("Buffer control — DESPUÉS:", self.wdd_dca)
        form.addRow("Buffer tratado — ANTES:", self.wdd_dtp)
        form.addRow("Buffer tratado — DESPUÉS:", self.wdd_dta)

        self.wdd_alpha = QDoubleSpinBox()
        self.wdd_alpha.setRange(0.01, 0.20)
        self.wdd_alpha.setSingleStep(0.05)
        self.wdd_alpha.setValue(0.10)
        form.addRow("Nivel α:", self.wdd_alpha)
        grp.setLayout(form)
        layout.addWidget(grp)

        btn = QPushButton("Calcular WDD")
        btn.clicked.connect(self._ejecutar_wdd)
        layout.addWidget(btn)

        self.wdd_resultado = QTextEdit()
        self.wdd_resultado.setReadOnly(True)
        layout.addWidget(self.wdd_resultado)
        return w

    # ------------------------------------------------------------------
    # Pestaña 3: SPPT
    # ------------------------------------------------------------------

    def _tab_sppt(self):
        w = QWidget()
        layout = QVBoxLayout(w)

        lbl = QLabel(
            "Compara la distribución espacial del delito entre dos períodos. "
            "Cada fila de la capa debe representar una unidad de área "
            "(barrio, comisaría, cuadrícula, etc.)."
        )
        lbl.setWordWrap(True)
        layout.addWidget(lbl)

        grp = QGroupBox("Columnas de conteo")
        form = QFormLayout()
        self.sppt_col1 = QComboBox()
        self.sppt_col2 = QComboBox()
        self.sppt_alpha = QDoubleSpinBox()
        self.sppt_alpha.setRange(0.01, 0.20)
        self.sppt_alpha.setValue(0.05)
        form.addRow("Período 1 (base):", self.sppt_col1)
        form.addRow("Período 2 (comparar):", self.sppt_col2)
        form.addRow("Nivel α (FDR):", self.sppt_alpha)
        grp.setLayout(form)
        layout.addWidget(grp)

        btn = QPushButton("Calcular SPPT")
        btn.clicked.connect(self._ejecutar_sppt)
        layout.addWidget(btn)

        self.sppt_resultado = QTextEdit()
        self.sppt_resultado.setReadOnly(True)
        layout.addWidget(self.sppt_resultado)
        return w

    # ------------------------------------------------------------------
    # Pestaña 4: Series Temporales
    # ------------------------------------------------------------------

    def _tab_ytd(self):
        w = QWidget()
        layout = QVBoxLayout(w)

        tabs_interno = QTabWidget()

        # Sub-pestaña YTD
        w_ytd = QWidget()
        ly = QVBoxLayout(w_ytd)
        grp_ytd = QGroupBox("YTD — Año a la Fecha")
        form = QFormLayout()
        self.ytd_col_fecha = QComboBox()
        self.ytd_col_grupo = QComboBox()
        self.ytd_anios = QSpinBox()
        self.ytd_anios.setRange(1, 5)
        self.ytd_anios.setValue(2)
        form.addRow("Campo fecha:", self.ytd_col_fecha)
        form.addRow("Agrupar por:", self.ytd_col_grupo)
        form.addRow("Años previos:", self.ytd_anios)
        grp_ytd.setLayout(form)
        ly.addWidget(grp_ytd)
        btn_ytd = QPushButton("Calcular YTD")
        btn_ytd.clicked.connect(self._ejecutar_ytd)
        ly.addWidget(btn_ytd)
        self.ytd_resultado = QTextEdit()
        self.ytd_resultado.setReadOnly(True)
        ly.addWidget(self.ytd_resultado)
        tabs_interno.addTab(w_ytd, "YTD")

        # Sub-pestaña E-test
        w_etest = QWidget()
        le = QVBoxLayout(w_etest)
        grp_e = QGroupBox("E-test: comparación de tasas Poisson")
        fe = QFormLayout()
        self.et_k1 = QSpinBox(); self.et_k1.setRange(0, 99999)
        self.et_k2 = QSpinBox(); self.et_k2.setRange(0, 99999)
        self.et_n1 = QDoubleSpinBox(); self.et_n1.setRange(0.001, 9999999); self.et_n1.setValue(1)
        self.et_n2 = QDoubleSpinBox(); self.et_n2.setRange(0.001, 9999999); self.et_n2.setValue(1)
        self.et_combo_denominador = QComboBox()
        self.et_combo_denominador.addItems([
            "poblacion", "hogares", "comercios",
            "flujo_peatonal", "vehiculos_registrados",
            "longitud_vial_km", "superficie_km2",
        ])
        self.et_combo_delito = QComboBox()
        self.et_combo_delito.addItems([
            "(ninguno)", "robo_via_publica", "robo_automotor",
            "hurto_comercio", "robo_domicilio", "lesiones",
            "violencia_familiar", "daño", "amenazas",
        ])
        fe.addRow("Conteo zona/período 1 (k1):", self.et_k1)
        fe.addRow("Denominador 1:", self.et_n1)
        fe.addRow("Conteo zona/período 2 (k2):", self.et_k2)
        fe.addRow("Denominador 2:", self.et_n2)
        fe.addRow("Tipo de denominador:", self.et_combo_denominador)
        fe.addRow("Tipo de delito (para validar denominador):", self.et_combo_delito)
        grp_e.setLayout(fe)
        le.addWidget(grp_e)
        btn_e = QPushButton("Calcular E-test")
        btn_e.clicked.connect(self._ejecutar_etest)
        le.addWidget(btn_e)
        self.etest_resultado = QTextEdit()
        self.etest_resultado.setReadOnly(True)
        le.addWidget(self.etest_resultado)
        tabs_interno.addTab(w_etest, "E-test")

        # Sub-pestaña Scan temporal
        w_scan = QWidget()
        ls = QVBoxLayout(w_scan)
        grp_s = QGroupBox("Estadístico de Scan Temporal (Naus)")
        fs = QFormLayout()
        self.scan_L = QSpinBox(); self.scan_L.setRange(2, 9999); self.scan_L.setValue(52)
        self.scan_k = QSpinBox(); self.scan_k.setRange(1, 999); self.scan_k.setValue(4)
        self.scan_mu = QDoubleSpinBox(); self.scan_mu.setRange(0.001, 9999); self.scan_mu.setValue(2.0)
        self.scan_n = QSpinBox(); self.scan_n.setRange(1, 9999); self.scan_n.setValue(10)
        fs.addRow("Períodos totales (L):", self.scan_L)
        fs.addRow("Ventana de scan (k):", self.scan_k)
        fs.addRow("Tasa esperada por período (μ):", self.scan_mu)
        fs.addRow("Conteo observado en la ventana (n):", self.scan_n)
        grp_s.setLayout(fs)
        ls.addWidget(grp_s)
        btn_s = QPushButton("Calcular p-valor Scan")
        btn_s.clicked.connect(self._ejecutar_scan)
        ls.addWidget(btn_s)
        self.scan_resultado = QTextEdit()
        self.scan_resultado.setReadOnly(True)
        ls.addWidget(self.scan_resultado)
        tabs_interno.addTab(w_scan, "Scan Temporal")

        layout.addWidget(tabs_interno)
        return w

    # ------------------------------------------------------------------
    # Pestaña 5: Estadística por día
    # ------------------------------------------------------------------

    def _tab_dia(self):
        w = QWidget()
        layout = QVBoxLayout(w)

        grp = QGroupBox("Configuración")
        form = QFormLayout()
        self.dia_col_fecha = QComboBox()
        self.dia_col_tipo = QComboBox()
        self.dia_col_tipo.addItem("(ninguno)")
        self.dia_alpha = QDoubleSpinBox()
        self.dia_alpha.setRange(0.01, 0.20)
        self.dia_alpha.setValue(0.05)
        form.addRow("Campo fecha/hora:", self.dia_col_fecha)
        form.addRow("Tipo de delito (opcional):", self.dia_col_tipo)
        form.addRow("Nivel α:", self.dia_alpha)
        grp.setLayout(form)
        layout.addWidget(grp)

        btn = QPushButton("Calcular estadísticas por día")
        btn.clicked.connect(self._ejecutar_dia)
        layout.addWidget(btn)

        self.dia_resultado = QTextEdit()
        self.dia_resultado.setReadOnly(True)
        layout.addWidget(self.dia_resultado)
        return w

    # ------------------------------------------------------------------
    # Helpers: poblar combos
    # ------------------------------------------------------------------

    def _poblar_capas(self):
        self.combo_capa.clear()
        for nombre, capa in QgsProject.instance().mapLayers().items():
            if isinstance(capa, QgsVectorLayer):
                self.combo_capa.addItem(capa.name(), nombre)

    def _cargar_capa(self):
        """Carga la capa seleccionada y puebla todos los combos de campos."""
        capa_id = self.combo_capa.currentData()
        if not capa_id:
            return
        capa = QgsProject.instance().mapLayer(capa_id)
        if not capa:
            return

        try:
            self._df = _capa_a_dataframe(capa)
            campos = list(self._df.columns)
            campos_datetime = _cols_datetime(self._df)

            # Intentar convertir columnas detectadas como datetime
            for col in campos_datetime:
                try:
                    self._df[col] = pd.to_datetime(self._df[col])
                except Exception:
                    pass

            # Poblar todos los combos
            for combo in [self.aor_combo_inicio, self.aor_combo_fin,
                           self.ytd_col_fecha, self.dia_col_fecha]:
                combo.clear()
                combo.addItems(campos_datetime if campos_datetime else campos)

            for combo in [self.aor_combo_grupo, self.ytd_col_grupo,
                           self.dia_col_tipo]:
                combo.clear()
                combo.addItem("(ninguno)")
                combo.addItems(campos)

            for combo in [self.sppt_col1, self.sppt_col2]:
                combo.clear()
                campos_num = [c for c in campos if pd.api.types.is_numeric_dtype(self._df[c])]
                combo.addItems(campos_num if campos_num else campos)

            QMessageBox.information(
                self, "Capa cargada",
                f"Se cargaron {len(self._df)} registros con {len(campos)} campos.\n"
                f"Columnas de fecha detectadas: {', '.join(campos_datetime) or '(ninguna automática)'}"
            )
        except Exception as e:
            QMessageBox.critical(self, "Error", f"No se pudo cargar la capa:\n{e}")

    def _df_disponible(self):
        if not hasattr(self, '_df') or self._df is None:
            QMessageBox.warning(self, "Sin datos", "Primero cargá una capa con el botón 'Cargar campos'.")
            return False
        return True

    # ------------------------------------------------------------------
    # Ejecución de módulos
    # ------------------------------------------------------------------

    def _ejecutar_aoristic(self):
        if not self._df_disponible():
            return
        try:
            col_ini = self.aor_combo_inicio.currentText()
            col_fin = self.aor_combo_fin.currentText()
            grupo = self.aor_combo_grupo.currentText()
            grupo = None if grupo == "(ninguno)" else grupo

            res = agregar_dia_hora(self._df, col_ini, col_fin, grupo)

            # Resumen por día
            DIAS = ['Lun', 'Mar', 'Mié', 'Jue', 'Vie', 'Sáb', 'Dom']
            res['dia_nombre'] = res['dia_semana'].map({i: d for i, d in enumerate(DIAS)})
            por_dia = res.groupby('dia_nombre')['peso'].sum()
            total = por_dia.sum()

            texto = "=== ANÁLISIS AORÍSTICO ===\n\n"
            texto += f"Distribución por día de semana (total estimado = {total:.1f} delitos):\n\n"
            for dia in DIAS:
                if dia in por_dia.index:
                    pct = por_dia[dia] / total * 100
                    barra = '█' * int(pct / 2)
                    texto += f"  {dia}:  {barra:25s}  {pct:5.1f}%  ({por_dia[dia]:.1f})\n"

            texto += "\n\nTop 5 horas con mayor concentración:\n"
            por_hora = res.groupby('hora')['peso'].sum().sort_values(ascending=False).head(5)
            for hora, peso in por_hora.items():
                pct = peso / total * 100
                texto += f"  {hora:02d}:00 hs — {pct:.1f}% ({peso:.1f} eventos)\n"

            self.aor_resultado.setPlainText(texto)
        except Exception as e:
            self.aor_resultado.setPlainText(f"Error: {e}\n\n{traceback.format_exc()}")

    def _ejecutar_wdd(self):
        try:
            control = (self.wdd_cp.value(), self.wdd_ca.value())
            tratado = (self.wdd_tp.value(), self.wdd_ta.value())
            desp_c = (self.wdd_dcp.value(), self.wdd_dca.value())
            desp_t = (self.wdd_dtp.value(), self.wdd_dta.value())
            alpha = self.wdd_alpha.value()

            res = wdd(control, tratado, desp_c, desp_t, alpha=alpha, silencioso=True)
            interp = interpretar_wdd(res, alpha)

            texto = "=== TEST WDD — DIFERENCIA EN DIFERENCIAS PONDERADA ===\n\n"
            texto += f"{'Efecto local:':<30} {res.Est_Local:+.2f}  (SE: {res.SE_Local:.2f})\n"
            texto += f"{'Desplazamiento:':<30} {res.Est_Desplazamiento:+.2f}  (SE: {res.SE_Desplazamiento:.2f})\n"
            texto += f"{'Efecto TOTAL:':<30} {res.Est_Total:+.2f}  (SE: {res.SE_Total:.2f})\n"
            texto += f"{'Z:':<30} {res.Z:.4f}\n"
            texto += f"{'IC {:.0f}%:'.format((1-alpha)*100):<30} [{res.IC_Inferior:.2f},  {res.IC_Superior:.2f}]\n"
            texto += f"\n{'─'*60}\n"
            texto += f"\n{interp}\n"

            self.wdd_resultado.setPlainText(texto)
        except Exception as e:
            self.wdd_resultado.setPlainText(f"Error: {e}\n\n{traceback.format_exc()}")

    def _ejecutar_sppt(self):
        if not self._df_disponible():
            return
        try:
            c1 = self.sppt_col1.currentText()
            c2 = self.sppt_col2.currentText()
            alpha_q = self.sppt_alpha.value()

            # Convertir a numérico
            # reset_index evita "cannot reindex on an axis with duplicate labels"
            # que ocurre cuando el DataFrame fue filtrado y el índice tiene huecos/duplicados
            df_num = (
                self._df[[c1, c2]]
                .apply(pd.to_numeric, errors='coerce')
                .fillna(0)
                .astype(int)
                .reset_index(drop=True)
            )
            res = sppt(df_num, c1, c2)
            resumen = resumen_sppt(res, alpha_q)

            texto = "=== SPPT — SPATIAL POINT PATTERN TEST ===\n\n"
            texto += f"Columnas comparadas: '{c1}' (período 1) vs '{c2}' (período 2)\n\n"
            texto += f"{'Total de áreas:':<35} {resumen['total_areas']}\n"
            texto += f"{'Sin cambio significativo:':<35} {resumen['sin_cambio']}\n"
            texto += f"{'Con aumento significativo:':<35} {resumen['aumento']}\n"
            texto += f"{'Con reducción significativa:':<35} {resumen['reduccion']}\n"
            texto += f"{'Índice de similaridad S:':<35} {resumen['indice_similaridad_S']:.4f}\n"
            texto += f"\n{'─'*60}\n\n"
            texto += f"{resumen['interpretacion']}\n\n"
            texto += "Top 5 áreas con MAYOR aumento relativo:\n"
            top_aum = res.nlargest(5, 'Diferencia')[['Diferencia', 'q_valor', c1, c2]]
            for idx, fila in top_aum.iterrows():
                sig = "✓" if fila['q_valor'] < alpha_q else " "
                texto += f"  [{sig}] Área {idx}: Δ={fila['Diferencia']:+.4f}  q={fila['q_valor']:.4f}  ({c1}={int(fila[c1])}, {c2}={int(fila[c2])})\n"

            self.sppt_resultado.setPlainText(texto)
        except Exception as e:
            self.sppt_resultado.setPlainText(f"Error: {e}\n\n{traceback.format_exc()}")

    def _ejecutar_ytd(self):
        if not self._df_disponible():
            return
        try:
            col_fecha = self.ytd_col_fecha.currentText()
            col_grupo = self.ytd_col_grupo.currentText()
            anios = self.ytd_anios.value()

            # '(ninguno)' es el placeholder del combo cuando el usuario no elige grupo;
            # ytd_stats espera None o una columna real — nunca el texto del placeholder
            if col_grupo in ('(ninguno)', '', None):
                col_grupo = None

            self._df[col_fecha] = pd.to_datetime(self._df[col_fecha], errors='coerce')
            tabla, fecha_corte = ytd_stats(self._df, col_fecha, col_grupo, anios_previos=anios)

            texto = f"=== ESTADÍSTICAS YTD — Fecha de corte: {fecha_corte} ===\n\n"
            texto += tabla.to_string(index=False)
            self.ytd_resultado.setPlainText(texto)
        except Exception as e:
            self.ytd_resultado.setPlainText(f"Error: {e}\n\n{traceback.format_exc()}")

    def _ejecutar_etest(self):
        try:
            k1 = self.et_k1.value()
            k2 = self.et_k2.value()
            n1 = self.et_n1.value()
            n2 = self.et_n2.value()
            tipo_den   = self.et_combo_denominador.currentText()
            tipo_delito = self.et_combo_delito.currentText()
            tipo_delito = None if tipo_delito == "(ninguno)" else tipo_delito

            res = etest_exposicion(
                k1, k2, n1=n1, n2=n2,
                tipo_denominador=tipo_den,
                tipo_delito=tipo_delito,
                nombre_zona1="Zona 1", nombre_zona2="Zona 2",
            )

            texto = "=== E-TEST: COMPARACIÓN DE TASAS POISSON ===\n\n"
            texto += res["interpretacion"].replace("\\n", "\n") + "\n\n"

            rec = res.get("denominador_recomendado", "")
            usado = res.get("denominador_usado", "")
            texto += f"  Denominador usado:       {usado}\n"
            texto += f"  Denominador recomendado: {rec}\n"

            if "advertencia" in res:
                texto += f"\n  ⚠ ADVERTENCIA:\n  {res['advertencia']}\n"

            self.etest_resultado.setPlainText(texto)
        except Exception as e:
            self.etest_resultado.setPlainText(f"Error: {e}\n\n{traceback.format_exc()}")

    def _ejecutar_scan(self):
        try:
            L = self.scan_L.value()
            k = self.scan_k.value()
            mu = self.scan_mu.value()
            n = self.scan_n.value()

            p = scan_temporal(L, k, mu * k, n)

            texto = "=== ESTADÍSTICO DE SCAN TEMPORAL (Naus) ===\n\n"
            texto += f"  Períodos totales monitoreados (L):  {L}\n"
            texto += f"  Tamaño de ventana de scan (k):      {k}\n"
            texto += f"  Tasa esperada por período (μ):      {mu:.2f}\n"
            texto += f"  Tasa esperada en la ventana (μ×k):  {mu*k:.2f}\n"
            texto += f"  Conteo observado en la ventana:     {n}\n"
            texto += f"\n  p-valor (Naus):  {p:.4f}\n\n"
            if p < 0.05:
                texto += "  ⚠ ALERTA: La concentración de eventos en esta ventana es\n"
                texto += "  estadísticamente anómala (p < 0.05).\n"
            else:
                texto += "  La concentración observada es compatible con la variabilidad\n"
                texto += "  aleatoria esperada.\n"
            self.scan_resultado.setPlainText(texto)
        except Exception as e:
            self.scan_resultado.setPlainText(f"Error: {e}\n\n{traceback.format_exc()}")

    def _ejecutar_dia(self):
        if not self._df_disponible():
            return
        try:
            col_fecha = self.dia_col_fecha.currentText()
            col_tipo = self.dia_col_tipo.currentText()
            col_tipo = None if col_tipo == "(ninguno)" else col_tipo
            alpha = self.dia_alpha.value()

            self._df[col_fecha] = pd.to_datetime(self._df[col_fecha], errors='coerce')

            # Resumen por día
            res_dia = resumen_por_dia(self._df, col_fecha, col_tipo)

            # Test exacto
            DIAS = ['Lunes', 'Martes', 'Miércoles', 'Jueves', 'Viernes', 'Sábado', 'Domingo']
            conteos_dia = []
            for dia in DIAS:
                fila = res_dia[res_dia['Día'] == dia]
                conteos_dia.append(int(fila['Conteo'].sum()) if len(fila) > 0 else 0)

            test = test_exacto_dia_semana(conteos_dia, alpha=alpha)

            texto = "=== ESTADÍSTICA POR DÍA DE SEMANA ===\n\n"
            texto += "Conteos y Poisson Z por día:\n\n"
            texto += res_dia.to_string(index=False) + "\n\n"
            texto += "─" * 60 + "\n\n"
            texto += "TEST DE UNIFORMIDAD POR DÍA:\n\n"
            if test['p_valor_exacto'] is not None:
                texto += f"  p-valor exacto:   {test['p_valor_exacto']:.4f}\n"
            texto += f"  p-valor chi²:     {test['p_valor_chi2']:.4f}\n"
            texto += f"  n total:          {test['n']}\n\n"
            texto += f"  {test['interpretacion']}\n"

            self.dia_resultado.setPlainText(texto)
        except Exception as e:
            self.dia_resultado.setPlainText(f"Error: {e}\n\n{traceback.format_exc()}")
