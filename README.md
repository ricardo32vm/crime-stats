# Crime Stats CBA — Plugin QGIS

**Análisis estadístico de delitos para la Policía de la Provincia de Córdoba**

Desarrollado en la cátedra *Nuevas Tecnologías Aplicadas a la Gestión de la Seguridad*
Universidad Nacional de Villa María (UNVM) — Licenciatura en Seguridad

Basado en la librería [crimepy](https://github.com/apwheele/crimepy) de Andrew Wheeler
(Crime De-Coder LLC), adaptada al contexto institucional y datos DPAD de la Provincia.

---

## Módulos incluidos

| Módulo | Función | Origen |
|--------|---------|--------|
| **Análisis Aorístico** | Distribuye la probabilidad temporal de hechos con horario incierto | `aoristic.py` (crimepy) |
| **Test WDD** | Evalúa si una intervención redujo el delito | `wdd.py` (crimepy) |
| **SPPT** | Compara distribución espacial pre/post | `sppt.py` (crimepy) |
| **YTD / Series Temporales** | Comparación año a la fecha + tendencia semanal | `time.py` (crimepy) |
| **E-test** | Compara tasas Poisson entre zonas/períodos | `wdd.py` (crimepy) |
| **Scan Temporal** | Detecta rachas anómalas de delitos | `wdd.py` (crimepy) |
| **Estadística por día** | Test exacto de uniformidad por día de semana | `exact.py` (crimepy) |

---

## Instalación

### Opción A — Instalación manual (recomendada para desarrollo)

```bash
# En Linux/Mac:
cp -r crime_stats_cba ~/.local/share/QGIS/QGIS3/profiles/default/python/plugins/

# En Windows:
# Copiar la carpeta a:
# C:\Users\<usuario>\AppData\Roaming\QGIS\QGIS3\profiles\default\python\plugins\
```

Luego en QGIS: *Plugins → Administrar e instalar complementos → Instalados → activar Crime Stats CBA*

### Opción B — Desde ZIP

En QGIS: *Plugins → Administrar e instalar complementos → Instalar desde ZIP*

### Dependencias Python

```bash
pip install pandas numpy scipy
```

Estas dependencias generalmente ya están disponibles en la instalación estándar de QGIS.

---

## Uso

### 1. Análisis Aorístico

**¿Para qué?** Cuando el acta del hecho registra "entre las 20:00 y las 23:00 hs" en vez de una hora exacta.

**Datos necesarios:** Capa vectorial con dos columnas datetime: `fecha_inicio` y `fecha_fin`.

**Resultado:** Distribución de probabilidad por hora × día de semana. Identifica los momentos de mayor concentración de riesgo.

**Ejemplo de uso:**
```
Capa: hechos_delictivos_2024
Campo inicio: fecha_inicio_hecho
Campo fin: fecha_fin_hecho
Agrupar por: tipo_delito
```

---

### 2. Test WDD (Weighted Displacement Difference)

**¿Para qué?** Evaluar si un operativo, plan de saturación o política redujo el delito en una zona específica.

**Datos necesarios:** Solo conteos numéricos (no requiere cargar capa):
- Conteos de delitos en zona **control** antes y después
- Conteos de delitos en zona **tratada** antes y después
- Opcionalmente: zonas buffer para medir desplazamiento

**Resultado:** Estimación del efecto con intervalo de confianza e interpretación automática.

**Ejemplo:**
```
Robos en Barrio X (tratado): antes = 38, después = 22
Robos en Barrio Y (control): antes = 45, después = 42
→ Efecto estimado = -14.3 delitos (Z = -2.1, p < 0.05)
→ La intervención redujo significativamente los robos
```

---

### 3. SPPT (Spatial Point Pattern Test)

**¿Para qué?** Comparar si la distribución geográfica del delito cambió entre dos períodos.

**Datos necesarios:** Capa con una fila por área (barrio, cuadrícula, comisaría) y dos columnas numéricas con los conteos de cada período.

**Resultado:** Índice S (similaridad) y listado de áreas con cambios significativos.

**Ejemplo:**
```
Capa: barrios_cordoba
Período 1: delitos_2023
Período 2: delitos_2024
→ S = 0.82 (distribución moderadamente similar)
→ 8 barrios con aumento significativo, 3 con reducción
```

---

### 4. YTD — Año a la Fecha

**¿Para qué?** Comparar la situación actual con el mismo período de años anteriores.

**Datos necesarios:** Capa con una fila por hecho y columna de fecha.

**Resultado:** Tabla comparativa con diferencia y Z de Poisson.

---

### 5. E-test

**¿Para qué?** Comparar si dos zonas o períodos tienen tasas de delito significativamente distintas, especialmente con pocos casos.

**Ejemplo:**
```
¿Es significativa la diferencia entre 12 robos en zona A vs 3 en zona B?
→ p = 0.023 → SÍ, diferencia significativa
```

---

### 6. Scan Temporal (Naus)

**¿Para qué?** Detectar "rachas" de delitos en cualquier ventana temporal, sin necesidad de fijar la semana/mes a priori.

**Ejemplo:**
```
Media histórica: 2 robos/semana
Observado en últimas 4 semanas: 14 robos
¿Es anómalo? → p = 0.003 → SÍ, alerta
```

---

### 7. Estadística por Día de Semana

**¿Para qué?** Testear si los delitos se concentran en determinados días o están distribuidos uniformemente.

Usa el **test exacto** (más confiable que chi-cuadrado para muestras pequeñas).

---

## Estructura del plugin

```
crime_stats_cba/
├── __init__.py              # Registro QGIS
├── plugin.py                # Clase principal
├── metadata.txt             # Metadatos QGIS
├── core/
│   ├── __init__.py          # API pública
│   ├── aoristic.py          # Análisis aorístico
│   ├── wdd.py               # Test WDD + E-test + Scan
│   ├── sppt.py              # SPPT
│   ├── series_temporales.py # YTD + tendencia semanal
│   └── estadistica_dia.py   # Test exacto por día
├── ui/
│   ├── __init__.py
│   └── dialogo_principal.py # Interfaz gráfica QGIS
└── resources/
    └── icon.png
```

---

## Créditos

- **Metodología:** Andrew Wheeler, [crimepy](https://github.com/apwheele/crimepy) (MIT License)
- **Adaptación:** Ricardo Luis Castro — UNVM
- **Referencias académicas:** ver `crimepy` README para las publicaciones originales

---

## Licencia

MIT License — libre uso y modificación con atribución.
