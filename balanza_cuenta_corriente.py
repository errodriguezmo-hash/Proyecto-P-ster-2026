# %% Importación de paquetes ============================
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import jarque_bera, probplot

from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
# %% Cargar base de datos con rutas relativas =========================

# Estructura del proyecto:
# raiz_proyecto/
# ├── datos/
# │   └── IEABC.xlsx
# └── codigo/
#     └── Balanza_Cuenta_Corriente.py

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "datos"
ruta_bca = DATA_DIR / "IEABC.xlsx"

# %% =========================
# SERIE: BALANCE EN CUENTA CORRIENTE (IEABC)
# Fuente: U.S. Bureau of Economic Analysis via FRED
# Unidad: Millones de dólares, ajustado estacionalmente
# Frecuencia: Trimestral
# ============================

# Cargar el archivo Excel descargado de FRED
# FRED exporta con columnas: observation_date e IEABC
bca_base = pd.read_excel(
    ruta_bca,
    parse_dates=["observation_date"],
    index_col="observation_date"
)

# Renombrar columna para mayor claridad
bca_base.columns = ["bca"]

print(type(bca_base))
print(bca_base.head())
print(bca_base.tail())

# %% Creación de la serie de tiempo

bca_serie = bca_base["bca"].copy()
bca_serie = pd.to_numeric(bca_serie, errors="coerce")
bca_serie = bca_serie.dropna()

print(type(bca_serie))
print(bca_serie.describe())

# NOTA: La serie es estrictamente negativa en todo el período.
# Por tanto, la transformación logarítmica NO es aplicable.
# Se trabajará con la serie en niveles y su primera diferencia.

# %% =========================
# Paso 1: Identificación
# ============================

# --- Gráfica de la serie original ---
plt.figure(figsize=(12, 5))
plt.plot(bca_serie, color="steelblue", linewidth=1.5)
plt.axhline(y=0, color="black", linewidth=0.8, linestyle="--")
plt.title("Balance en Cuenta Corriente de EE.UU., 1999-T1 a 2025-T4\n(Millones de dólares, SA)")
plt.xlabel("Fecha")
plt.ylabel("Millones de dólares")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# %% FAC y FACP de la serie original (niveles)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

plot_acf(
    bca_serie,
    lags=20,
    alpha=0.05,
    bartlett_confint=False,
    ax=axes[0]
)
axes[0].set_title("FAC: Balance en Cuenta Corriente (niveles)")

plot_pacf(
    bca_serie,
    lags=20,
    alpha=0.05,
    ax=axes[1]
)
axes[1].set_title("FACP: Balance en Cuenta Corriente (niveles)")

plt.tight_layout()
plt.show()

# La FAC decae muy lentamente → evidencia visual de raíz unitaria (proceso I(1))

#%%# Crear variable dummy para outlier Q1 2025
dummy_q1_2025 = pd.Series(0, index=bca_serie.index)
dummy_q1_2025["2025-01-01"] = 1
print(dummy_q1_2025[dummy_q1_2025 == 1])  # verificar

# Corregir la serie para el análisis de raíz unitaria
X = add_constant(dummy_q1_2025)
modelo_correccion = OLS(bca_serie, X).fit()
bca_serie_corregida = modelo_correccion.resid + modelo_correccion.params["const"]

# Graficar original vs corregida
plt.figure(figsize=(12, 5))
plt.plot(bca_serie, label="Serie original", color="steelblue", linewidth=1.2)
plt.plot(bca_serie_corregida, label="Serie corregida", color="orange", linewidth=1.2)
plt.axhline(y=0, color="black", linewidth=0.6, linestyle="--")
plt.title("Balance en Cuenta Corriente: original vs corregida por outlier Q1 2025")
plt.xlabel("Fecha")
plt.ylabel("Millones de dólares")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# %% Tests de Raíz Unitaria: Serie en NIVELES


# ADF con intercepto (sin tendencia determinística lineal).
# Justificación: la serie oscila en torno a una media negativa (no en torno a cero),
# pero no presenta una tendencia determinística lineal sostenida en todo el período.
adf_niveles = adfuller(bca_serie_corregida, regression="c", autolag="AIC")

print("=== Test ADF: Serie en NIVELES ===")
print(f"Estadístico ADF:  {adf_niveles[0]:.4f}")
print(f"p-valor:          {adf_niveles[1]:.4f}")
print(f"Rezagos usados:   {adf_niveles[2]}")
print(f"Observaciones:    {adf_niveles[3]}")
print("Valores críticos:")
for nivel, valor in adf_niveles[4].items():
    print(f"  {nivel}: {valor:.4f}")

if adf_niveles[1] < 0.05:
    print("→ ADF: Rechazamos H0. La serie en niveles es estacionaria.")
else:
    print("→ ADF: No rechazamos H0. La serie en niveles NO es estacionaria.")

# KPSS: H0 opuesta al ADF (H0 = serie estacionaria).
# Ambas pruebas se usan de forma complementaria.
kpss_niveles = kpss(bca_serie_corregida, regression="c", nlags="auto")

print("\n=== Test KPSS: Serie en NIVELES ===")
print(f"Estadístico KPSS: {kpss_niveles[0]:.4f}")
print(f"p-valor:          {kpss_niveles[1]:.4f}")
print(f"Rezagos usados:   {kpss_niveles[2]}")
print("Valores críticos:")
for nivel, valor in kpss_niveles[3].items():
    print(f"  {nivel}: {valor:.4f}")

if kpss_niveles[1] < 0.05:
    print("→ KPSS: Rechazamos H0. La serie en niveles NO es estacionaria.")
else:
    print("→ KPSS: No rechazamos H0. La serie en niveles ES estacionaria.")

# %% Primera diferencia de la serie

# Δy_t = y_t - y_{t-1}
# Interpretación: cambio trimestral en millones de dólares del déficit
bca_diff = bca_serie_corregida.diff().dropna()

plt.figure(figsize=(12, 5))
plt.plot(bca_diff, color="darkgreen", linewidth=1.2)
plt.axhline(y=0, color="black", linewidth=0.8, linestyle="--")
plt.title("Primera diferencia del Balance en Cuenta Corriente\nΔBCA_t = BCA_t − BCA_{t−1}")
plt.xlabel("Fecha")
plt.ylabel("Cambio trimestral (Millones de dólares)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# %% Tests de Raíz Unitaria: Primera DIFERENCIA
bca_diff = bca_serie_corregida.diff().dropna()
adf_diff = adfuller(bca_diff, regression="c", autolag="AIC")

print("=== Test ADF: Primera Diferencia ===")
print(f"Estadístico ADF:  {adf_diff[0]:.4f}")
print(f"p-valor:          {adf_diff[1]:.4f}")
print(f"Rezagos usados:   {adf_diff[2]}")
print("Valores críticos:")
for nivel, valor in adf_diff[4].items():
    print(f"  {nivel}: {valor:.4f}")

if adf_diff[1] < 0.05:
    print("→ ADF: La primera diferencia ES estacionaria → serie original es I(1).")
else:
    print("→ ADF: La primera diferencia NO es estacionaria (posible quiebre estructural).")

kpss_diff = kpss(bca_diff, regression="c", nlags="auto")

print("\n=== Test KPSS: Primera Diferencia ===")
print(f"Estadístico KPSS: {kpss_diff[0]:.4f}")
print(f"p-valor:          {kpss_diff[1]:.4f}")
for nivel, valor in kpss_diff[3].items():
    print(f"  {nivel}: {valor:.4f}")

if kpss_diff[1] < 0.05:
    print("→ KPSS: La primera diferencia NO es estacionaria.")
else:
    print("→ KPSS: La primera diferencia ES estacionaria → confirma I(1).")

# Nota: El ADF en primera diferencia puede no rechazar H0 debido a los quiebres
# estructurales de 2008-2009 y 2020, que reducen la potencia del test.
# El KPSS confirma estacionariedad. Se procede con d=1.

# %% FAC y FACP de la primera diferencia

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

plot_acf(
    bca_diff,
    lags=20,
    alpha=0.05,
    bartlett_confint=False,
    ax=axes[0]
)
axes[0].set_title("FAC de la Primera Diferencia (ΔBCA)")

plot_pacf(
    bca_diff,
    lags=20,
    alpha=0.05,
    ax=axes[1]
)
axes[1].set_title("FACP de la Primera Diferencia (ΔBCA)")

plt.tight_layout()
plt.show()

# Guía de identificación:
# FAC corta en rezago 1, FACP decae  → MA(1) → ARIMA(0,1,1)
# FACP corta en rezago 1, FAC decae  → AR(1) → ARIMA(1,1,0)
# Ambas con rezago 1 significativo   → ARMA(1,1) → ARIMA(1,1,1)
# Se estiman los 3 modelos y se selecciona por criterios de información y validación

# %% =========================
# Paso 2: Estimación
# ============================

# Diccionario con los 3 modelos candidatos y sus órdenes (p, d, q)
modelos_bca = {
    "ARIMA(0,1,1)": (0, 1, 1),   # MA(1) sobre la diferencia
    "ARIMA(1,1,0)": (1, 1, 0),   # AR(1) sobre la diferencia
    "ARIMA(0,1,2)": (0, 1, 2),   # ← MA(2): FAC con rezago 2 marginalmente significativo
    "ARIMA(2,1,0)": (2, 1, 0),   # ← AR(2): modelo simétrico al anterior
}

nombres_modelos = list(modelos_bca.keys())

# Diccionario que almacenará las estimaciones de cada modelo
estimaciones_bca = {}

# Loop de estimación: itera sobre los 3 modelos
for nombre, orden in modelos_bca.items():

    # Especificación del modelo ARIMA
    # trend="c" incluye intercepto en la ecuación diferenciada,
    # lo que equivale a una deriva (drift) en la serie en niveles
    modelo = SARIMAX(
        bca_serie,
        exog=dummy_q1_2025,
        order=orden,
        trend="c",
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    # Estimación por máxima verosimilitud (representación en espacio de estados)
    estimacion = modelo.fit(
        disp=False,
        cov_type="robust"
    )

    # Guardar la estimación en el diccionario
    estimaciones_bca[nombre] = estimacion

    print(f"\n{'='*60}")
    print(f"Modelo: {nombre}")
    print('='*60)
    print(estimacion.summary())


# La tabla de modelos 
# %% Tabla resumen de modelos estimados

tabla_modelos = []

for nombre, resultado in estimaciones_bca.items():

    params  = resultado.params
    errores = resultado.bse

    tabla_modelos.append({
        "Modelo":         nombre,
        "ar1":            params.get("ar.L1",    np.nan),
        "se_ar1":         errores.get("ar.L1",   np.nan),
        "ma1":            params.get("ma.L1",    np.nan),
        "se_ma1":         errores.get("ma.L1",   np.nan),
        "intercepto":     params.get("intercept", np.nan),
        "se_intercepto":  errores.get("intercept", np.nan),
        "AIC":            resultado.aic,
        "BIC":            resultado.bic,
    })

tabla_modelos_bca = pd.DataFrame(tabla_modelos)

# Imprimir directamente sin la función de formato para verificar
print(tabla_modelos_bca[["Modelo","ar1","ma1","intercepto","AIC","BIC"]].to_string(index=False))

# %% =========================
# Paso 3: Validación de Supuestos
# ============================

# Grilla 3x3: residuales, FAC residuales, FAC residuales²
fig, axes = plt.subplots(4, 3, figsize=(16, 12))

for i, nombre in enumerate(nombres_modelos):

    resultado = estimaciones_bca[nombre]
    p = resultado.model.order[0]
    q = resultado.model.order[2]
    n_inicial = max(p, q, 1)

    residuos          = resultado.resid.dropna().iloc[n_inicial:]
    residuos_cuadrado = residuos ** 2

    # Gráfica de residuales
    axes[i, 0].plot(residuos, color="black", linewidth=0.8)
    axes[i, 0].axhline(y=0, color="red", linewidth=0.6, linestyle="--")
    axes[i, 0].set_title(f"Residuales {nombre}")
    axes[i, 0].set_xlabel("Fecha")
    axes[i, 0].set_ylabel("Residuales")
    axes[i, 0].grid(True, alpha=0.3)

    # FAC de residuales
    plot_acf(
        residuos,
        lags=16,
        alpha=0.05,
        bartlett_confint=False,
        ax=axes[i, 1]
    )
    axes[i, 1].set_title(f"FAC residuos {nombre}")
    axes[i, 1].set_xlabel("Rezago")
    axes[i, 1].set_ylabel("ACF")

    # FAC de residuales al cuadrado (detección efectos ARCH)
    plot_acf(
        residuos_cuadrado,
        lags=16,
        alpha=0.05,
        bartlett_confint=False,
        ax=axes[i, 2]
    )
    axes[i, 2].set_title(f"FAC residuos² {nombre}")
    axes[i, 2].set_xlabel("Rezago")
    axes[i, 2].set_ylabel("ACF")

plt.tight_layout()
plt.show()

# %% Q-Q plots de los residuales (normalidad gráfica)

fig, axes = plt.subplots(1, 4, figsize=(15, 5))

for i, nombre in enumerate(nombres_modelos):

    resultado = estimaciones_bca[nombre]
    p = resultado.model.order[0]
    q = resultado.model.order[2]
    n_inicial = max(p, q, 1)

    residuos = resultado.resid.dropna().iloc[n_inicial:]

    probplot(residuos, dist="norm", plot=axes[i])
    axes[i].set_title(f"Q-Q plot residuos {nombre}")
    axes[i].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %% Tabla de diagnóstico: pruebas formales de validación

tabla_diagnostico = []

for nombre in nombres_modelos:

    resultado = estimaciones_bca[nombre]
    p = resultado.model.order[0]
    q = resultado.model.order[2]
    n_inicial = max(p, q, 1)

    residuos = resultado.resid.dropna().iloc[n_inicial:]

    # Jarque-Bera: H0 = residuales normales
    jb_pvalue = jarque_bera(residuos).pvalue

    # ARCH: H0 = no hay heterocedasticidad condicional
    arch_1 = het_arch(residuos, nlags=1)[1]
    arch_2 = het_arch(residuos, nlags=2)[1]
    arch_4 = het_arch(residuos, nlags=4)[1]  # 4 rezagos = 1 año (datos trimestrales)

    # Ljung-Box: H0 = no hay autocorrelación en los residuales
    ljung_box = acorr_ljungbox(
        residuos,
        lags=[4, 8, 12],   # 1, 2 y 3 años de rezagos (datos trimestrales)
        return_df=True
    )

    tabla_diagnostico.append({
        "Modelo":  nombre,
        "JB":      jb_pvalue,
        "ARCH(1)": arch_1,
        "ARCH(2)": arch_2,
        "ARCH(4)": arch_4,
        "LB(4)":   ljung_box.loc[4,  "lb_pvalue"],
        "LB(8)":   ljung_box.loc[8,  "lb_pvalue"],
        "LB(12)":  ljung_box.loc[12, "lb_pvalue"],
    })

tabla_diagnostico_bca = pd.DataFrame(tabla_diagnostico)

print("\nTabla de diagnóstico (p-valores)")
print("H0 JB: normalidad | H0 ARCH: no heterocedasticidad | H0 LB: no autocorrelación")
print("Valores > 0.05 indican que NO se rechaza H0 ✓")
print(tabla_diagnostico_bca.round(3).to_string(index=False))

# %% =========================
# %% =========================
# Paso 4: Pronóstico (10 períodos adelante)
# ============================

horizonte_pronostico = 10
pronosticos_bca = {}

def calcular_pronostico_bca(nombre):
    estimacion = estimaciones_bca[nombre]

    dummy_futuro = pd.Series(
        0,
        index=pd.date_range(
            start=bca_serie.index[-1] + pd.DateOffset(months=3),
            periods=horizonte_pronostico,
            freq="QS"
        )
    )

    pronostico_modelo = estimacion.get_forecast(
        steps=horizonte_pronostico,
        exog=dummy_futuro
    )

    pronostico_puntual = pronostico_modelo.predicted_mean
    intervalos         = pronostico_modelo.conf_int(alpha=0.05)

    pronosticos_bca[nombre] = {
        "pronostico": pronostico_puntual,
        "intervalos": intervalos,
    }

    return pd.DataFrame({
        "pronostico":      pronostico_puntual,
        "limite_inferior": intervalos.iloc[:, 0],
        "limite_superior": intervalos.iloc[:, 1],
    }).rename_axis("Fecha").reset_index()


# Calcular pronóstico solo para ARIMA(0,1,2)
tabla_pronostico_012 = calcular_pronostico_bca("ARIMA(0,1,2)")

print("=" * 60)
print("Pronóstico 10 trimestres adelante - ARIMA(0,1,2)")
print("=" * 60)
print(tabla_pronostico_012.round(1).to_string(index=False))

# --- Gráfica del pronóstico ---
historico_reciente = bca_serie["2019":]

plt.figure(figsize=(12, 6))
plt.plot(
    historico_reciente,
    label="Datos históricos",
    color="steelblue",
    linewidth=1.5
)
plt.plot(
    pronosticos_bca["ARIMA(0,1,2)"]["pronostico"],
    label="ARIMA(0,1,2)",
    color="pink",
    linewidth=2,
    linestyle="--"
)
plt.axhline(y=0, color="black", linewidth=0.6, linestyle=":")
plt.title("Pronóstico del Balance en Cuenta Corriente\n(10 trimestres adelante, ARIMA(0,1,2))")
plt.xlabel("Fecha")
plt.ylabel("Millones de dólares")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()



# %%
