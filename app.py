     """Medellín Housing Lab: inferencia únicamente, sin reentrenamiento."""
from html import escape
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Medellín Housing Lab", page_icon="🏠", layout="wide")
MODEL_PATH = Path(__file__).resolve().parent / "modelo_regresion.joblib"
FEATURES = [
    "area_construida", "estrato", "habitaciones", "banos", "parqueaderos",
    "antiguedad", "piso", "ascensor", "balcon", "piscina", "vigilancia",
    "administracion", "distancia_metro", "tipo_propiedad", "sector", "estado_propiedad",
]

CSS = """
<style>
.stApp { background: #0b1220; color: #e9f1fa; }
[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 1440px; padding-top: 2.8rem; padding-bottom: 2rem;}
[data-testid="stVerticalBlockBorderWrapper"] > div { border-color: #26384b; }
[data-testid="stForm"] {border: 0; padding: 0;}
[data-testid="stWidgetLabel"] p {color: #d3dfec; font-size: .85rem; font-weight: 550;}
[data-testid="stCaptionContainer"] p {color: #a3b5c8;}
[data-testid="stMarkdownContainer"] h2, [data-testid="stMarkdownContainer"] h3 {color: #f0f6fc;}
[data-testid="stNumberInput"] input, [data-testid="stNumberInput"] button,
[data-testid="stSelectbox"] [data-baseweb="select"] > div {
  background: #162438; color: #f0f6fc; border-color: #30465e;
}
[data-baseweb="popover"] [role="listbox"] {background:#162438; color:#e9f1fa;}
[data-testid="stFormSubmitButton"] button {
  min-height: 3.1rem; border-radius: 12px; border: 0; color: #06251f;
  background: linear-gradient(100deg,#49e4b3,#28cfa6); font-weight: 750;
  box-shadow: 0 8px 24px #19cfa31c;
}
[data-testid="stFormSubmitButton"] button:hover {background: #83f6d1; color:#06251f;}
.hl-hero {position:relative; overflow:hidden; padding: 32px 36px;
  border: 1px solid #315369; border-radius: 24px;
  background: radial-gradient(ellipse at 85% 15%,#1a635e 0%,transparent 55%),
              linear-gradient(120deg,#14253c,#102e39 75%,#123e40);
  box-shadow:0 15px 50px #0003; margin-bottom: 8px;}
.hl-hero:after {content:""; position:absolute; right:-70px; top:-135px;
  width:420px; height:420px; border:1px solid #7feac333; border-radius:50%;
  box-shadow:0 0 0 34px #7feac309,0 0 0 68px #7feac308,0 0 0 102px #7feac307;
  pointer-events:none;}
.hl-eyebrow {font-size:.72rem; text-transform:uppercase; letter-spacing:.17em;
  color:#80eac9; font-weight:750;}
.hl-hero h1 {font-size:clamp(2rem,4vw,3.45rem); line-height:1.05;
  letter-spacing:-.055em; color:#f5fbff; padding:8px 0 12px; margin:0; position:relative; z-index:1;}
.hl-hero p {color:#c0d7e5; max-width:650px; font-size:1rem; margin:0 0 20px; position:relative; z-index:1;}
.hl-tags {display:flex; flex-wrap:wrap; gap:8px; position:relative; z-index:1;}
.hl-tag {display:inline-flex; align-items:center; padding:6px 11px; border-radius:99px;
  border:1px solid #79cbb94a; background:#0d29365e; color:#c7f6e7; font-size:.75rem;}
.hl-notice {border:1px solid #63512c; background:#2a241c; border-radius:12px;
  color:#f3d99f; padding:12px 16px; font-size:.82rem; margin:2px 0 12px; line-height:1.5;}
.hl-section {display:flex; align-items:center; gap:10px; margin:1px 0 12px;}
.hl-step {display:inline-flex; align-items:center; justify-content:center; width:32px; height:32px;
  flex:0 0 32px; background:#173d3b; border:1px solid #2c6b60; color:#88efd0;
  border-radius:9px; font-size:.8rem; font-weight:750;}
.hl-section-title {color:#edf6ff; font-size:1.1rem; font-weight:700; letter-spacing:-.02em;}
.hl-section-sub {color:#a5b7ca; font-size:.77rem; margin-top:2px;}
.hl-group {color:#7fdcc5; font-size:.73rem; text-transform:uppercase; letter-spacing:.10em;
  font-weight:720; margin:14px 0 8px; padding-bottom:8px; border-bottom:1px solid #293b4d;}
.hl-result {background:radial-gradient(ellipse at 100% 0%,#20564e,transparent 66%),
  linear-gradient(145deg,#142e3b,#102333); border:1px solid #3b746b;
  padding:25px 22px; border-radius:19px; margin:4px 0 12px;}
.hl-status {display:inline-block; border-radius:999px; color:#9bf5d8;
  border:1px solid #428b78; background:#173e37; padding:5px 10px;
  font-size:.7rem; font-weight:700; letter-spacing:.06em; text-transform:uppercase;}
.hl-price-label {font-size:.77rem; color:#bad0d8; margin-top:24px; text-transform:uppercase; letter-spacing:.08em;}
.hl-price {font-size:clamp(1.65rem,3.3vw,3rem); line-height:1.13; letter-spacing:-.055em;
  font-weight:800; color:#8af2d0; margin:7px 0 4px; overflow-wrap:anywhere;}
.hl-currency {color:#a0bec8; font-size:.72rem; letter-spacing:.09em;}
.hl-metric-grid {display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:10px; margin:22px 0 3px;}
.hl-metric {background:#0c1b29a6; border:1px solid #38565c; padding:13px 12px; border-radius:12px; min-width:0;}
.hl-metric span {color:#a9bfcd; display:block; font-size:.72rem; margin-bottom:7px;}
.hl-metric strong {color:#f0f9ff; font-size:clamp(.98rem,1.6vw,1.3rem); letter-spacing:-.035em; overflow-wrap:anywhere;}
.hl-empty {padding:28px 18px; min-height:235px; display:flex; flex-direction:column; justify-content:center;
  border:1px dashed #3a576b; border-radius:17px; text-align:center; background:#101f2f; margin-bottom:14px;}
.hl-empty-icon {font-size:2.1rem; color:#8af2d0; margin-bottom:12px; font-weight:700;}
.hl-empty strong {font-size:1.13rem; color:#e6f4fc;}
.hl-empty p {color:#a9bed0; font-size:.85rem; margin:8px 0 0;}
.hl-summary {border:1px solid #2b4054; border-radius:14px; padding:14px 16px; background:#111e2d;}
.hl-summary-row {display:flex; justify-content:space-between; gap:10px; padding:9px 0;
  border-bottom:1px solid #26394b; color:#b4c6d6; font-size:.83rem;}
.hl-summary-row:last-child {border-bottom:0;}
.hl-summary-row strong {color:#eaf2fa; text-align:right; font-weight:650;}
.hl-pipeline {display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin:10px 0;}
.hl-pipeline span {border:1px solid #34485e; color:#cad9e6; background:#132235;
  border-radius:8px; padding:7px 10px; font-size:.76rem;}
.hl-pipeline i {color:#74cbb7; font-style:normal;}
@media(max-width:650px){.block-container{padding-top:1.5rem;}.hl-hero{padding:25px 19px;}
.hl-hero:after{opacity:.55;}.hl-result{padding:20px 15px;}.hl-metric-grid{gap:6px;}.hl-metric{padding:10px 8px;}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def html(content):
    st.markdown(content, unsafe_allow_html=True)


def section(number, title, subtitle):
    html(f'<div class="hl-section"><div class="hl-step">{number}</div><div>'
         f'<div class="hl-section-title">{escape(title)}</div>'
         f'<div class="hl-section-sub">{escape(subtitle)}</div></div></div>')


def group(title):
    html(f'<div class="hl-group">{escape(title)}</div>')


def money(value):
    return "$" + f"{value:,.0f}".replace(",", ".")


@st.cache_resource
def cargar_modelo(ruta, modificacion):
    # Solo cargar archivos joblib de origen confiable; la fecha invalida la caché.
    return joblib.load(ruta)


html('''<div class="hl-hero">
<div class="hl-eyebrow">Ciencia de datos · Medellín, Colombia</div>
<h1>Medellín<br>Housing Lab<span style="color:#85efd0">.</span></h1>
<p>Explora cómo las características de una vivienda se relacionan con su precio estimado mediante un modelo de regresión lineal múltiple.</p>
<div class="hl-tags"><span class="hl-tag">Regresión lineal múltiple</span><span class="hl-tag">16 variables de entrada</span><span class="hl-tag">Inferencia en línea</span></div>
</div>''')
html('''<div class="hl-notice"><strong>Simulación académica.</strong> El modelo fue entrenado con datos sintéticos. Los resultados no son avalúos ni representan precios reales del mercado inmobiliario.</div>''')

if not MODEL_PATH.is_file():
    st.error("Falta modelo_regresion.joblib. Exporta el modelo desde la sección 15 del notebook de Colab y súbelo junto a app.py.")
    st.stop()

try:
    modelo = cargar_modelo(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
    if list(modelo.feature_names_in_) != FEATURES:
        raise ValueError("Las columnas del modelo no coinciden con la aplicación.")
except Exception as exc:
    st.error("No se pudo cargar el modelo. Comprueba el archivo exportado y las versiones de requirements.txt.")
    st.caption(str(exc))
    st.stop()

if "housing_result" not in st.session_state:
    st.session_state.housing_result = None
# No mostrar resultados de otro artefacto si el archivo del modelo fue reemplazado.
model_version = MODEL_PATH.stat().st_mtime_ns
if st.session_state.get("housing_model_version") != model_version:
    st.session_state.housing_result = None
    st.session_state.housing_model_version = model_version

left, right = st.columns([1.35, 1], gap="large")

with left:
    with st.container(border=True):
        section("01", "Configura tu vivienda", "Selecciona las características del inmueble que deseas simular.")
        group("Ubicación y tipología")
        c1, c2 = st.columns(2)
        with c1:
            tipo = st.selectbox("Tipo de propiedad", ["Apartamento", "Casa"], key="hl_tipo")
            sector = st.selectbox("Sector", ["Belén", "El Poblado", "Laureles-Estadio", "Robledo", "Buenos Aires", "La América"], key="hl_sector")
        with c2:
            estado = st.selectbox("Estado de conservación", ["Bueno", "Nuevo", "Por remodelar"], key="hl_estado")
            estrato = st.selectbox("Estrato", list(range(1, 7)), index=4, key="hl_estrato")

        with st.form("vivienda", clear_on_submit=False):
            group("Dimensiones y distribución")
            a, b = st.columns(2)
            with a:
                area = st.number_input("Área construida (m²)", 30.0, 320.0, 150.0, step=5.0, key="hl_area")
                habitaciones = st.number_input("Habitaciones", 1, 6, 3, key="hl_habitaciones")
            with b:
                banos = st.number_input("Baños", 1, 5, 2, key="hl_banos")
                parqueaderos = st.number_input("Parqueaderos", 0, 3, 1, key="hl_parqueaderos")

            group("Edificación y conectividad")
            a, b = st.columns(2)
            with a:
                # Claves separadas para que una vivienda nueva no herede la antigüedad anterior.
                antiguedad = st.number_input("Antigüedad (años)", 0, 1 if estado == "Nuevo" else 50,
                                             0 if estado == "Nuevo" else 10,
                                             key="hl_edad_nueva" if estado == "Nuevo" else "hl_edad_usada")
                piso = 0 if tipo == "Casa" else st.number_input("Piso", 1, 18, 4, key="hl_piso")
            with b:
                distancia = st.number_input("Distancia al metro (km)", .1, 4.5, 1.2, step=.1, key="hl_distancia")
                administracion = 0 if tipo == "Casa" else st.number_input("Administración mensual (COP)", 0, 2_000_000, 400_000, step=10_000, key="hl_admin")

            group("Comodidades y servicios")
            a, b = st.columns(2)
            with a:
                balcon = st.checkbox("Balcón", value=True, key="hl_balcon")
                ascensor = False if tipo == "Casa" else st.checkbox("Ascensor", value=True, key="hl_ascensor")
            with b:
                piscina = False if tipo == "Casa" else st.checkbox("Piscina", key="hl_piscina")
                vigilancia = False if tipo == "Casa" else st.checkbox("Vigilancia", value=True, key="hl_vigilancia")
            if tipo == "Casa":
                st.caption("Para casas, el escenario simulado fija piso, administración, ascensor, piscina y vigilancia en cero.")
            else:
                st.caption("Selecciona los servicios comunes disponibles en el apartamento.")
            enviar = st.form_submit_button("Calcular precio estimado", type="primary", use_container_width=True)

        if enviar:
            st.session_state.housing_result = None
            if estado == "Nuevo" and antiguedad > 1:
                st.warning("Una vivienda nueva tiene máximo un año de antigüedad en el escenario de entrenamiento.")
            else:
                entrada = pd.DataFrame([{
                    "area_construida": area, "estrato": estrato, "habitaciones": habitaciones,
                    "banos": banos, "parqueaderos": parqueaderos, "antiguedad": antiguedad,
                    "piso": piso, "ascensor": int(ascensor), "balcon": int(balcon),
                    "piscina": int(piscina), "vigilancia": int(vigilancia),
                    "administracion": administracion, "distancia_metro": distancia,
                    "tipo_propiedad": tipo, "sector": sector, "estado_propiedad": estado,
                }], columns=FEATURES)
                try:
                    precio = float(modelo.predict(entrada)[0])
                    if not np.isfinite(precio) or precio <= 0:
                        st.warning("El modelo produjo una estimación no válida. Revisa las características; la regresión no garantiza precios positivos.")
                    else:
                        st.session_state.housing_result = {"precio": precio, "entrada": entrada}
                except Exception as exc:
                    st.error(f"No fue posible generar una predicción: {exc}")

with right:
    with st.container(border=True):
        section("02", "Resultado de la simulación", "Estimación de precio generada por el modelo entrenado.")
        result = st.session_state.housing_result
        if result is None:
            html('''<div class="hl-empty"><div class="hl-empty-icon">$</div><strong>Tu estimación comienza aquí</strong><p>Configura el inmueble y presiona «Calcular precio estimado» para visualizar el resultado.</p></div>''')
        else:
            precio = result["precio"]
            entrada = result["entrada"]
            row = entrada.iloc[0]
            area_result = float(row["area_construida"])
            html(f'''<div class="hl-result"><span class="hl-status">Estimación generada</span>
                <div class="hl-price-label">Precio estimado del inmueble</div>
                <div class="hl-price">{money(precio)}</div><div class="hl-currency">PESOS COLOMBIANOS · COP</div>
                <div class="hl-metric-grid">
                <div class="hl-metric"><span>Precio por m² · COP</span><strong>{money(precio / area_result)}</strong></div>
                <div class="hl-metric"><span>Área construida</span><strong>{area_result:g} m²</strong></div>
                </div></div>''')
            current = (tipo, sector, estado, estrato)
            submitted = (row["tipo_propiedad"], row["sector"], row["estado_propiedad"], row["estrato"])
            if current != submitted:
                st.warning("Cambiaste la configuración. Calcula nuevamente para actualizar la estimación.")
            st.caption("Última simulación enviada. Los cambios del formulario se aplican al volver a calcular.")
            group("Perfil del inmueble estimado")
            profile = [
                ("Sector", row["sector"]), ("Tipo de propiedad", row["tipo_propiedad"]),
                ("Estado", row["estado_propiedad"]), ("Estrato", row["estrato"]),
                ("Distribución", f'{row["habitaciones"]} hab. · {row["banos"]} baños'),
                ("Distancia al metro", f'{row["distancia_metro"]:g} km'),
            ]
            html('<div class="hl-summary">' + ''.join(
                f'<div class="hl-summary-row"><span>{escape(str(label))}</span><strong>{escape(str(value))}</strong></div>'
                for label, value in profile) + '</div>')
            st.caption("Estimación puntual; no incluye intervalo de incertidumbre.")
            with st.expander("Ver las 16 variables enviadas al modelo"):
                st.dataframe(entrada.T.rename(columns={0: "Valor"}).astype(str), use_container_width=True)

    with st.container(border=True):
        section("03", "¿Cómo funciona?", "Del formulario al resultado, sin volver a entrenar.")
        html('''<div class="hl-pipeline"><span>Imputación</span><i>›</i><span>StandardScaler</span><i>+</i><span>OneHotEncoder</span><i>›</i><span>LinearRegression</span></div>''')
        st.caption("Flujo conceptual: el pipeline aplica el preprocesamiento ya entrenado a las variables numéricas y categóricas, y luego calcula la predicción.")
        st.caption("No requiere el CSV de entrenamiento. Solo utiliza el archivo modelo_regresion.joblib.")

st.divider()
st.caption("MEDELLÍN HOUSING LAB  ·  Proyecto educativo de ciencia de datos  ·  Resultados simulados, no avalúos comerciales.")
