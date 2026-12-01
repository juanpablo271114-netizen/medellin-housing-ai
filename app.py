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
