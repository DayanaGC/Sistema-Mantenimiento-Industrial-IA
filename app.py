
import streamlit as st
import pandas as pd
import joblib

from groq import Groq
from datetime import datetime


# ==========================================
# 1. CONFIGURACIÓN
# ==========================================

st.set_page_config(
    page_title="Mantenimiento Industrial IA",
    page_icon="🏭",
    layout="wide"
)


# ==========================================
# 2. CARGAR MODELO
# ==========================================

@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_mantenimiento.pkl")


try:
    modelo = cargar_modelo()

except FileNotFoundError:
    st.error(
        "No se encontró modelo_mantenimiento.pkl. "
        "Ejecuta primero entrenar.py."
    )
    st.stop()


# ==========================================
# 3. FUNCIÓN DE GENERACIÓN CON GROQ
# ==========================================

def generar_orden_trabajo(datos, estado, probabilidad):

    # Obtener API Key
    api_key = st.secrets["GROQ_API_KEY"]

    cliente = Groq(api_key=api_key)

    # Crear folio y fecha
    folio = datetime.now().strftime(
        "OT-%Y%m%d-%H%M%S"
    )

    fecha = datetime.now().strftime(
        "%d/%m/%Y %H:%M"
    )

    # ======================================
    # DETECCIÓN DINÁMICA DE MODELOS
    # ======================================

    modelos_activos = [
        modelo.id
        for modelo in cliente.models.list().data
    ]

    modelos_preferidos = [
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b"
    ]

    modelo_groq = next(
        (
            m for m in modelos_preferidos
            if m in modelos_activos
        ),
        None
    )

    if not modelo_groq:
        raise RuntimeError(
            "No hay un modelo de texto compatible "
            "disponible en Groq."
        )

    # ======================================
    # CONSTRUIR PROMPT
    # ======================================

    prompt = f"""
    Actúa como un especialista profesional en
    mantenimiento industrial predictivo.

    Elabora una orden de trabajo técnica utilizando
    los siguientes datos:

    FOLIO: {folio}
    FECHA: {fecha}

    DATOS DE LOS SENSORES:

    Temperatura: {datos['temperatura_c']} °C
    Vibración: {datos['vibracion_mms']} mm/s
    Horas de operación: {datos['horas_operacion']}
    Presión: {datos['presion_psi']} PSI

    RESULTADO DEL MODELO DE MACHINE LEARNING:

    Estado detectado: {estado}
    Probabilidad de la clase predicha: {probabilidad:.2f}%

    GENERA UNA ORDEN DE TRABAJO EN MARKDOWN CON:

    1. Folio y fecha.
    2. Estado detectado.
    3. Diagnóstico técnico.
    4. Nivel de prioridad (Bajo, Medio o Alto).
    5. Descripción del problema identificado.
    6. Acciones técnicas recomendadas paso a paso.
    7. Refacciones y materiales necesarios.
    8. Equipo de protección personal (EPP).
    9. Tiempo estimado de intervención.
    10. Recomendaciones de seguimiento.

    REGLAS IMPORTANTES:

    - Redacta en español.
    - Utiliza los datos proporcionados.
    - No inventes mediciones ni fallas confirmadas.
    - Aclara que el resultado es una predicción del modelo.
    - Las acciones deben ser verificadas por personal técnico.
    - Para un fallo crítico, recomienda evaluación inmediata
      y seguir los protocolos de seguridad de la planta.
    - No afirmes que la maquinaria está reparada.
    """

    # ======================================
    # GENERAR RESPUESTA CON GROQ
    # ======================================

    respuesta = cliente.chat.completions.create(
        model=modelo_groq,
        messages=[
            {
                "role": "system",
                "content": (
                    "Eres un experto en mantenimiento industrial, "
                    "diagnóstico predictivo y elaboración de "
                    "órdenes de trabajo profesionales."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.3,
        max_completion_tokens=2000
    )

    orden = respuesta.choices[0].message.content

    if not orden:
        raise RuntimeError(
            "Groq no devolvió contenido para la orden de trabajo."
        )

    return folio, modelo_groq, orden


# ==========================================
# 4. ENCABEZADO
# ==========================================

st.title(
    "🏭 Sistema Predictivo de Mantenimiento Industrial"
)

st.caption(
    "Monitoreo inteligente de maquinaria y generación de diagnósticos"
)

st.divider()


# ==========================================
# 5. CONTROLES LATERALES
# ==========================================

st.sidebar.title("⚙️ Panel de Sensores")

st.sidebar.write(
    "Introduce las lecturas actuales de la maquinaria."
)

temperatura = st.sidebar.number_input(
    "🌡️ Temperatura (°C)",
    min_value=0.0,
    max_value=200.0,
    value=75.0,
    step=0.5
)

vibracion = st.sidebar.number_input(
    "〰️ Vibración (mm/s)",
    min_value=0.0,
    max_value=20.0,
    value=3.5,
    step=0.1
)

horas = st.sidebar.number_input(
    "⏱️ Horas de operación",
    min_value=0,
    max_value=10000,
    value=1500,
    step=50
)

presion = st.sidebar.number_input(
    "🔧 Presión (PSI)",
    min_value=0.0,
    max_value=300.0,
    value=110.0,
    step=0.5
)

analizar = st.sidebar.button(
    "🔍 Analizar maquinaria",
    use_container_width=True
)


# ==========================================
# 6. DASHBOARD DE MÉTRICAS
# ==========================================

st.subheader(
    "📊 Lecturas actuales de la maquinaria"
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Temperatura",
    f"{temperatura:.1f} °C"
)

col2.metric(
    "Vibración",
    f"{vibracion:.1f} mm/s"
)

col3.metric(
    "Horas operación",
    f"{horas:,} hrs"
)

col4.metric(
    "Presión",
    f"{presion:.1f} PSI"
)

st.divider()


# ==========================================
# 7. ESTADOS DE LA APLICACIÓN
# ==========================================

if "resultado" not in st.session_state:
    st.session_state.resultado = None

if "orden_trabajo" not in st.session_state:
    st.session_state.orden_trabajo = None

if "folio" not in st.session_state:
    st.session_state.folio = None

if "modelo_groq" not in st.session_state:
    st.session_state.modelo_groq = None


# ==========================================
# 8. PREDICCIÓN DEL MODELO
# ==========================================

if analizar:

    datos = pd.DataFrame([{
        "temperatura_c": temperatura,
        "vibracion_mms": vibracion,
        "horas_operacion": horas,
        "presion_psi": presion
    }])

    prediccion = int(
        modelo.predict(datos)[0]
    )

    probabilidades = modelo.predict_proba(datos)[0]

    nombres_estados = {
        0: "Operación Normal",
        1: "Mantenimiento Preventivo",
        2: "Fallo Crítico"
    }

    probabilidad = max(probabilidades) * 100

    # Guardar resultados
    st.session_state.resultado = {
        "datos": datos.iloc[0].to_dict(),
        "prediccion": prediccion,
        "probabilidades": probabilidades.tolist(),
        "estado": nombres_estados[prediccion],
        "probabilidad": probabilidad
    }

    # Limpiar orden anterior
    st.session_state.orden_trabajo = None
    st.session_state.folio = None
    st.session_state.modelo_groq = None


# ==========================================
# 9. MOSTRAR RESULTADOS
# ==========================================

if st.session_state.resultado is not None:

    resultado = st.session_state.resultado

    prediccion = resultado["prediccion"]

    probabilidades = resultado["probabilidades"]

    nombres_estados = {
        0: "Operación Normal",
        1: "Mantenimiento Preventivo",
        2: "Fallo Crítico"
    }

    estado = resultado["estado"]

    probabilidad = resultado["probabilidad"]

    st.subheader(
        "🔎 Resultado del análisis"
    )

    # ======================================
    # ALERTAS POR ESTADO
    # ======================================

    if prediccion == 0:

        st.success(
            f"🟢 {estado}"
        )

        st.write(
            "La maquinaria presenta condiciones compatibles "
            "con una operación normal."
        )

    elif prediccion == 1:

        st.warning(
            f"🟡 {estado}"
        )

        st.write(
            "Se recomienda programar una revisión preventiva "
            "de la maquinaria."
        )

    else:

        st.error(
            f"🔴 {estado}"
        )

        st.write(
            "Se requiere una inspección inmediata y evaluar "
            "la necesidad de detener la maquinaria."
        )

    st.metric(
        "Probabilidad de la clase predicha",
        f"{probabilidad:.2f}%"
    )

    # ======================================
    # 10. PROBABILIDADES POR ESTADO
    # ======================================

    st.subheader(
        "📈 Probabilidades por estado"
    )

    resultados = pd.DataFrame({
        "Estado": [
            nombres_estados[int(clase)]
            for clase in modelo.classes_
        ],
        "Probabilidad": probabilidades
    })

    st.bar_chart(
        resultados.set_index("Estado")
    )

    st.dataframe(
        resultados.style.format({
            "Probabilidad": "{:.2%}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "El resultado corresponde a una predicción del modelo "
        "entrenado con el dataset de sensores."
    )

    # ======================================
    # 11. GENERACIÓN DE ORDEN DE TRABAJO
    # ======================================

    st.divider()

    st.subheader(
        "🤖 Inteligencia Artificial - Groq"
    )

    st.write(
        "Genera automáticamente una orden de trabajo "
        "basada en el análisis de la maquinaria."
    )

    if st.button(
        "📝 Generar orden de trabajo con IA",
        use_container_width=True,
        type="primary"
    ):

        try:

            with st.spinner(
                "La inteligencia artificial está generando "
                "la orden de trabajo..."
            ):

                folio, modelo_usado, orden = generar_orden_trabajo(
                    resultado["datos"],
                    estado,
                    probabilidad
                )

                st.session_state.folio = folio
                st.session_state.modelo_groq = modelo_usado
                st.session_state.orden_trabajo = orden

            st.success(
                "¡Orden de trabajo generada correctamente!"
            )

        except KeyError:

            st.error(
                "No se encontró GROQ_API_KEY. "
                "Verifica tu archivo .streamlit/secrets.toml."
            )

        except Exception as e:

            st.error(
                f"Error al generar la orden de trabajo: {str(e)}"
            )

    # ======================================
    # 12. MOSTRAR Y DESCARGAR ORDEN
    # ======================================

    if st.session_state.orden_trabajo:

        st.divider()

        st.subheader(
            "📋 Orden de trabajo generada"
        )

        st.caption(
            f"Folio: {st.session_state.folio}"
        )

        st.caption(
            f"Modelo de Groq utilizado: "
            f"{st.session_state.modelo_groq}"
        )

        st.markdown(
            st.session_state.orden_trabajo
        )

        st.download_button(
            label="📥 Descargar orden de trabajo",
            data=st.session_state.orden_trabajo,
            file_name=f"{st.session_state.folio}.md",
            mime="text/markdown",
            use_container_width=True
        )

else:

    st.info(
        "👈 Modifica las lecturas en el panel lateral "
        "y presiona 'Analizar maquinaria' para obtener una predicción."
    )


# ==========================================
# 13. INFORMACIÓN DEL SISTEMA
# ==========================================

st.divider()

st.caption(
    "Sistema de Mantenimiento Predictivo Industrial | "
    "Machine Learning + Streamlit + Groq AI"
)
