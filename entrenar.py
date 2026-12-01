
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ==========================================
# 1. CARGAR DATASET
# ==========================================

print("\n====================================")
print(" SISTEMA DE MANTENIMIENTO INDUSTRIAL")
print("====================================\n")

archivo = "sensores_planta.csv"

try:
    df = pd.read_csv(archivo)

    print("Dataset cargado correctamente.")
    print(f"Registros originales: {len(df)}")

except FileNotFoundError:
    print(f"ERROR: No se encontró el archivo {archivo}")
    raise SystemExit(1)

# ==========================================
# 2. LIMPIEZA DE DATOS
# ==========================================

print("\nLimpiando datos...")

df = df.dropna()
df = df.drop_duplicates()

columnas = [
    "temperatura_c",
    "vibracion_mms",
    "horas_operacion",
    "presion_psi",
    "estado"
]

if not all(col in df.columns for col in columnas):
    raise ValueError("El CSV no contiene las columnas requeridas.")

df = df[columnas]

# Convertir columnas a valores numéricos
df = df.apply(pd.to_numeric, errors="coerce")
df = df.dropna()

# Validar estados permitidos
df = df[df["estado"].isin([0, 1, 2])]
df["estado"] = df["estado"].astype(int)

print(f"Registros después de limpiar: {len(df)}")

print("\nDistribución de estados:")
print(df["estado"].value_counts().sort_index())

# ==========================================
# 3. SEPARAR VARIABLES
# ==========================================

X = df.drop("estado", axis=1)
y = df["estado"]

if y.nunique() != 3:
    raise ValueError("El dataset debe contener los tres estados: 0, 1 y 2.")

if y.value_counts().min() < 2:
    raise ValueError("Se necesitan al menos 2 registros por estado.")

# ==========================================
# 4. DIVIDIR DATOS 80/20
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nDivisión del dataset:")
print(f"Entrenamiento: {len(X_train)} registros")
print(f"Prueba: {len(X_test)} registros")

# ==========================================
# 5. ENTRENAR RANDOM FOREST
# ==========================================

print("\nEntrenando modelo...")

modelo = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    random_state=42,
    class_weight="balanced"
)

modelo.fit(X_train, y_train)

print("Entrenamiento finalizado.")

# ==========================================
# 6. EVALUAR MODELO
# ==========================================

y_pred = modelo.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n====================================")
print(" RESULTADOS DE EVALUACIÓN")
print("====================================")

print(f"\nAccuracy del modelo: {accuracy * 100:.2f}%")

print("\nReporte de clasificación:")
print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1, 2],
    target_names=[
        "Operacion Normal",
        "Mantenimiento Preventivo",
        "Fallo Critico"
    ],
    zero_division=0
))

print("\nMatriz de confusión:")
print(confusion_matrix(y_test, y_pred, labels=[0, 1, 2]))

# ==========================================
# 7. EXPORTAR MODELO
# ==========================================

nombre_modelo = "modelo_mantenimiento.pkl"

joblib.dump(modelo, nombre_modelo)

print("\n====================================")
print(" MODELO EXPORTADO CORRECTAMENTE")
print("====================================")

print(f"Archivo generado: {nombre_modelo}")

if accuracy >= 0.80:
    print("\n¡OBJETIVO CUMPLIDO! Accuracy >= 80%")
else:
    print("\nATENCIÓN: Accuracy menor al 80%.")
    print("Revisa los datos y la evaluación antes de continuar.")

print("\nProceso terminado.")
