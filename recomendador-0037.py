# ==============================================================================
# Paso 1: Importación de Librerías
# ==============================================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os
print("Angela Correa NC = 0037")
# ==============================================================================
# Paso 2: Creación del Dataset de Hojas de Plantas
# ==============================================================================
# Creamos la carpeta 'datos' si no existe
os.makedirs("datos", exist_ok=True)

# Ejercicio No 14: Agrupación de hojas de plantas por geometría (Visión Agrícola)
datos_hojas = {
    "Muestra_ID": [f"LEAF-{i:03d}" for i in range(1, 13)],
    "Area_Pixeles": [1200, 1350, 1150, 1300, 8500, 9200, 8800, 9500, 4200, 4500, 4000, 4600],
    "Relacion_Aspecto": [1.1, 1.2, 1.0, 1.15, 4.5, 4.8, 4.6, 5.0, 2.3, 2.5, 2.2, 2.4],
    "Especie": ["Trébol", "Menta", "Albahaca", "Trébol", "Maíz", "Caña", "Bambú", "Maíz", "Roble", "Manzano", "Naranjo", "Roble"]
}

df = pd.DataFrame(datos_hojas)
df.to_csv("datos/muestras_hojas.csv", index=False)
print("---2. DATOS ORIGINALES DE HOJAS ---")
print(df.head(6))
# ==============================================================================
# Paso 3: Preprocesamiento y Escalado de Datos
# ==============================================================================
# Seleccionamos solo las variables numéricas geométricas para entrenar el modelo
X = df[["Area_Pixeles", "Relacion_Aspecto"]]

# Estandarizamos los datos (Media = 0, Desviación estándar = 1)
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)
# ==============================================================================
# Paso 4: Entrenamiento del Modelo K-Means
# ==============================================================================
# Definimos 3 grupos (clústeres) morfológicos de hojas
modelo_kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

# Entrenamos el modelo y asignamos cada muestra a un grupo
df["Grupo_Morfologico"] = modelo_kmeans.fit_predict(X_escalado)

print("\n---4. MUESTRAS AGRUPADAS POR EL MODELO ---")
print(df[["Muestra_ID", "Especie", "Area_Pixeles", "Relacion_Aspecto", "Grupo_Morfologico"]])


# ==============================================================================
# Paso 5: Clasificación y Diagnóstico Botánico por Clúster
# ==============================================================================
# Diccionario de clasificación geométrica según el clúster detectado
# (Con random_state=42: Clúster 0 = Medianas/Ovaladas, Clúster 1 = Grandes/Alargadas, Clúster 2 = Pequeñas/Redondeadas)
catalogo_morfologia = {
    0: "Hoja Mediana y Ovalada (Ej. Árboles frutales y forestales)",
    1: "Hoja Grande y Alargada / Lanceolada (Ej. Gramíneas altas)",
    2: "Hoja Pequeña y Redondeada (Ej. Herbáceas bajas)"
}

# Mapeamos la clasificación morfológica según el grupo asignado
df["Clasificacion_Geometrica"] = df["Grupo_Morfologico"].map(catalogo_morfologia)

print("\n---5. SISTEMA DE CLASIFICACIÓN VISIÓN AGRÍCOLA ACTIVO ---")
for _, fila in df.iterrows():
    print(f"Muestra {fila['Muestra_ID']} - {fila['Especie']} (Grupo {fila['Grupo_Morfologico']}) -> {fila['Clasificacion_Geometrica']}")


# ==============================================================================
# Paso 6: Visualización Gráfica de los Clústeres
# ==============================================================================
plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df,
    x="Relacion_Aspecto",
    y="Area_Pixeles",
    hue="Grupo_Morfologico",
    palette="viridis",
    s=150
)

plt.title("6. Agrupación de Hojas de Plantas por Geometría (Visión Agrícola) 0037", fontsize=14)
plt.xlabel("Relación de Aspecto (Largo / Ancho)", fontsize=11)
plt.ylabel("Área Foliar (Píxeles)", fontsize=11)
plt.legend(title="Clúster Morfológico")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()
print("Angela Correa NC = 0037")