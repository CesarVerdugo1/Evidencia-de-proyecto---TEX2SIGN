# -*- coding: utf-8 -*-
"""
Evidencia_Proyecto_SemanaTec
---------------------------------
Conversor de imagen en texto a lenguaje de señas.

Este programa realiza el procesamiento de una imagen que contiene texto,
extrae dicho texto mediante OCR (pytesseract), lo normaliza (mayúsculas,
sin acentos ni signos) y genera un video con imágenes correspondientes a
cada letra del texto en lenguaje de señas.

Autor: [Tu nombre]
Fecha: [Fecha actual]
"""

# === Importación de librerías ===
import pytesseract          # OCR para extraer texto de imágenes
import cv2                  # Procesamiento de imágenes
import numpy as np          # Operaciones numéricas con arreglos
import matplotlib.pyplot as plt  # Visualización de imágenes
import unicodedata          # Normalización de caracteres (acentos)
import re                   # Expresiones regulares para limpiar texto
import os                   # Manejo de rutas y archivos
import imageio              # Creación y manejo de imágenes/gifs (no usada aquí)

# === Cargar y mostrar imagen original ===
placa = cv2.imread("Buenas tardes!.jpg")              # Leer imagen desde archivo
placa = cv2.cvtColor(placa, cv2.COLOR_BGR2RGB)        # Convertir de BGR a RGB para mostrar correctamente

plt.imshow(placa)
plt.title("Placa Original")
plt.axis("off")

# === Crear imagen negativa ===
plt.figure()
placa_negative = cv2.bitwise_not(placa)               # Invertir colores
plt.imshow(placa_negative)
plt.title("Negativo")
plt.axis("off")

# === Filtro para el color blanco ===
# Definimos rangos de color blanco en formato RGB
blanco_upper = np.array([260, 260, 260])
blanco_lower = np.array([240, 240, 240])

# Crear máscara para detectar zonas blancas en la imagen negativa
mask = cv2.inRange(placa_negative, blanco_lower, blanco_upper)
# Aplicar la máscara para conservar solo las áreas blancas
placa_filtro_color = cv2.bitwise_and(placa_negative, placa_negative, mask=mask)

plt.figure()
plt.imshow(placa_filtro_color)
plt.title("Filtro Blanco")
plt.axis("off")

# === Aplicar dilatación para resaltar caracteres ===
kernel = np.ones((5, 5), np.uint8)                    # Definir núcleo (kernel) para la operación
placa_dilate = cv2.dilate(placa_filtro_color, kernel, iterations=1)

plt.figure()
plt.imshow(placa_dilate)
plt.title("Placa con filtro blanco y Dilate")
plt.axis("off")
plt.show()

# === Extraer texto con OCR (pytesseract) ===
texto = pytesseract.image_to_string(placa_dilate)

# === Función para normalizar texto extraído ===
def normalizar(texto: str) -> str:
    """
    Normaliza un texto eliminando acentos, signos y dejando solo letras mayúsculas.

    Parámetros:
        texto (str): texto a normalizar.

    Retorna:
        str: texto en mayúsculas, sin acentos ni signos, con espacios simples.
    """
    s = unicodedata.normalize('NFD', texto)            # Separar acentos
    s = ''.join(c for c in s if unicodedata.category(c) != 'Mn')  # Quitar acentos
    s = s.upper()                                      # Convertir a mayúsculas
    s = re.sub(r'[^A-Z ]', ' ', s)                     # Dejar solo letras A-Z y espacios
    s = ' '.join(s.split())                            # Quitar espacios múltiples
    return s

print(normalizar(texto))

# === Cargar imágenes de señas ===
# Se asume que la carpeta "abecedario/" contiene imágenes .png con nombres de letras (A.png, B.png, etc.)
señas = {
    archivo[0]: cv2.imread(f"abecedario/{archivo}")
    for archivo in os.listdir("abecedario") if archivo.endswith('.png')
}

# Normalizar el texto reconocido
texto_normalizado = normalizar(texto)

# === Crear lista de frames del video ===
frames = []
first_image_shape = None

# Recorrer cada letra del texto normalizado
for letra in texto_normalizado:
    if letra in señas:
        img = señas[letra]

        # Guardar las dimensiones de la primera imagen como referencia
        if first_image_shape is None:
            first_image_shape = img.shape

        # Redimensionar todas las imágenes al mismo tamaño
        resized_img = cv2.resize(img, (first_image_shape[1], first_image_shape[0]))
        frames.append(resized_img)

# === Generar el video de salida ===
alto, ancho, _ = first_image_shape
fps = 1 / 1  # 1 frame por segundo

# Crear el archivo de video en formato MP4
out = cv2.VideoWriter('salida.mp4', cv2.VideoWriter_fourcc(*'mp4v'), fps, (ancho, alto))

# Escribir cada frame en el video
for frame in frames:
    out.write(frame)

out.release()  # Liberar el archivo de video

# === (Opcional) Montar Drive si se usa en Google Colab ===
# from google.colab import drive
# drive.mount('/content/drive')
