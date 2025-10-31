# -*- coding: utf-8 -*-
"""
Evidencia: Conversor de Imagen a Lenguaje de Señas
--------------------------------------------------
Este programa convierte el texto contenido en una imagen a su equivalente
en lenguaje de señas, mostrando las imágenes correspondientes letra por letra
como una animación dentro de Google Colab.

Pasos principales:
1. Lee y limpia la imagen (reducción de ruido y realce de texto).
2. Extrae el texto mediante OCR (pytesseract).
3. Normaliza el texto (elimina acentos y signos).
4. Muestra las imágenes del alfabeto en señas, generando una animación.
"""

# === Importación de librerías ===
import pytesseract              # OCR: detección de texto en imágenes
import cv2                      # Procesamiento de imágenes
import numpy as np              # Operaciones matemáticas con arreglos
import matplotlib.pyplot as plt  # Visualización de imágenes
import unicodedata              # Eliminación de acentos
import re                       # Expresiones regulares para limpiar texto
import os                       # Acceso a archivos y carpetas
import time                     # Control de tiempos en animación
from IPython.display import clear_output  # Limpiar salida en Colab

# === 1. Cargar imagen original ===
placa = cv2.imread("hOlá.jpg")                # Cargar imagen desde archivo
placa = cv2.cvtColor(placa, cv2.COLOR_BGR2RGB)  # Convertir de BGR a RGB (para matplotlib)

plt.imshow(placa)
plt.title("Placa Original")
plt.axis("off")

# === 2. Crear imagen negativa para resaltar texto ===
plt.figure()
placa_negative = cv2.bitwise_not(placa)       # Invertir colores
plt.imshow(placa_negative)
plt.title("Negativo")
plt.axis("off")

# === 3. Filtrar el color blanco para aislar texto ===
# Definir los rangos del color blanco en la imagen negativa
blanco_upper = np.array([260, 260, 260])
blanco_lower = np.array([240, 240, 240])

# Crear máscara y aplicar filtro
mask = cv2.inRange(placa_negative, blanco_lower, blanco_upper)
placa_filtro_color = cv2.bitwise_and(placa_negative, placa_negative, mask=mask)

plt.figure()
plt.imshow(placa_filtro_color)
plt.title("Filtro Blanco")
plt.axis("off")

# === 4. Aplicar dilatación (Dilation) para mejorar la detección del texto ===
kernel = np.ones((5, 5), np.uint8)  # Definir el kernel de 5x5 píxeles
placa_dilate = cv2.dilate(placa_filtro_color, kernel, iterations=1)

plt.figure()
plt.imshow(placa_dilate)
plt.title("Placa con Filtro Blanco y Dilate")
plt.axis("off")
plt.show()

# === 5. Extraer texto de la imagen usando OCR (pytesseract) ===
texto = pytesseract.image_to_string(placa_dilate)

# === 6. Función para normalizar el texto extraído ===
def normalizar(texto: str) -> str:
    """
    Normaliza un texto eliminando acentos, signos y dejando solo letras mayúsculas.

    Parámetros:
        texto (str): Texto detectado por OCR.

    Retorna:
        str: Texto limpio, solo con letras A-Z y espacios simples.
    """
    # Eliminar acentos
    s = unicodedata.normalize('NFD', texto)
    s = ''.join(c for c in s if unicodedata.category(c) != 'Mn')
    # Convertir a mayúsculas
    s = s.upper()
    # Mantener solo letras y espacios
    s = re.sub(r'[^A-Z ]', ' ', s)
    # Eliminar espacios repetidos
    s = ' '.join(s.split())
    return s

# Mostrar texto normalizado
print("Texto detectado y normalizado:")
print(normalizar(texto))

# === 7. Cargar imágenes del abecedario en señas ===
# Se asume que la carpeta "abecedario/" contiene imágenes .png con nombres como "A.png", "B.png", etc.
señas = {
    archivo[0]: cv2.imread(f"abecedario/{archivo}")
    for archivo in os.listdir("abecedario") if archivo.endswith('.png')
}

# Guardar texto limpio
texto_normalizado = normalizar(texto)

# === 8. Crear lista de imágenes (frames) ===
frames = []
first_image_shape = None

for letra in texto_normalizado:
    if letra in señas:  # Verificar que exista la seña de esa letra
        img = señas[letra]

        # Guardar el tamaño de la primera imagen
        if first_image_shape is None:
            first_image_shape = img.shape

        # Redimensionar todas las imágenes al mismo tamaño
        resized_img = cv2.resize(img, (first_image_shape[1], first_image_shape[0]))
        frames.append(resized_img)

# === 9. Mostrar animación con las señas ===
if frames:
    print("Creando animación...\n")

    # Convertir imágenes a formato RGB para Matplotlib
    frames_rgb = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in frames]

    # Reproducir animación dentro del entorno de Colab
    for i, frame in enumerate(frames_rgb):
        clear_output(wait=True)
        plt.figure(figsize=(8, 6))
        plt.imshow(frame)
        plt.title(f"Letra: {texto_normalizado[i]}  ({i+1}/{len(frames_rgb)})")
        plt.axis('off')
        plt.show()
        time.sleep(1)  # Duración: 1 segundo por letra

    print(f"Animación completa: {texto_normalizado}")

else:
    print("No se encontraron imágenes correspondientes a las letras detectadas.")
