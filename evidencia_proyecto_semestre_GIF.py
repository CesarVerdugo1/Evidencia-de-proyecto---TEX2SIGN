import pytesseract
import cv2
import numpy as np
import matplotlib.pyplot as plt
import unicodedata
import re
import os
import time
from IPython.display import clear_output

# Conversor de imagen en texto a lenguaje de señas

# Quitar ruido de la imagen.

placa = cv2.imread("hOlá.jpg")
placa = cv2.cvtColor(placa,cv2.COLOR_BGR2RGB)

plt.imshow(placa)
plt.title("placa Original")
plt.axis("off")

plt.figure()
placa_negative = cv2.bitwise_not(placa)
plt.imshow(placa_negative)
plt.title("Negativo")
plt.axis("off")

#Hacer la mascara para el color blanco
blanco_upper = np.array([260,260,260])
blanco_lower = np.array([240,240,240])

mask = cv2.inRange(placa_negative,blanco_lower,blanco_upper)
placa_filtro_color = cv2.bitwise_and(placa_negative,placa_negative,mask=mask)

plt.figure()
plt.imshow(placa_filtro_color)
plt.title("Filtro blanco")
plt.axis("off")

#Aplicar dilate para mejorar la deteccion de las letras
kernel= np.ones((5,5),np.uint8)
placa_dilate = cv2.dilate(placa_filtro_color,kernel,iterations=1)

plt.figure()
plt.imshow(placa_dilate)
plt.title("Placa con filtro blanco y Dilate")
plt.axis("off")
plt.show()

#usar pytesseract para extraer el texto
texto = pytesseract.image_to_string(placa_dilate)

def normalizar(texto: str) -> str:
    # Quitar acentos
    s = unicodedata.normalize('NFD', texto)
    s = ''.join(c for c in s if unicodedata.category(c) != 'Mn')
    # Mayúsculas
    s = s.upper()
    # Dejar solo A-Z y espacios
    s = re.sub(r'[^A-Z ]', ' ', s)
    # Colapsar espacios múltiples
    s = ' '.join(s.split())
    return s
print (normalizar(texto))

# Cargar imágenes de señas
señas = {archivo[0]: cv2.imread(f"abecedario/{archivo}")
        for archivo in os.listdir("abecedario") if archivo.endswith('.png')}

texto_normalizado = normalizar(texto)

frames = []
first_image_shape = None

for letra in texto_normalizado:
    if letra in señas:
        img = señas[letra]

        # Guardar el tamaño de la primera imagen
        if first_image_shape is None:
            first_image_shape = img.shape

        # Redimensionar al mismo tamaño
        resized_img = cv2.resize(img, (first_image_shape[1], first_image_shape[0]))
        frames.append(resized_img)



# Mostrar como GIF animado en lugar de video
if frames:
    print("Creando animación...")

    # Convertir frames a RGB
    frames_rgb = [cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in frames]

    # Mostrar como animación en bucle
    for i, frame in enumerate(frames_rgb):
        clear_output(wait=True)
        plt.figure(figsize=(8, 6))
        plt.imshow(frame)
        plt.title(f"Letra: {texto_normalizado[i]}  ({i+1}/{len(frames_rgb)})")
        plt.axis('off')
        plt.show()
        time.sleep(1)  # 1 segundo por letra

    print(f"Animación completa: {texto_normalizado}")