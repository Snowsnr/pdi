import cv2
import matplotlib.pyplot as plt
import numpy as np

# 1. Cargar la imagen
IMG_PATH = "imagen_prueba.jpg"
img_bgr = cv2.imread(IMG_PATH)
if img_bgr is None:
    raise FileNotFoundError(f"Imagen no encontrada: {IMG_PATH}")

# Convertir a RGB para matplotlib
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

# 2. Convertir a espacio de color HSV y separar canales
img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
H, S, V = cv2.split(img_hsv)

# 3. Umbral en el canal S (inverso)
umbral_S = 80
_, mask_S = cv2.threshold(S, umbral_S, 255, cv2.THRESH_BINARY_INV)


# 8) Etiquetado de componentes conexas sobre el umbral manual (ya unido)
num_etiquetas, etiquetas, stats, _ = cv2.connectedComponentsWithStats(
    mask_S, connectivity=8
)

# Conservar solo la componente de mayor area (sin contar el fondo)
mascara_mosca = np.zeros_like(mask_S, dtype=np.uint8)
objetos_detectados = max(num_etiquetas - 1, 0)

if objetos_detectados > 0:
    areas = stats[1:, cv2.CC_STAT_AREA]
    etiqueta_mas_grande = 1 + np.argmax(areas)
    mascara_mosca[etiquetas == etiqueta_mas_grande] = 255
else:
    etiqueta_mas_grande = 0


perimetro = cv2.Canny(mascara_mosca, 100, 200)

# 7. Preparar visualizaciones paso a paso con matplotlib
plt.figure(figsize=(14, 9))

plt.subplot(2, 3, 1)
plt.title("Original (RGB)")
plt.imshow(img_rgb)
plt.axis("off")

plt.subplot(2, 3, 2)
plt.title("Canal S (Saturación)")
plt.imshow(S, cmap="gray")
plt.axis("off")

plt.subplot(2, 3, 3)
plt.title(f"Umbral S < {umbral_S} (INV)")
plt.imshow(mask_S, cmap="gray")
plt.axis("off")

plt.subplot(2, 3, 4)
plt.title(f"Eliminación de objetos de menor area:")
plt.imshow(mascara_mosca, cmap="gray")
plt.axis("off")

plt.tight_layout()
plt.show()

# plt.subplot(2, 3, 5)
# plt.title("Mosca segmentada")
# plt.imshow(mascara_mosca, cmap='gray')
# plt.axis('off')

final_mask = mascara_mosca
segmented = cv2.bitwise_and(img_bgr, img_bgr, mask=final_mask)

contours_img = img_bgr.copy()
contours, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cv2.drawContours(contours_img, contours, -1, (0, 0, 255), 2)

plt.figure(figsize=(15, 5))


plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(segmented, cv2.COLOR_BGR2RGB))
plt.title("Mosca segmentada")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(cv2.cvtColor(contours_img, cv2.COLOR_BGR2RGB))
plt.title("Contornos detectados")
plt.axis("off")

plt.tight_layout()
plt.show()


plt.figure(figsize=(10, 5))
plt.subplot(1, 1, 1)
plt.imshow(perimetro, cmap="gray")
plt.title("Perimetro usando Canny")
plt.axis("off")
plt.show()

# plt.subplot(2, 3, 6)
# plt.title("Segmentación final (mosca)")
# overlay = img_rgb.copy()
# cv2.drawContours(overlay, mascara_mosca, -1, (255, 0, 0), 2)
# plt.imshow(overlay)
# plt.axis('off')


# Guardar la máscara final y la segmentación si se desea
# cv2.imwrite('final_mask.png', final_mask)
# cv2.imwrite('segmented.png', cv2.cvtColor(segmented, cv2.COLOR_RGB2BGR))
