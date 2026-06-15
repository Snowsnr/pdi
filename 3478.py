import cv2
import numpy as np


def analizar_conteo_3478(ruta_imagen):
    img = cv2.imread(ruta_imagen)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. Umbralización adaptativa ajustada
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 6
    )

    # 2. Limpieza morfológica
    kernel = np.ones((2, 2), np.uint8)
    limpia = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    # 3. Extracción
    contornos, _ = cv2.findContours(limpia, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    img_resultado = img.copy()
    conteo = 0
    metricas = []

    for cnt in contornos:
        area = cv2.contourArea(cnt)

        # 4. Rango de área calibrado
        if 150 <= area <= 350:
            conteo += 1
            x, y, w, h = cv2.boundingRect(cnt)

            # --- NUEVO: Cálculo de morfología ---
            relacion_aspecto = float(w) / h if h != 0 else 0
            forma = "Normal" if 1.2 <= relacion_aspecto <= 2.0 else "Amorfa"

            metricas.append(
                {
                    "id": conteo,
                    "area": area,
                    "aspect_ratio": round(relacion_aspecto, 2),
                    "forma": forma,
                }
            )

            # Dibujar rectángulo azul
            cv2.rectangle(img_resultado, (x, y), (x + w, y + h), (255, 0, 0), 1)

    return conteo, metricas, img_resultado


# --- Ejecución ---
if __name__ == "__main__":
    total, datos_morfologia, img_out = analizar_conteo_3478("3478.jpg")

    print(f"Total de espermatozoides contados (Imagen 3478): {total}")
    print("Morfología de los primeros 5 detectados:")
    for d in datos_morfologia[:5]:
        print(d)

    cv2.namedWindow("Analisis Conteo 3478", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Analisis Conteo 3478", 1000, 800)
    cv2.imshow("Analisis Conteo 3478", img_out)

    cv2.waitKey(0)
    cv2.destroyAllWindows()
