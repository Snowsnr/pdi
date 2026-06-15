import cv2
import numpy as np


def analizar_espermas_2236(ruta_imagen):
    img = cv2.imread(ruta_imagen)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. Segmentación: Umbralización adaptativa (la del calibrador)
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 3
    )

    # 2. Limpieza para quitar un poco de ruido residual
    kernel = np.ones((3, 3), np.uint8)
    limpia = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    # 3. Extracción de contornos
    contornos, _ = cv2.findContours(limpia, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    img_resultado = img.copy()
    metricas = []
    conteo = 0

    # 4. Análisis Geométrico
    for cnt in contornos:
        area = cv2.contourArea(cnt)

        # Filtro de área (200 - 500 px)
        if 80 <= area <= 500:
            conteo += 1
            x, y, w, h = cv2.boundingRect(cnt)
            relacion_aspecto = float(w) / h if h != 0 else 0

            # Clasificación morfológica por relación de aspecto
            forma = "Normal" if 1.2 <= relacion_aspecto <= 2.0 else "Amorfa"
            metricas.append(
                {
                    "id": conteo,
                    "area": area,
                    "aspect_ratio": round(relacion_aspecto, 2),
                    "forma": forma,
                }
            )

            # Dibujar resultados visuales
            cv2.rectangle(img_resultado, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                img_resultado,
                str(conteo),
                (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )

    return conteo, metricas, img_resultado


# --- Ejecución ---
if __name__ == "__main__":
    ## Funciona con imagen 5398 y 2236
    total, datos, img_out = analizar_espermas_2236("2236.jpg")

    print(f"Total de espermatozoides contados: {total}")
    print("Morfología de los gametos detectados:")
    for d in datos:
        print(d)

    cv2.imshow("Analisis 2236", img_out)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
