import cv2
import numpy as np
from skimage.filters import frangi


def procesar_conteo(ruta_imagen):
    """Pipeline Opción A: Baja Magnificación / Conteo"""
    img = cv2.imread(ruta_imagen)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    kernel_tophat = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (50, 50))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel_tophat)
    suavizado = cv2.bilateralFilter(tophat, 9, 75, 75)

    thresh = cv2.adaptiveThreshold(
        suavizado, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 3
    )

    kernel_limpieza = np.ones((3, 3), np.uint8)
    apertura = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel_limpieza, iterations=1)

    contornos, _ = cv2.findContours(
        apertura, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    conteo = 0
    img_resultado = img.copy()

    for cnt in contornos:
        area = cv2.contourArea(cnt)
        # Rango reducido para espermatozoides pequeños a baja magnificación
        if 10 <= area <= 100:
            conteo += 1
            cv2.drawContours(img_resultado, [cnt], -1, (0, 255, 0), 1)

    return conteo, img_resultado


def procesar_morfologia(ruta_imagen):
    """Pipeline Opción B: Alta Magnificación / Morfología"""
    img = cv2.imread(ruta_imagen)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # NUEVO: Desenfoque Gaussiano para eliminar el ruido de fondo texturizado
    blur = cv2.GaussianBlur(gray, (7, 7), 0)

    # Otsu sobre la imagen suavizada
    _, thresh_cabezas = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    kernel_cabezas = np.ones((3, 3), np.uint8)
    thresh_cabezas = cv2.morphologyEx(thresh_cabezas, cv2.MORPH_OPEN, kernel_cabezas)

    colas_frangi = frangi(gray)
    colas_frangi_norm = cv2.normalize(
        colas_frangi, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U
    )
    _, thresh_colas = cv2.threshold(colas_frangi_norm, 30, 255, cv2.THRESH_BINARY)

    contornos_cabezas, _ = cv2.findContours(
        thresh_cabezas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    img_resultado = img.copy()
    metricas = []

    for cnt in contornos_cabezas:
        area = cv2.contourArea(cnt)
        # Rango amplio para cabezas en alta magnificación
        if 100 <= area <= 800:
            x, y, w, h = cv2.boundingRect(cnt)
            relacion_aspecto = float(w) / h if h != 0 else 0

            forma = "Normal" if 1.2 <= relacion_aspecto <= 2.0 else "Amorfa"
            metricas.append(
                {"area": area, "aspect_ratio": relacion_aspecto, "forma": forma}
            )

            cv2.rectangle(img_resultado, (x, y), (x + w, y + h), (0, 0, 255), 2)

    return metricas, thresh_colas, img_resultado


if __name__ == "__main__":
    # Prueba Conteo
    total_espermas, img_conteo = procesar_conteo("3478.jpg")
    print(f"Espermas contados: {total_espermas}")
    cv2.imshow("Conteo", img_conteo)

    # Prueba Morfología
    datos_morfologia, mascara_colas, img_morfologia = procesar_morfologia("2236.jpg")
    print(f"Cabezas analizadas: {len(datos_morfologia)}")
    cv2.imshow("Morfologia Cabezas", img_morfologia)
    cv2.imshow("Mascara Colas", mascara_colas)

    cv2.waitKey(0)
    cv2.destroyAllWindows()
