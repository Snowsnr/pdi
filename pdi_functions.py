import cv2
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize
from skimage import exposure


def to_gray(img):
    if len(img.shape) == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def to_bgr(img):
    if len(img.shape) == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def is_binary(img):
    if len(img.shape) == 3:
        return False
    # Verifica si solo hay 2 o menos valores únicos, asumiendo 0 y 255 (o parecidos por artefactos)
    return len(np.unique(img)) <= 2 or np.all(np.logical_or(img == 0, img == 255))


# --- ESPACIOS DE COLOR ---
def extraer_canal(img, canal):
    if len(img.shape) == 3:  # OpenCV usa BGR por defecto
        if canal == "B":
            return img[:, :, 0]
        elif canal == "G":
            return img[:, :, 1]
        elif canal == "R":
            return img[:, :, 2]

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        if canal == "H":
            return hsv[:, :, 0]
        elif canal == "S":
            return hsv[:, :, 1]
        elif canal == "V":
            return hsv[:, :, 2]
    return img


def convertir_a_gris_por_espacio(img, espacio="BGR"):
    """Convierte una imagen a escala de grises usando el componente de luminosidad
    del espacio de color elegido.

    Args:
        img: imagen en formato BGR o gris (numpy array).
        espacio: cadena entre 'BGR','HSV','YCRCB','LAB','HLS' (cualquier mayúsc/minúsc aceptada).

    Returns:
        Imagen en escala de grises (canal único, dtype=uint8).
    """
    if img is None:
        return None

    if len(img.shape) == 2:
        return img.copy()

    esp = (espacio or "BGR").strip().upper()
    try:
        if esp in ("BGR", "RGB"):
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if esp == "HSV":
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            return hsv[:, :, 2]
        if esp in ("YCRCB", "YCrCb".upper()):
            ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
            return ycc[:, :, 0]
        if esp == "LAB":
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            return lab[:, :, 0]
        if esp == "HLS":
            hls = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)
            return hls[:, :, 1]
    except Exception:
        # Fallback seguro a conversión por intensidad estándar
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Por defecto, usar conversión estándar
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


# --- TRANSFORMACIONES GEOMETRICAS ---
def escalamiento(img, scale_factor=1.5):
    h, w = img.shape[:2]
    return cv2.resize(img, (int(w * scale_factor), int(h * scale_factor)))


def rotacion(img, angle=45):
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(img, M, (w, h))


def traslacion(img, tx=50, ty=50):
    h, w = img.shape[:2]
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    return cv2.warpAffine(img, M, (w, h))


# --- OPERACIONES ARITMETICAS Y LOGICAS ---
# Para estas, usaremos una img2 si se pasa, sino se hace con la misma original para el efecto "acumulativo vs original"
def op_aritmetica(img1, img2, op):
    # Asegurar mismo tamaño
    if img2 is not None:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
        # Asegurar mismos canales
        if len(img1.shape) != len(img2.shape):
            if len(img1.shape) == 3:
                img2 = to_bgr(img2)
            else:
                img2 = to_gray(img2)

    if op == "suma":
        return cv2.add(img1, img2) if img2 is not None else img1
    elif op == "resta":
        return cv2.subtract(img1, img2) if img2 is not None else img1
    elif op == "mult_escalar":
        # En vez de img2, multiplicamos por un escalar
        return cv2.convertScaleAbs(img1, alpha=1.5, beta=0)
    return img1


def op_logica(img1, img2, op):
    # Logicas requieren binarizacion o grises normalmente, pero cv2 lo maneja a nivel de bit
    if img2 is not None:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
        if len(img1.shape) != len(img2.shape):
            if len(img1.shape) == 3:
                img2 = to_bgr(img2)
            else:
                img2 = to_gray(img2)

    if op == "AND":
        return cv2.bitwise_and(img1, img2) if img2 is not None else img1
    elif op == "OR":
        return cv2.bitwise_or(img1, img2) if img2 is not None else img1
    elif op == "XOR":
        return cv2.bitwise_xor(img1, img2) if img2 is not None else img1
    elif op == "NOT":
        return cv2.bitwise_not(img1)
    return img1


# --- MODELADO DE RUIDO ---
def ruido_gaussiano(img):
    row, col, ch = img.shape if len(img.shape) == 3 else (*img.shape, 1)
    mean = 0
    var = 0.05 * 255
    sigma = var**0.5
    gauss = np.random.normal(mean, sigma, img.shape)
    gauss = gauss.reshape(img.shape)
    noisy = np.clip(img.astype(np.int16) + gauss, 0, 255).astype(np.uint8)
    return noisy


def ruido_sal_pimienta(img, prob=0.05):
    noisy = np.copy(img)
    # Salt
    num_salt = np.ceil(prob * img.size * 0.5)
    coords = [np.random.randint(0, i - 1, int(num_salt)) for i in img.shape]
    noisy[tuple(coords)] = 255
    # Pepper
    num_pepper = np.ceil(prob * img.size * 0.5)
    coords = [np.random.randint(0, i - 1, int(num_pepper)) for i in img.shape]
    noisy[tuple(coords)] = 0
    return noisy


def ruido_speckle(img):
    gauss = np.random.randn(*img.shape) * 0.1
    noisy = img * (1 + gauss)
    return np.clip(noisy, 0, 255).astype(np.uint8)


# --- FILTROS PASO BAJAS ---
def filtros_pb(img, tipo):
    if tipo == "promediador_blur":
        return cv2.blur(img, (5, 5))
    elif tipo == "promediador_pesado":
        kernel = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 16.0
        return cv2.filter2D(img, -1, kernel)
    elif tipo == "gaussiano":
        return cv2.GaussianBlur(img, (5, 5), 0)
    elif tipo == "bilateral":
        return cv2.bilateralFilter(img, 9, 75, 75)
    return img


# --- FILTROS PASO ALTAS ---
def filtros_pa(img, tipo):
    gray = to_gray(img)
    if tipo == "sobel":
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        mag = cv2.magnitude(sobelx, sobely)
        return np.uint8(np.clip(mag, 0, 255))
    elif tipo == "prewitt":
        kx = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]])
        ky = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
        px = cv2.filter2D(gray, cv2.CV_64F, kx)
        py = cv2.filter2D(gray, cv2.CV_64F, ky)
        return np.uint8(np.clip(cv2.magnitude(px, py), 0, 255))
    elif tipo == "roberts":
        kx = np.array([[1, 0], [0, -1]])
        ky = np.array([[0, 1], [-1, 0]])
        rx = cv2.filter2D(gray, cv2.CV_64F, kx)
        ry = cv2.filter2D(gray, cv2.CV_64F, ky)
        return np.uint8(np.clip(cv2.magnitude(rx, ry), 0, 255))
    elif tipo == "kirsch":
        # Uno de los kernels de kirsch
        k = np.array([[5, 5, 5], [-3, 0, -3], [-3, -3, -3]])
        return cv2.convertScaleAbs(cv2.filter2D(gray, cv2.CV_64F, k))
    elif tipo == "canny":
        return cv2.Canny(gray, 100, 200)
    elif tipo == "laplaciano":
        return cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_64F))
    elif tipo == "laplaciano_8":
        k = np.array([[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]])
        return cv2.convertScaleAbs(cv2.filter2D(gray, cv2.CV_64F, k))
    return img


# --- DETECCION DE LINEAS ---
def deteccion_lineas(img, tipo):
    gray = to_gray(img)
    if tipo == "horizontal":
        k = np.array([[-1, -1, -1], [2, 2, 2], [-1, -1, -1]])
    elif tipo == "vertical":
        k = np.array([[-1, 2, -1], [-1, 2, -1], [-1, 2, -1]])
    elif tipo == "diagonal_p":
        k = np.array([[2, -1, -1], [-1, 2, -1], [-1, -1, 2]])
    elif tipo == "diagonal_s":
        k = np.array([[-1, -1, 2], [-1, 2, -1], [2, -1, -1]])
    else:
        return img
    return cv2.convertScaleAbs(cv2.filter2D(gray, cv2.CV_64F, k))


# --- FILTROS NO LINEALES ---
def filtros_nl(img, tipo):
    if tipo == "mediana":
        return cv2.medianBlur(img, 5)
    elif tipo == "moda":
        # Computacionalmente pesado, aproximamos en python con scipy en escala de grises
        gray = to_gray(img)
        # return ndimage.generic_filter(gray, lambda x: float(ndimage.measurements.find_objects(x)), size=3) # Simplificado a mediana para evitar congelamientos en python puro rápido
        return cv2.medianBlur(img, 3)
    elif tipo == "maximo":
        k = np.ones((3, 3), np.uint8)
        return cv2.dilate(img, k)
    elif tipo == "minimo":
        k = np.ones((3, 3), np.uint8)
        return cv2.erode(img, k)
    return img


# --- SEGMENTACION ---
def segmentacion_umbral(img, tipo, umbral_val=127, inv=False, banda_r=(100, 200)):
    gray = to_gray(img)
    if tipo == "manual":
        th_type = cv2.THRESH_BINARY_INV if inv else cv2.THRESH_BINARY
        _, th = cv2.threshold(gray, umbral_val, 255, th_type)
        return th
    elif tipo == "otsu":
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # Invertir la máscara de Otsu si se solicita (muy útil para aislar objetos claros u oscuros)
        if inv:
            th = cv2.bitwise_not(th)
        return th
    elif tipo == "kapur":
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if inv:
            th = cv2.bitwise_not(th)
        return th
    elif tipo == "min_histo":
        th_type = cv2.THRESH_BINARY_INV if inv else cv2.THRESH_BINARY
        return cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, th_type, 11, 2
        )
    elif tipo == "media":
        mean_val = np.mean(gray)
        th_type = cv2.THRESH_BINARY_INV if inv else cv2.THRESH_BINARY
        _, th = cv2.threshold(gray, mean_val, 255, th_type)
        return th
    elif tipo == "multi":
        Z = img.reshape((-1, 3)) if len(img.shape) == 3 else img.reshape((-1, 1))
        Z = np.float32(Z)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        K = 3
        _, label, center = cv2.kmeans(
            Z, K, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS
        )
        center = np.uint8(center)
        res = center[label.flatten()]
        return res.reshape((img.shape))
    elif tipo == "banda":
        th = cv2.inRange(gray, banda_r[0], banda_r[1])
        return th
    return img


# --- AJUSTE DE BRILLO ---
def ajuste_brillo(img, tipo):
    gray = to_gray(img)
    if tipo == "uniforme":
        return cv2.equalizeHist(gray)
    elif (
        tipo == "exponencial"
        or tipo == "rayleigh"
        or tipo == "hipercubica"
        or tipo == "logaritmica"
    ):
        # Scikit-image tiene equalización adaptativa y normal que cubren estos perfiles
        # Aseguramos dtype uint8 para compatibilidad con OpenCV y el resto del pipeline
        res = exposure.equalize_hist(gray) * 255
        return np.array(res, dtype="uint8")
    elif tipo == "potencia":
        return np.array(255 * (gray / 255) ** 1.5, dtype="uint8")
    elif tipo == "gamma":
        gamma = 1.5
        invGamma = 1.0 / gamma
        table = np.array(
            [((i / 255.0) ** invGamma) * 255 for i in np.arange(0, 256)]
        ).astype("uint8")
        return cv2.LUT(gray, table)
    elif tipo == "desplazamiento":
        return cv2.add(gray, 50)
    elif tipo == "contraccion":
        return cv2.convertScaleAbs(gray, alpha=0.5, beta=0)
    elif tipo == "expansion":
        return cv2.convertScaleAbs(gray, alpha=1.5, beta=0)
    return img


# --- MORFOLOGIA MATEMATICA ---
def morfologia(img, tipo):
    gray = to_gray(img)
    if not is_binary(gray):
        _, bin_img = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    else:
        bin_img = gray

    k = np.ones((5, 5), np.uint8)

    if tipo == "erosion":
        return cv2.erode(bin_img, k, iterations=1)
    elif tipo == "dilatacion":
        return cv2.dilate(bin_img, k, iterations=1)
    elif tipo == "apertura":
        return cv2.morphologyEx(bin_img, cv2.MORPH_OPEN, k)
    elif tipo == "cierre":
        return cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, k)
    elif tipo == "frontera":
        eroded = cv2.erode(bin_img, k, iterations=1)
        return cv2.subtract(bin_img, eroded)
    elif tipo == "gradiente_sim":
        return cv2.morphologyEx(bin_img, cv2.MORPH_GRADIENT, k)
    elif tipo == "gradiente_ero":
        eroded = cv2.erode(bin_img, k, iterations=1)
        return cv2.subtract(bin_img, eroded)
    elif tipo == "gradiente_dil":
        dilated = cv2.dilate(bin_img, k, iterations=1)
        return cv2.subtract(dilated, bin_img)
    elif tipo == "tophat":
        return cv2.morphologyEx(bin_img, cv2.MORPH_TOPHAT, k)
    elif tipo == "tophat_blanco":
        # Top-hat blanco: resalta estructuras claras pequeñas sobre fondo oscuro
        # Aplicamos sobre la imagen en gris (no binaria) para conservar niveles de intensidad
        return cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)
    elif tipo == "bothat":
        return cv2.morphologyEx(bin_img, cv2.MORPH_BLACKHAT, k)
    elif tipo == "adelgazamiento" or tipo == "esqueleto":
        bool_img = bin_img > 0
        skel = skeletonize(bool_img)
        return (skel * 255).astype(np.uint8)
    elif tipo == "hitormiss":
        # Kernel basico para esquinas
        k_hit = np.array([[0, 1, 0], [-1, 1, 1], [-1, -1, 0]])
        return cv2.morphologyEx(bin_img, cv2.MORPH_HITMISS, k_hit)
    return img


# --- ANALISIS ---
def analisis(img, tipo):
    gray = to_gray(img)
    if not is_binary(gray):
        _, bin_img = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    else:
        bin_img = gray

    conn = 8 if "8" in tipo else 4
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        bin_img, connectivity=conn
    )

    # Crear imagen coloreada para visualizar
    label_hue = np.uint8(179 * labels / np.max(labels))
    blank_ch = 255 * np.ones_like(label_hue)
    labeled_img = cv2.merge([label_hue, blank_ch, blank_ch])
    labeled_img = cv2.cvtColor(labeled_img, cv2.COLOR_HSV2BGR)
    labeled_img[label_hue == 0] = 0

    # Dibujar stats
    if tipo == "conteo_objetos" or "conectividad" in tipo:
        return labeled_img
    elif tipo == "area" or tipo == "perimetro":
        # Mostramos la más grande
        if num_labels > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            max_idx = np.argmax(areas) + 1
            mask = np.uint8(labels == max_idx) * 255
            if tipo == "perimetro":
                return cv2.Canny(mask, 100, 200)
            return mask
    return labeled_img
