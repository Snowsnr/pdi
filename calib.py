import cv2

# Cambia el nombre por la imagen que vaya a calibrar ('3478.jpg' o '2236.jpg')
img = cv2.imread("28.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Umbralización adaptativa para que funcione en ambos tipos de iluminación
thresh = cv2.adaptiveThreshold(
    gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 3
)
contornos, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)


def click_evento(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        for cnt in contornos:
            # Verifica si el clic (x,y) está dentro del contorno
            if cv2.pointPolygonTest(cnt, (x, y), False) >= 0:
                area = cv2.contourArea(cnt)
                print(f"Área del contorno: {area} px")

                # Dibuja el contorno en verde para confirmar visualmente
                temp = img.copy()
                cv2.drawContours(temp, [cnt], -1, (0, 255, 0), 2)
                cv2.imshow("Calibrador", temp)
                break


cv2.imshow("Calibrador", img)
cv2.setMouseCallback("Calibrador", click_evento)

print(
    "Haz clic sobre un espermatozoide. Presiona cualquier tecla en la ventana para salir."
)
cv2.waitKey(0)
cv2.destroyAllWindows()
