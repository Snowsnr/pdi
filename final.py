import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


class SegmentacionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Mini Reto Segmentación - PDI")
        self.root.geometry("800x700")

        # --- Datos del Proyecto ---
        self.img_path = "imagen_prueba.jpg"
        self.setup_main_screen()

    def setup_main_screen(self):
        """Pantalla principal con metadatos e imagen original"""
        # Limpiar ventana si es necesario
        for widget in self.root.winfo_children():
            widget.destroy()

        # Encabezados
        header_frame = tk.Frame(self.root)
        header_frame.pack(pady=20)

        tk.Label(
            header_frame,
            text="Procesamiento Digital de Imágenes 4BM2",
            font=("Arial", 16, "bold"),
        ).pack()
        tk.Label(header_frame, text="Mini reto segmentación", font=("Arial", 14)).pack()
        tk.Label(
            header_frame,
            text="Diego Reyes Salazar | Elliot Etian Frías Aparicio",
            font=("Arial", 12, "italic"),
        ).pack()

        # Mostrar imagen de prueba
        try:
            img_bgr = cv2.imread(self.img_path)
            if img_bgr is None:
                raise FileNotFoundError

            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(img_rgb)
            # Redimensionar para que quepa en la interfaz
            img_pil.thumbnail((400, 400))
            self.tk_img = ImageTk.PhotoImage(img_pil)

            img_label = tk.Label(self.root, image=self.tk_img)
            img_label.pack(pady=10)
        except Exception:
            tk.Label(
                self.root, text="Error: No se encontró 'imagen_prueba.jpg'", fg="red"
            ).pack()

        # Botón Segmentar
        btn_segmentar = ttk.Button(
            self.root, text="Segmentar", command=self.show_results
        )
        btn_segmentar.pack(pady=20)

    def process_image(self):
        """Lógica de procesamiento de tu código original"""
        img_bgr = cv2.imread(self.img_path)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        H, S, V = cv2.split(img_hsv)

        # Umbralización
        umbral_S = 80
        _, mask_S = cv2.threshold(S, umbral_S, 255, cv2.THRESH_BINARY_INV)

        # Componentes conexas
        num_etiquetas, etiquetas, stats, _ = cv2.connectedComponentsWithStats(
            mask_S, connectivity=8
        )
        mascara_mosca = np.zeros_like(mask_S, dtype=np.uint8)

        if num_etiquetas > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            etiqueta_mas_grande = 1 + np.argmax(areas)
            mascara_mosca[etiquetas == etiqueta_mas_grande] = 255

        # Resultados finales
        perimetro = cv2.Canny(mascara_mosca, 100, 200)
        segmented = cv2.bitwise_and(img_bgr, img_bgr, mask=mascara_mosca)

        contours_img = img_bgr.copy()
        contours, _ = cv2.findContours(
            mascara_mosca, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(contours_img, contours, -1, (0, 0, 255), 2)

        return {
            "original": img_rgb,
            "S": S,
            "mask_S": mask_S,
            "mascara_mosca": mascara_mosca,
            "perimetro": perimetro,
            "segmented": cv2.cvtColor(segmented, cv2.COLOR_BGR2RGB),
            "contours": cv2.cvtColor(contours_img, cv2.COLOR_BGR2RGB),
        }

    def show_results(self):
        """Pantalla de Resultados Unificada"""
        res = self.process_image()

        new_win = tk.Toplevel(self.root)
        new_win.title("Resultados y Paso a Paso de Segmentación")
        new_win.geometry("1200x800")

        tk.Label(
            new_win,
            text="Flujo de Procesamiento y Resultados",
            font=("Arial", 16, "bold"),
        ).pack(pady=10)

        # Crear una sola figura con 2 filas
        fig = plt.figure(figsize=(14, 8))

        # Fila 1: Paso a paso (4 imágenes)
        ax1 = fig.add_subplot(2, 4, 1)
        ax1.imshow(res["original"])
        ax1.set_title("1. Original")
        ax1.axis("off")

        ax2 = fig.add_subplot(2, 4, 2)
        ax2.imshow(res["S"], cmap="gray")
        ax2.set_title("2. Canal S")
        ax2.axis("off")

        ax3 = fig.add_subplot(2, 4, 3)
        ax3.imshow(res["mask_S"], cmap="gray")
        ax3.set_title("3. Umbral S < 80")
        ax3.axis("off")

        ax4 = fig.add_subplot(2, 4, 4)
        ax4.imshow(res["mascara_mosca"], cmap="gray")
        ax4.set_title("4. Eliminar Ruido")
        ax4.axis("off")

        # Fila 2: Resultados finales (3 imágenes centradas)
        ax5 = fig.add_subplot(2, 3, 4)
        ax5.imshow(res["segmented"])
        ax5.set_title("Mosca Segmentada")
        ax5.axis("off")

        ax6 = fig.add_subplot(2, 3, 5)
        ax6.imshow(res["contours"])
        ax6.set_title("Contornos")
        ax6.axis("off")

        ax7 = fig.add_subplot(2, 3, 6)
        ax7.imshow(res["perimetro"], cmap="gray")
        ax7.set_title("Perímetro (Canny)")
        ax7.axis("off")

        plt.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=new_win)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)


if __name__ == "__main__":
    root = tk.Tk()
    app = SegmentacionApp(root)
    root.mainloop()
