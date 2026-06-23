import customtkinter as ctk
from tkinter import filedialog, messagebox, ttk
from PIL import Image
import cv2
import importlib
import numpy as np
import os
import sys

# --- IMPORTACIÓN DINÁMICA DE SCRIPTS (Para Modo Clínico) ---
sys.path.append(os.path.dirname(os.path.abspath(__file__)))


def dummy_analisis(ruta):
    img = cv2.imread(ruta)
    return 0, [], img


analizar_2236 = dummy_analisis
analizar_28 = dummy_analisis
analizar_3478 = dummy_analisis

try:
    mod_2236 = importlib.import_module("2236")
    analizar_2236 = mod_2236.analizar_espermas_2236
except Exception as e:
    print(f"Advertencia: No se pudo cargar 2236.py ({e})")

try:
    mod_28 = importlib.import_module("28")
    analizar_28 = mod_28.analizar_espermas_2236
except Exception as e:
    print(f"Advertencia: No se pudo cargar 28.py ({e})")

try:
    mod_3478 = importlib.import_module("3478")
    analizar_3478 = mod_3478.analizar_conteo_3478
except Exception as e:
    print(f"Advertencia: No se pudo cargar 3478.py ({e})")


# --- CONFIGURACIÓN DE LA INTERFAZ ---
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


class AppClinica(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("GametCounter")
        self.geometry("1300x800")

        # TÍTULO PRINCIPAL DE LA APP
        self.lbl_main_title = ctk.CTkLabel(
            self, 
            text="Herramienta para Detección de Gametos Masculinos por medio del Análisis de Microfotografías", 
            font=ctk.CTkFont(size=24, weight="bold")
        )
        self.lbl_main_title.pack(pady=(20, 5), padx=20)

        # PESTAÑAS PRINCIPALES
        self.tabs = ctk.CTkTabview(self)
        self.tabs.pack(fill="both", expand=True, padx=10, pady=10)

        self.tab_clinico = self.tabs.add("Modo General")
        self.tab_cientifico = self.tabs.add("Modo Avanzado")
        self.tabs.set("Modo General")

        # Variables MODO CLÍNICO
        self.ruta_imagen_actual = None
        self.img_original_cv = None
        self.img_proc_cv = None
        self.metricas_actuales = []
        self.conteo_actual = 0

        # Variables MODO CIENTÍFICO (Línea de Tiempo PDI)
        self.ruta_cientifica_actual = None
        self.historial_pdi = []  # Lista de dicts: [{"nombre": str, "imagen": cv2.Mat}]
        self.paso_actual_index = -1

        # Construcción de las UIs
        self._crear_panel_clinico()
        self._crear_panel_cientifico()

    # =========================================================
    #                    MODO CLÍNICO
    # =========================================================
    def _crear_panel_clinico(self):
        self.tab_clinico.grid_columnconfigure(1, weight=1)
        self.tab_clinico.grid_rowconfigure(0, weight=1)

        # CONTROLES IZQUIERDA
        self.frame_controles = ctk.CTkFrame(
            self.tab_clinico, width=300, corner_radius=10
        )
        self.frame_controles.grid(row=0, column=0, padx=15, pady=15, sticky="nsew")

        self.lbl_titulo = ctk.CTkLabel(
            self.frame_controles,
            text="Controles de Análisis",
            font=ctk.CTkFont(size=20, weight="bold"),
        )
        self.lbl_titulo.grid(row=0, column=0, padx=20, pady=(20, 20))

        self.btn_cargar = ctk.CTkButton(
            self.frame_controles,
            text="Importar Muestra Fotográfica",
            command=self.cargar_imagen,
        )
        self.btn_cargar.grid(row=1, column=0, padx=20, pady=10, sticky="ew")

        self.lbl_escenario = ctk.CTkLabel(
            self.frame_controles,
            text="Tipo de Muestra Clínica:",
            font=ctk.CTkFont(weight="bold"),
        )
        self.lbl_escenario.grid(row=2, column=0, padx=20, pady=(15, 5), sticky="w")

        self.opcion_escenario = ctk.StringVar(value="2236")
        self.rb_opcion_a = ctk.CTkRadioButton(
            self.frame_controles,
            text="Muestra con Zoom Alto\n(Gametos Masculinos Grandes)",
            variable=self.opcion_escenario,
            value="2236",
        )
        self.rb_opcion_a.grid(row=3, column=0, padx=20, pady=5, sticky="w")

        self.rb_opcion_b = ctk.CTkRadioButton(
            self.frame_controles,
            text="Muestra con Zoom Bajo\n(Gametos Masculinos Pequeños)",
            variable=self.opcion_escenario,
            value="28",
        )
        self.rb_opcion_b.grid(row=4, column=0, padx=20, pady=5, sticky="w")

        self.rb_opcion_c = ctk.CTkRadioButton(
            self.frame_controles,
            text="Muestra con Mucho Ruido\n(Fondo Texturizado o Sucio)",
            variable=self.opcion_escenario,
            value="3478",
        )
        self.rb_opcion_c.grid(row=5, column=0, padx=20, pady=5, sticky="w")

        self.btn_ejecutar = ctk.CTkButton(
            self.frame_controles,
            text="Procesar Muestra Clínica",
            fg_color="#2B8C52",
            hover_color="#1F663B",
            command=self.ejecutar_analisis,
        )
        self.btn_ejecutar.grid(row=6, column=0, padx=20, pady=(40, 20), sticky="ew")

        self.frame_conteo = ctk.CTkFrame(
            self.frame_controles, corner_radius=10, fg_color="#2b2b2b"
        )
        self.frame_conteo.grid(row=7, column=0, padx=20, pady=20, sticky="ew")
        self.lbl_conteo_tit = ctk.CTkLabel(
            self.frame_conteo, text="Conteo Total", font=ctk.CTkFont(size=16)
        )
        self.lbl_conteo_tit.pack(pady=(10, 0))
        self.lbl_conteo_val = ctk.CTkLabel(
            self.frame_conteo,
            text="--",
            font=ctk.CTkFont(size=40, weight="bold"),
            text_color="#4da6ff",
        )
        self.lbl_conteo_val.pack(pady=(0, 10))

        self.btn_guardar_clinico = ctk.CTkButton(
            self.frame_controles,
            text="💾 Guardar Resultado",
            fg_color="#0066cc",
            hover_color="#004c99",
            command=self.guardar_imagen_clinico,
        )
        self.btn_guardar_clinico.grid(row=8, column=0, padx=20, pady=(0, 20), sticky="ew")

        # VISUALIZACIÓN DERECHA
        self.frame_derecho = ctk.CTkFrame(self.tab_clinico, corner_radius=10)
        self.frame_derecho.grid(row=0, column=1, padx=(0, 15), pady=15, sticky="nsew")
        self.frame_derecho.grid_rowconfigure(0, weight=3)
        self.frame_derecho.grid_rowconfigure(1, weight=1)

        self.frame_imagenes = ctk.CTkFrame(self.frame_derecho, fg_color="transparent")
        self.frame_imagenes.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        self.frame_imagenes.grid_columnconfigure((0, 1), weight=1)
        self.frame_imagenes.grid_rowconfigure(1, weight=1)

        self.lbl_tit_orig = ctk.CTkLabel(
            self.frame_imagenes,
            text="Fotografía Original",
            font=ctk.CTkFont(weight="bold"),
        )
        self.lbl_tit_orig.grid(row=0, column=0, pady=5)
        self.lbl_tit_proc = ctk.CTkLabel(
            self.frame_imagenes,
            text="Visualización de Elementos Detectados",
            font=ctk.CTkFont(weight="bold"),
        )
        self.lbl_tit_proc.grid(row=0, column=1, pady=5)

        self.lbl_img_orig = ctk.CTkLabel(
            self.frame_imagenes,
            text="[Sin Imagen]",
            fg_color="black",
            width=350,
            height=300,
        )
        self.lbl_img_orig.grid(row=1, column=0, padx=10, pady=5, sticky="nsew")

        self.lbl_img_proc = ctk.CTkLabel(
            self.frame_imagenes,
            text="[Sin Resultado]",
            fg_color="black",
            width=350,
            height=300,
        )
        self.lbl_img_proc.grid(row=1, column=1, padx=10, pady=5, sticky="nsew")

        # TABLA DE RESULTADOS
        self.frame_tabla = ctk.CTkFrame(self.frame_derecho, corner_radius=10)
        self.frame_tabla.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 10))
        self.frame_tabla.grid_rowconfigure(1, weight=1)
        self.frame_tabla.grid_columnconfigure(0, weight=1)

        self.lbl_tit_tabla = ctk.CTkLabel(
            self.frame_tabla,
            text="Desglose por Gameto Masculino (Morfología y Geometría)",
            font=ctk.CTkFont(weight="bold"),
        )
        self.lbl_tit_tabla.grid(row=0, column=0, pady=5, sticky="w", padx=10)

        style = ttk.Style()
        style.theme_use("default")
        style.configure(
            "Treeview",
            background="#2a2d2e",
            foreground="white",
            rowheight=25,
            fieldbackground="#343638",
            bordercolor="#343638",
            borderwidth=0,
        )
        style.map("Treeview", background=[("selected", "#22559b")])
        style.configure(
            "Treeview.Heading", background="#565b5e", foreground="white", relief="flat"
        )
        style.map("Treeview.Heading", background=[("active", "#3484F0")])

        columnas = ("id", "area", "aspect_ratio", "anomalia")
        self.tabla = ttk.Treeview(self.frame_tabla, columns=columnas, show="headings")
        self.tabla.heading("id", text="Gameto Masculino #")
        self.tabla.heading("area", text="Tamaño de la Cabeza")
        self.tabla.heading("aspect_ratio", text="Simetría de la Forma")
        self.tabla.heading("anomalia", text="Diagnóstico de Forma")

        self.tabla.column("id", width=50, anchor="center")
        self.tabla.column("area", width=120, anchor="center")
        self.tabla.column("aspect_ratio", width=150, anchor="center")
        self.tabla.column("anomalia", width=150, anchor="center")

        self.tabla.grid(row=1, column=0, sticky="nsew", padx=10, pady=5)

        scrollbar = ttk.Scrollbar(
            self.frame_tabla, orient="vertical", command=self.tabla.yview
        )
        self.tabla.configure(yscroll=scrollbar.set)
        scrollbar.grid(row=1, column=1, sticky="ns", pady=5)

    def cargar_imagen(self):
        ruta = filedialog.askopenfilename(
            title="Seleccione una imagen clínica",
            filetypes=(
                ("Imágenes", "*.jpg *.jpeg *.png *.bmp"),
                ("Todos los archivos", "*.*"),
            ),
        )
        if ruta:
            img_cargada = cv2.imread(ruta)
            if img_cargada is None:
                messagebox.showerror("Error de Archivo", "No se pudo leer la imagen. El archivo puede estar corrupto o tener un formato no válido.")
                return
            self.ruta_imagen_actual = ruta
            self.img_original_cv = img_cargada
            self._mostrar_imagen(self.img_original_cv, self.lbl_img_orig)
            self.lbl_img_proc.configure(text="[Pendiente de Análisis]", image="")
            self.lbl_conteo_val.configure(text="--")
            self._limpiar_tabla()

    def _mostrar_imagen(self, img_cv, label_widget, target_w=380, target_h=320):
        if img_cv is None:
            return

        if len(img_cv.shape) == 2:  # Si es imagen binarizada o en grises (1 canal)
            img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_GRAY2RGB)
        else:
            img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)

        img_pil = Image.fromarray(img_rgb)

        ratio = min(target_w / img_pil.width, target_h / img_pil.height)
        new_size = (int(img_pil.width * ratio), int(img_pil.height * ratio))

        img_ctk = ctk.CTkImage(light_image=img_pil, dark_image=img_pil, size=new_size)
        label_widget.configure(image=img_ctk, text="")

    def _limpiar_tabla(self):
        for item in self.tabla.get_children():
            self.tabla.delete(item)

    def ejecutar_analisis(self):
        if not self.ruta_imagen_actual:
            messagebox.showwarning(
                "Falta de Datos",
                "Por favor, cargue una imagen clínica antes de ejecutar el análisis.",
            )
            return

        escenario = self.opcion_escenario.get()
        print(f"Ejecutando Análisis con Algoritmo: {escenario}.py")

        try:
            conteo = 0
            metricas = []
            img_resultado = None

            if escenario == "2236":
                conteo, metricas, img_resultado = analizar_2236(self.ruta_imagen_actual)
            elif escenario == "28":
                conteo, metricas, img_resultado = analizar_28(self.ruta_imagen_actual)
            elif escenario == "3478":
                conteo, metricas, img_resultado = analizar_3478(self.ruta_imagen_actual)

            if img_resultado is None:
                messagebox.showerror("Error de Procesamiento", "El análisis falló y no se generó una imagen de resultado válida.")
                return

            self.img_proc_cv = img_resultado
            self.metricas_actuales = metricas
            self.conteo_actual = conteo
            
            self.lbl_conteo_val.configure(text=str(conteo))
            self._mostrar_imagen(img_resultado, self.lbl_img_proc)

            self._limpiar_tabla()
            for idx, m in enumerate(metricas):
                _id = m.get("id", idx + 1)
                _area = m.get("area", "--")
                _aspect = m.get("aspect_ratio", "--")
                _forma = m.get("forma", "Indet.")
                self.tabla.insert("", "end", values=(_id, _area, _aspect, _forma))

        except Exception as e:
            messagebox.showerror(
                "Error en el Algoritmo", f"Ocurrió un error al procesar la imagen:\n{e}"
            )

    # =========================================================
    #                   MODO CIENTÍFICO (AVANZADO)
    # =========================================================
    def _crear_panel_cientifico(self):
        self.tab_cientifico.grid_columnconfigure(1, weight=1)
        self.tab_cientifico.grid_rowconfigure(0, weight=1)

        # 1. PANEL FILTROS (IZQUIERDA)
        self.frame_filtros = ctk.CTkFrame(self.tab_cientifico, width=280)
        self.frame_filtros.grid(row=0, column=0, sticky="nsew", padx=10, pady=10)
        self.frame_filtros.grid_rowconfigure(5, weight=1)

        self.btn_cargar_cientifico = ctk.CTkButton(
            self.frame_filtros,
            text="Importar muestra fotográfica",
            command=self.cargar_imagen_cientifico,
        )
        self.btn_cargar_cientifico.grid(row=0, column=0, pady=20, padx=20, sticky="ew")

        ctk.CTkLabel(
            self.frame_filtros, text="Técnica de PDI:", font=ctk.CTkFont(weight="bold")
        ).grid(row=1, column=0, pady=(10, 0), padx=20, sticky="w")

        self.var_filtro = ctk.StringVar(value="Escala de Grises (Quitar color)")
        filtros = [
            "Escala de Grises (Quitar color)",
            "Desenfoque Gaussiano (Suavizar ruido general)",
            "Desenfoque Bilateral (Suavizar cuidando bordes)",
            "Umbral Adaptativo (Binarizar / Ajuste de luz local)",
            "Umbral Otsu (Binarizar automático global)",
            "Apertura Morfológica (Limpiar impurezas residuales)",
            "Contornos Canny (Detección de siluetas finas)",
            "Buscar Contornos (Dibujar límites geométricos)",
        ]
        self.drop_filtros = ctk.CTkOptionMenu(
            self.frame_filtros,
            values=filtros,
            variable=self.var_filtro,
            command=self.actualizar_controles_cientificos,
        )
        self.drop_filtros.grid(row=2, column=0, pady=10, padx=20, sticky="ew")

        self.frame_parametros = ctk.CTkFrame(self.frame_filtros, fg_color="transparent")
        self.frame_parametros.grid(row=3, column=0, pady=10, padx=10, sticky="nsew")

        self.btn_aplicar = ctk.CTkButton(
            self.frame_filtros,
            text="Aplicar y Avanzar Paso",
            fg_color="#B57224",
            hover_color="#8c522b",
            command=self.aplicar_filtro,
        )
        self.btn_aplicar.grid(row=4, column=0, pady=(20, 10), padx=20, sticky="ew")

        self.btn_glosario = ctk.CTkButton(
            self.frame_filtros,
            text="Glosario de Términos",
            fg_color="#335c81",
            hover_color="#1d3d5a",
            command=self.mostrar_glosario,
        )
        self.btn_glosario.grid(row=5, column=0, pady=(0, 10), padx=20, sticky="ew")

        self.btn_histograma = ctk.CTkButton(
            self.frame_filtros,
            text="📊 Ver Histograma Actual",
            fg_color="#5a3381",
            hover_color="#3a1d5a",
            command=self.mostrar_histograma,
        )
        self.btn_histograma.grid(row=6, column=0, pady=(0, 10), padx=20, sticky="ew")

        self.btn_guardar_cientifico = ctk.CTkButton(
            self.frame_filtros,
            text="💾 Guardar Paso Actual",
            fg_color="#0066cc",
            hover_color="#004c99",
            command=self.guardar_imagen_cientifico,
        )
        self.btn_guardar_cientifico.grid(row=7, column=0, pady=(0, 20), padx=20, sticky="ew")

        self.actualizar_controles_cientificos("Escala de Grises (Quitar color)")

        # 2. PANEL VISUALIZADOR (CENTRO)
        self.frame_vis_cientifico = ctk.CTkFrame(self.tab_cientifico)
        self.frame_vis_cientifico.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)
        self.frame_vis_cientifico.grid_rowconfigure(1, weight=1)
        self.frame_vis_cientifico.grid_columnconfigure(0, weight=1)

        self.lbl_paso_actual = ctk.CTkLabel(
            self.frame_vis_cientifico,
            text="Línea de Tiempo: Ninguno",
            font=ctk.CTkFont(size=18, weight="bold"),
        )
        self.lbl_paso_actual.grid(row=0, column=0, pady=10)

        self.lbl_img_cientifica = ctk.CTkLabel(
            self.frame_vis_cientifico, text="[Área de Visualización]", fg_color="black"
        )
        self.lbl_img_cientifica.grid(row=1, column=0, padx=10, pady=10, sticky="nsew")

        # 3. PANEL HISTORIAL (DERECHA)
        self.frame_historial = ctk.CTkScrollableFrame(
            self.tab_cientifico, width=250, label_text="Historial de Pasos (Undo)"
        )
        self.frame_historial.grid(row=0, column=2, sticky="nsew", padx=10, pady=10)

    def actualizar_controles_cientificos(self, seleccion):
        for widget in self.frame_parametros.winfo_children():
            widget.destroy()

        self.params_dict = {}
        if (
            seleccion == "Desenfoque Gaussiano (Suavizar ruido general)"
            or seleccion == "Apertura Morfológica (Limpiar impurezas residuales)"
        ):
            ctk.CTkLabel(
                self.frame_parametros,
                text="Fuerza del Filtro (Impar, mayor = más agresivo):",
            ).pack(anchor="w", padx=10)
            s = ctk.CTkSlider(self.frame_parametros, from_=1, to=31, number_of_steps=15)
            s.set(3)
            s.pack(fill="x", padx=10, pady=5)
            self.params_dict["kernel"] = s

            lbl_val = ctk.CTkLabel(self.frame_parametros, text="Valor: 3")
            lbl_val.pack()
            s.configure(
                command=lambda val, l=lbl_val: l.configure(
                    text=f"Valor: {int(val) if int(val) % 2 != 0 else int(val) + 1}"
                )
            )

        elif seleccion == "Umbral Adaptativo (Binarizar / Ajuste de luz local)":
            ctk.CTkLabel(
                self.frame_parametros, text="Área de Iluminación Local (Block Size):"
            ).pack(anchor="w", padx=10)
            s1 = ctk.CTkSlider(
                self.frame_parametros, from_=3, to=51, number_of_steps=24
            )
            s1.set(15)
            s1.pack(fill="x", padx=10, pady=5)
            self.params_dict["block_size"] = s1

            lbl_bs = ctk.CTkLabel(self.frame_parametros, text="BS: 15")
            lbl_bs.pack()
            s1.configure(
                command=lambda val, l=lbl_bs: l.configure(
                    text=f"BS: {int(val) if int(val) % 2 != 0 else int(val) + 1}"
                )
            )

            ctk.CTkLabel(
                self.frame_parametros, text="Sensibilidad a sombras (Constante C):"
            ).pack(anchor="w", padx=10)
            s2 = ctk.CTkSlider(
                self.frame_parametros, from_=-10, to=20, number_of_steps=30
            )
            s2.set(3)
            s2.pack(fill="x", padx=10, pady=5)
            self.params_dict["c"] = s2

            lbl_c = ctk.CTkLabel(self.frame_parametros, text="C: 3")
            lbl_c.pack()
            s2.configure(
                command=lambda val, l=lbl_c: l.configure(text=f"C: {int(val)}")
            )

        elif seleccion == "Desenfoque Bilateral (Suavizar cuidando bordes)":
            ctk.CTkLabel(
                self.frame_parametros, text="Alcance del Suavizado (Diámetro):"
            ).pack(anchor="w", padx=10)
            s = ctk.CTkSlider(self.frame_parametros, from_=1, to=20, number_of_steps=19)
            s.set(9)
            s.pack(fill="x", padx=10, pady=5)
            self.params_dict["d"] = s

            lbl_val = ctk.CTkLabel(self.frame_parametros, text="d: 9")
            lbl_val.pack()
            s.configure(
                command=lambda val, l=lbl_val: l.configure(text=f"d: {int(val)}")
            )

        elif seleccion == "Contornos Canny (Detección de siluetas finas)":
            ctk.CTkLabel(
                self.frame_parametros, text="Umbral Mínimo (Detectar bordes débiles):"
            ).pack(anchor="w", padx=10)
            s1 = ctk.CTkSlider(
                self.frame_parametros, from_=0, to=255, number_of_steps=255
            )
            s1.set(100)
            s1.pack(fill="x", padx=10, pady=5)
            self.params_dict["t1"] = s1

            ctk.CTkLabel(
                self.frame_parametros, text="Umbral Máximo (Exigir bordes fuertes):"
            ).pack(anchor="w", padx=10)
            s2 = ctk.CTkSlider(
                self.frame_parametros, from_=0, to=255, number_of_steps=255
            )
            s2.set(200)
            s2.pack(fill="x", padx=10, pady=5)
            self.params_dict["t2"] = s2

        elif seleccion == "Buscar Contornos (Dibujar límites geométricos)":
            ctk.CTkLabel(
                self.frame_parametros, text="(Traza el límite de los gametos en verde)"
            ).pack(anchor="w", padx=10)

    def cargar_imagen_cientifico(self):
        ruta = filedialog.askopenfilename(
            filetypes=(("Imágenes", "*.jpg *.jpeg *.png *.bmp"), ("Todos", "*.*"))
        )
        if ruta:
            img_original = cv2.imread(ruta)
            if img_original is None:
                messagebox.showerror("Error de Archivo", "No se pudo leer la imagen. El archivo puede estar corrupto o tener un formato no válido.")
                return
            self.ruta_cientifica_actual = ruta
            self.historial_pdi = []
            self._agregar_al_historial("Original", img_original)

    def _agregar_al_historial(self, nombre_paso, img_cv2):
        # Si agregamos un paso desde el pasado, truncamos el futuro alterno
        if self.paso_actual_index < len(self.historial_pdi) - 1:
            self.historial_pdi = self.historial_pdi[: self.paso_actual_index + 1]

        estado = {"nombre": nombre_paso, "imagen": img_cv2.copy()}
        self.historial_pdi.append(estado)
        self.paso_actual_index = len(self.historial_pdi) - 1

        self._refrescar_historial_ui()
        self._renderizar_paso_actual()

    def _refrescar_historial_ui(self):
        for widget in self.frame_historial.winfo_children():
            widget.destroy()

        for i, estado in enumerate(self.historial_pdi):
            color = "#B57224" if i == self.paso_actual_index else "#2b2b2b"
            btn = ctk.CTkButton(
                self.frame_historial,
                text=f"Paso {i}: {estado['nombre']}",
                fg_color=color,
                anchor="w",
                command=lambda idx=i: self._viajar_en_el_tiempo(idx),
            )
            btn.pack(pady=2, fill="x")

    def _viajar_en_el_tiempo(self, idx):
        self.paso_actual_index = idx
        self._refrescar_historial_ui()
        self._renderizar_paso_actual()

    def _renderizar_paso_actual(self):
        if 0 <= self.paso_actual_index < len(self.historial_pdi):
            estado = self.historial_pdi[self.paso_actual_index]
            self.lbl_paso_actual.configure(
                text=f"Viendo Paso: {self.paso_actual_index} - {estado['nombre']}"
            )

            # Renderizamos la imagen en grande (Canvas Científico ~600x500)
            self._mostrar_imagen(
                estado["imagen"], self.lbl_img_cientifica, target_w=650, target_h=550
            )

    def aplicar_filtro(self):
        if self.paso_actual_index < 0:
            messagebox.showwarning("Advertencia", "Cargue una imagen primero.")
            return

        img_actual = self.historial_pdi[self.paso_actual_index]["imagen"]
        filtro = self.var_filtro.get()

        try:
            img_result = None

            if filtro == "Escala de Grises (Quitar color)":
                if len(img_actual.shape) == 3:
                    img_result = cv2.cvtColor(img_actual, cv2.COLOR_BGR2GRAY)
                else:
                    messagebox.showinfo(
                        "Info", "La imagen ya está en 1 canal (Grises)."
                    )
                    return

            elif filtro == "Desenfoque Gaussiano (Suavizar ruido general)":
                k = int(self.params_dict["kernel"].get())
                if k % 2 == 0:
                    k += 1
                img_result = cv2.GaussianBlur(img_actual, (k, k), 0)

            elif filtro == "Umbral Adaptativo (Binarizar / Ajuste de luz local)":
                # Asegurar escala de grises
                if len(img_actual.shape) == 3:
                    img_actual = cv2.cvtColor(img_actual, cv2.COLOR_BGR2GRAY)
                bs = int(self.params_dict["block_size"].get())
                if bs % 2 == 0:
                    bs += 1
                c_val = int(self.params_dict["c"].get())
                img_result = cv2.adaptiveThreshold(
                    img_actual,
                    255,
                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                    cv2.THRESH_BINARY_INV,
                    bs,
                    c_val,
                )

            elif filtro == "Apertura Morfológica (Limpiar impurezas residuales)":
                k = int(self.params_dict["kernel"].get())
                if k % 2 == 0:
                    k += 1
                kernel = np.ones((k, k), np.uint8)
                img_result = cv2.morphologyEx(img_actual, cv2.MORPH_OPEN, kernel)

            elif filtro == "Umbral Otsu (Binarizar automático global)":
                if len(img_actual.shape) == 3:
                    img_actual = cv2.cvtColor(img_actual, cv2.COLOR_BGR2GRAY)
                _, img_result = cv2.threshold(
                    img_actual, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
                )

            elif filtro == "Desenfoque Bilateral (Suavizar cuidando bordes)":
                d = int(self.params_dict["d"].get())
                img_result = cv2.bilateralFilter(img_actual, d, 75, 75)

            elif filtro == "Contornos Canny (Detección de siluetas finas)":
                t1 = int(self.params_dict["t1"].get())
                t2 = int(self.params_dict["t2"].get())
                img_result = cv2.Canny(img_actual, t1, t2)

            elif filtro == "Buscar Contornos (Dibujar límites geométricos)":
                if len(img_actual.shape) == 3:
                    messagebox.showwarning(
                        "Error PDI",
                        "Primero debe aplicar un Umbral (Binarización) o Canny para encontrar contornos.",
                    )
                    return
                contornos, _ = cv2.findContours(
                    img_actual, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                img_result = cv2.cvtColor(img_actual, cv2.COLOR_GRAY2BGR)
                cv2.drawContours(img_result, contornos, -1, (0, 255, 0), 1)

            if img_result is not None:
                self._agregar_al_historial(filtro, img_result)

        except Exception as e:
            messagebox.showerror(
                "Error PDI", f"No se pudo aplicar el filtro {filtro}:\n{e}"
            )

    def mostrar_glosario(self):
        ventana_glosario = ctk.CTkToplevel(self)
        ventana_glosario.title("Glosario de términos")
        ventana_glosario.geometry("550x550")
        # Topmost suele ayudar a que ventanas secundarias no se escondan en Mac
        ventana_glosario.attributes("-topmost", True)

        lbl_titulo = ctk.CTkLabel(
            ventana_glosario,
            text="Glosario de términos",
            font=ctk.CTkFont(size=20, weight="bold"),
        )
        lbl_titulo.pack(pady=15)

        texto_glosario = ctk.CTkTextbox(
            ventana_glosario, wrap="word", corner_radius=10, font=ctk.CTkFont(size=14)
        )
        texto_glosario.pack(fill="both", expand=True, padx=20, pady=(0, 20))

        contenido = """
CONCEPTOS BÁSICOS

• Umbralización (Binarizar): Proceso para convertir una foto a blanco y negro puro. El "Umbral" es la frontera de luz; todo lo más oscuro que el umbral se vuelve negro y lo más claro, blanco. Ayuda a separar la célula del fondo de cristal.

• Kernel (Tamaño de Filtro): Es un recuadro imaginario (matriz) de "N x N" píxeles que recorre la imagen como una lupa, calculando promedios. Mientras más grande el Kernel, más fuerte es el efecto del filtro.


TÉCNICAS DISPONIBLES

• Desenfoque Gaussiano: Difumina toda la foto de forma pareja. Es como desenfocar la lente del microscopio a propósito para que el "granulado" o ruido fino desaparezca, dejando solo las formas principales.

• Desenfoque Bilateral: Difumina los interiores de las células pero "protege" las fronteras o siluetas para no perder su geometría. Es más inteligente que el Gaussiano.

• Umbral Adaptativo: En vez de aplicar un solo umbral a toda la foto (que fallaría si la foto tiene una esquina oscura y otra muy iluminada), este filtro calcula el umbral "pedacito por pedacito" (Block Size) compensando las sombras locales.

• Constante C (del Umbral Adaptativo): Es un ajuste manual de exigencia. Un número más alto filtra sombras tenues con más fuerza, pero puede borrar detalles finos si te excedes.

• Umbral Otsu: Es un cálculo matemático que encuentra automáticamente el umbral perfecto a nivel global asumiendo que solo hay dos cosas: Fondo y Espermatozoides. Falla si hay mala iluminación.

• Apertura Morfológica: Es el "limpiador de impurezas". Funciona encogiendo ligeramente los objetos y volviéndolos a inflar. Las "basurillas" minúsculas desaparecen al encogerse y ya no pueden volver a inflarse.

• Canny (Contornos): Un rastreador de bordes. Busca "acantilados" de color (saltos drásticos de luz a sombra) y dibuja una línea fina marcando la silueta. Los Umbrales "Min" y "Max" deciden qué tan drástico debe ser el salto para que lo considere un borde real.
        """
        texto_glosario.insert("0.0", contenido.strip())
        texto_glosario.configure(state="disabled")

    def mostrar_histograma(self):
        if self.paso_actual_index < 0:
            messagebox.showwarning(
                "Advertencia", "Cargue una imagen primero para ver su histograma."
            )
            return

        img_actual = self.historial_pdi[self.paso_actual_index]["imagen"]

        try:
            import matplotlib.pyplot as plt
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        except ImportError:
            messagebox.showerror(
                "Dependencia Faltante",
                "La librería 'matplotlib' no está instalada. Ejecute 'pip install matplotlib' en la terminal.",
            )
            return

        ventana_hist = ctk.CTkToplevel(self)
        ventana_hist.title("Histograma de la Imagen Actual")
        ventana_hist.geometry("600x500")
        ventana_hist.attributes("-topmost", True)

        fig, ax = plt.subplots(figsize=(6, 4))

        if len(img_actual.shape) == 2:
            # Grayscale
            hist = cv2.calcHist([img_actual], [0], None, [256], [0, 256])
            ax.plot(hist, color="black")
            ax.set_title("Histograma (Escala de Grises)")
        else:
            # Color (BGR)
            color = ("b", "g", "r")
            for i, col in enumerate(color):
                histr = cv2.calcHist([img_actual], [i], None, [256], [0, 256])
                ax.plot(histr, color=col)
            ax.set_title("Histograma (Color RGB)")

        ax.set_xlim([0, 256])
        ax.set_xlabel("Intensidad de Píxel (Oscuro -> Claro)")
        ax.set_ylabel("Cantidad de Píxeles")

        fig.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=ventana_hist)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)

    def guardar_imagen_clinico(self):
        if self.img_proc_cv is None or not self.metricas_actuales:
            messagebox.showwarning("Advertencia", "No hay ninguna imagen de resultado para guardar. Ejecute el análisis primero.")
            return
        
        ruta = filedialog.asksaveasfilename(
            defaultextension=".pdf",
            filetypes=[("PDF", "*.pdf")],
            title="Guardar reporte clínico en PDF"
        )
        if ruta:
            try:
                import matplotlib.pyplot as plt
                
                col_labels = ["Gameto #", "Tamaño (px)", "Simetría", "Forma"]
                table_data = []
                for m in self.metricas_actuales:
                    table_data.append([
                        str(m.get("id", "-")),
                        str(m.get("area", "-")),
                        str(m.get("aspect_ratio", "-")),
                        str(m.get("forma", "-"))
                    ])
                
                if not table_data:
                    table_data.append(["-", "-", "-", "-"])
                
                # Ajustar el tamaño de la figura dinámicamente según la cantidad de filas
                altura_base = 8
                altura_por_fila = 0.25
                altura_total = altura_base + (len(table_data) * altura_por_fila)
                
                # Crear la figura con altura dinámica
                fig = plt.figure(figsize=(8, altura_total))
                fig.suptitle("Reporte Clínico de Análisis de Gametos", fontsize=16, fontweight="bold")
                
                # Para grid dinámico: damos más peso a la tabla si hay muchas filas
                # Imagen toma una altura fija aproximada (e.g. equivalente a 6 unidades)
                total_grid = int(altura_total)
                img_span = min(total_grid - 2, 6)
                if img_span < 2: img_span = 2
                
                ax_img = plt.subplot2grid((total_grid, 1), (0, 0), rowspan=img_span)
                ax_img.axis('off')
                
                # Convertir BGR a RGB para matplotlib
                if len(self.img_proc_cv.shape) == 3:
                    img_rgb = cv2.cvtColor(self.img_proc_cv, cv2.COLOR_BGR2RGB)
                else:
                    img_rgb = cv2.cvtColor(self.img_proc_cv, cv2.COLOR_GRAY2RGB)
                    
                ax_img.imshow(img_rgb)
                ax_img.set_title(f"Conteo Total Detectado: {self.conteo_actual} gametos", fontsize=14, color="blue", pad=10)
                
                # Parte inferior: Tabla
                ax_table = plt.subplot2grid((total_grid, 1), (img_span, 0), rowspan=(total_grid - img_span))
                ax_table.axis('off')
                
                table = ax_table.table(cellText=table_data, colLabels=col_labels, loc="center", cellLoc="center")
                table.auto_set_font_size(False)
                table.set_fontsize(10)
                table.scale(1, 1.5)
                
                plt.tight_layout(rect=[0, 0, 1, 0.96])
                plt.savefig(ruta, format="pdf")
                plt.close(fig)
                
                messagebox.showinfo("Éxito", f"Reporte PDF guardado exitosamente en:\n{ruta}")
            except Exception as e:
                messagebox.showerror("Error de Exportación", f"No se pudo generar el PDF:\n{e}")

    def guardar_imagen_cientifico(self):
        if self.paso_actual_index < 0:
            messagebox.showwarning("Advertencia", "No hay ninguna imagen cargada en el historial.")
            return

        img_actual = self.historial_pdi[self.paso_actual_index]["imagen"]
        ruta = filedialog.asksaveasfilename(
            defaultextension=".jpg",
            filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")],
            title="Guardar imagen del paso actual"
        )
        if ruta:
            cv2.imwrite(ruta, img_actual)
            messagebox.showinfo("Éxito", f"Imagen guardada en:\n{ruta}")

if __name__ == "__main__":
    app = AppClinica()
    app.mainloop()
