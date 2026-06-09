import customtkinter as ctk
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image
import cv2

import pdi_functions as pdi


ctk.set_appearance_mode("Light")
ctk.set_default_color_theme("blue")


MENU_OPTIONS = {
    "Transformaciones Geométricas": [
        ("Escalamiento", "escalamiento"),
        ("Rotación", "rotacion"),
        ("Traslación", "traslacion"),
    ],
    "Operaciones Aritméticas": [
        ("Suma (con Original)", "suma"),
        ("Resta (con Original)", "resta"),
        ("Multiplicación Escalar", "mult_escalar"),
    ],
    "Operaciones Lógicas": [
        ("AND (con Original)", "AND"),
        ("OR (con Original)", "OR"),
        ("XOR (con Original)", "XOR"),
        ("NOT", "NOT"),
    ],
    "Espacios de Color": [
        ("Extraer Canal R (Rojo)", "canal_r"),
        ("Extraer Canal G (Verde)", "canal_g"),
        ("Extraer Canal B (Azul)", "canal_b"),
        ("Extraer Canal H (Tono)", "canal_h"),
        ("Extraer Canal S (Saturación)", "canal_s"),
        ("Extraer Canal V (Brillo)", "canal_v"),
        ("Convertir a Gris (Espacio)", "convertir_gris_espacio"),
    ],
    "Modelado de Ruido": [
        ("Gaussiano", "ruido_gaussiano"),
        ("Sal y Pimienta", "ruido_sal_pimienta"),
        ("Speckle", "ruido_speckle"),
    ],
    "Filtros Paso Bajas": [
        ("Promediador Blur", "promediador_blur"),
        ("Promediador Pesado", "promediador_pesado"),
        ("Gaussiano", "gaussiano"),
        ("Bilateral", "bilateral"),
    ],
    "Filtros Paso Altas": [
        ("Sobel", "sobel"),
        ("Prewitt", "prewitt"),
        ("Roberts", "roberts"),
        ("Kirsch", "kirsch"),
        ("Canny", "canny"),
        ("Laplaciano", "laplaciano"),
        ("Laplaciano 8", "laplaciano_8"),
    ],
    "Detección de Líneas": [
        ("Horizontales", "horizontal"),
        ("Verticales", "vertical"),
        ("Diagonal Principal", "diagonal_p"),
        ("Diagonal Secundaria", "diagonal_s"),
    ],
    "Filtros No Lineales": [
        ("Mediana", "mediana"),
        ("Moda", "moda"),
        ("Máximo", "maximo"),
        ("Mínimo", "minimo"),
    ],
    "Segmentación": [
        ("Manual Simple", "manual"),
        ("Otsu", "otsu"),
        ("Kapur (Aprox)", "kapur"),
        ("Mínimo Histogramas", "min_histo"),
        ("Media", "media"),
        ("Multiumbralización", "multi"),
        ("Umbral por Banda", "banda"),
    ],
    "Ajuste de Brillo": [
        ("Uniforme", "uniforme"),
        ("Exponencial", "exponencial"),
        ("Rayleigh", "rayleigh"),
        ("Hipercúbica", "hipercubica"),
        ("Logarítmica", "logaritmica"),
        ("Potencia", "potencia"),
        ("Gamma", "gamma"),
        ("Desplazamiento", "desplazamiento"),
        ("Contracción", "contraccion"),
        ("Expansión", "expansion"),
    ],
    "Morfología Matemática": [
        ("Erosión", "erosion"),
        ("Dilatación", "dilatacion"),
        ("Apertura", "apertura"),
        ("Cierre", "cierre"),
        ("Frontera", "frontera"),
        ("Gradiente Simétrico", "gradiente_sim"),
        ("Gradiente Eros", "gradiente_ero"),
        ("Gradiente Dil", "gradiente_dil"),
        ("Top Hat", "tophat"),
        ("Top Hat Blanco", "tophat_blanco"),
        ("Bot Hat", "bothat"),
        ("Adelgazamiento", "adelgazamiento"),
        ("Hit or Miss", "hitormiss"),
        ("Esqueleto", "esqueleto"),
    ],
    "Análisis": [
        ("Componentes Conexas", "componentes_conexas"),
        ("Conectividad 4", "conectividad_4"),
        ("Conectividad 8", "conectividad_8"),
        ("Conteo de Objetos", "conteo_objetos"),
        ("Área", "area"),
        ("Perímetro", "perimetro"),
    ],
}


class Tooltip:
    def __init__(self, widget, text_provider, delay=350):
        self.widget = widget
        self.text_provider = text_provider
        self.delay = delay
        self.after_id = None
        self.tip_window = None

        widget.bind("<Enter>", self._schedule_show)
        widget.bind("<Leave>", self._hide)
        widget.bind("<ButtonPress>", self._hide)

    def _schedule_show(self, _event=None):
        self._hide()
        self.after_id = self.widget.after(self.delay, self.show)

    def show(self):
        text = self.text_provider() if callable(self.text_provider) else self.text_provider
        if not text:
            return

        x = self.widget.winfo_rootx() + 20
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 10

        self.tip_window = tk.Toplevel(self.widget)
        self.tip_window.wm_overrideredirect(True)
        self.tip_window.wm_geometry(f"+{x}+{y}")
        self.tip_window.attributes("-topmost", True)

        label = tk.Label(
            self.tip_window,
            text=text,
            justify="left",
            wraplength=320,
            background="#1f1f1f",
            foreground="white",
            relief="solid",
            borderwidth=1,
            padx=10,
            pady=6,
            font=("Helvetica", 10),
        )
        label.pack()

    def _hide(self, _event=None):
        if self.after_id is not None:
            self.widget.after_cancel(self.after_id)
            self.after_id = None

        if self.tip_window is not None:
            self.tip_window.destroy()
            self.tip_window = None


class PDIApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Sistema Accesible de Vision por Computadora")
        self.geometry("1520x920")
        self.minsize(1280, 820)

        self.original_image_path = None
        self.img_original_cv = None
        self.img_current_cv = None

        self.preview_before_labels = []
        self.preview_after_labels = []

        self.category_var = ctk.StringVar(value="Categoría")
        self.tech_var = ctk.StringVar(value="Técnica")
        self.tech_description_var = ctk.StringVar(
            value="Selecciona una categoría y una técnica para ver una explicación clara."
        )
        self.basic_status_var = ctk.StringVar(
            value="Carga una imagen para preparar el conteo y el análisis."
        )

        self._build_ui()
        self.show_screen("home")

    def _build_ui(self):
        self.grid_rowconfigure(1, weight=1)
        self.grid_columnconfigure(0, weight=1)

        self._build_top_bar()

        self.content_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.content_frame.grid(row=1, column=0, sticky="nsew")
        self.content_frame.grid_rowconfigure(0, weight=1)
        self.content_frame.grid_columnconfigure(0, weight=1)

        self.home_frame = ctk.CTkFrame(self.content_frame, fg_color="transparent")
        self.basic_frame = ctk.CTkFrame(self.content_frame, fg_color="transparent")
        self.advanced_frame = ctk.CTkFrame(self.content_frame, fg_color="transparent")

        for frame in (self.home_frame, self.basic_frame, self.advanced_frame):
            frame.grid(row=0, column=0, sticky="nsew")
            frame.grid_columnconfigure(0, weight=1)
            frame.grid_rowconfigure(0, weight=1)

        self._build_home_screen()
        self._build_basic_screen()
        self._build_advanced_screen()

    def _build_top_bar(self):
        self.top_bar = ctk.CTkFrame(self, height=72, corner_radius=0)
        self.top_bar.grid(row=0, column=0, sticky="ew")
        self.top_bar.grid_columnconfigure(1, weight=1)

        title_frame = ctk.CTkFrame(self.top_bar, fg_color="transparent")
        title_frame.grid(row=0, column=0, padx=20, pady=12, sticky="w")

        ctk.CTkLabel(
            title_frame,
            text="Sistema Accesible de Vision por Computadora",
            font=ctk.CTkFont(size=22, weight="bold"),
        ).pack(anchor="w")
        ctk.CTkLabel(
            title_frame,
            text="Automatización del análisis morfológico y conteo de gametos masculinos",
            font=ctk.CTkFont(size=13),
        ).pack(anchor="w")

        nav_frame = ctk.CTkFrame(self.top_bar, fg_color="transparent")
        nav_frame.grid(row=0, column=1, padx=20, pady=12, sticky="e")

        self.nav_buttons = {}
        self.nav_buttons["home"] = ctk.CTkButton(
            nav_frame, text="Inicio", command=lambda: self.show_screen("home"), width=120
        )
        self.nav_buttons["basic"] = ctk.CTkButton(
            nav_frame,
            text="Analizar",
            command=lambda: self.show_screen("basic"),
            width=120,
        )
        self.nav_buttons["advanced"] = ctk.CTkButton(
            nav_frame,
            text="Avanzado",
            command=lambda: self.show_screen("advanced"),
            width=120,
        )

        self.nav_buttons["home"].pack(side="left", padx=6)
        self.nav_buttons["basic"].pack(side="left", padx=6)
        self.nav_buttons["advanced"].pack(side="left", padx=6)

    def _build_home_screen(self):
        self.home_frame.grid_columnconfigure(0, weight=3)
        self.home_frame.grid_columnconfigure(1, weight=2)
        self.home_frame.grid_rowconfigure(0, weight=1)

        hero = ctk.CTkFrame(self.home_frame, corner_radius=18)
        hero.grid(row=0, column=0, padx=(20, 10), pady=20, sticky="nsew")
        hero.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            hero,
            text="Analisis accesible para visión computacional",
            font=ctk.CTkFont(size=28, weight="bold"),
        ).pack(anchor="w", padx=24, pady=(24, 10))

        ctk.CTkLabel(
            hero,
            text=(
                "Este proyecto será la base de la PDI dentro de un sistema accesible para "
                "automatizar el análisis morfológico y el conteo de gametos masculinos. "
                "La interfaz se organizó en tres rutas claras: una vista inicial informativa, "
                "una pantalla de análisis básico y una pantalla de procesamiento avanzado."
            ),
            wraplength=680,
            justify="left",
        ).pack(anchor="w", padx=24, pady=(0, 16))

        info_box = ctk.CTkFrame(hero, corner_radius=16)
        info_box.pack(fill="both", expand=True, padx=24, pady=(0, 24))

        ctk.CTkLabel(
            info_box,
            text="Flujo propuesto",
            font=ctk.CTkFont(size=18, weight="bold"),
        ).pack(anchor="w", padx=18, pady=(18, 8))

        flow_text = (
            "1. Pantalla principal con información del proyecto.\n"
            "2. Pantalla de análisis básico para cargar imagen y ejecutar el pipeline base.\n"
            "3. Pantalla de procesamiento avanzado con las herramientas de PDI y ayuda contextual."
        )
        ctk.CTkLabel(info_box, text=flow_text, justify="left", anchor="w").pack(
            anchor="w", padx=18, pady=(0, 18)
        )

        actions = ctk.CTkFrame(self.home_frame, corner_radius=18)
        actions.grid(row=0, column=1, padx=(10, 20), pady=20, sticky="nsew")
        actions.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            actions,
            text="Entradas principales",
            font=ctk.CTkFont(size=22, weight="bold"),
        ).pack(anchor="w", padx=24, pady=(24, 10))

        ctk.CTkLabel(
            actions,
            text=(
                "Usa la pantalla de análisis básico para preparar el flujo principal. "
                "Si necesitas explorar herramientas de PDI, abre la pantalla avanzada."
            ),
            wraplength=420,
            justify="left",
        ).pack(anchor="w", padx=24, pady=(0, 20))

        self.home_analyze_button = ctk.CTkButton(
            actions,
            text="Analizar",
            height=52,
            font=ctk.CTkFont(size=17, weight="bold"),
            command=lambda: self.show_screen("basic"),
        )
        self.home_analyze_button.pack(fill="x", padx=24, pady=(0, 12))

        self.home_advanced_button = ctk.CTkButton(
            actions,
            text="Procesamiento avanzado",
            height=46,
            fg_color="#355070",
            hover_color="#28415a",
            command=lambda: self.show_screen("advanced"),
        )
        self.home_advanced_button.pack(fill="x", padx=24, pady=(0, 18))

        ctk.CTkLabel(
            actions,
            text=(
                "En las pantallas de trabajo siempre verás la imagen de entrada y la "
                "salida procesada para comparar antes y después."
            ),
            wraplength=420,
            justify="left",
            text_color="#555555",
        ).pack(anchor="w", padx=24, pady=(0, 24))

    def _build_basic_screen(self):
        self.basic_frame.grid_columnconfigure(0, weight=1)
        self.basic_frame.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(self.basic_frame, corner_radius=18)
        header.grid(row=0, column=0, padx=20, pady=(20, 10), sticky="ew")
        header.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            header,
            text="Pantalla de análisis básico",
            font=ctk.CTkFont(size=22, weight="bold"),
        ).grid(row=0, column=0, padx=18, pady=16, sticky="w")

        ctk.CTkButton(
            header,
            text="Volver al inicio",
            width=140,
            command=lambda: self.show_screen("home"),
        ).grid(row=0, column=2, padx=18, pady=16, sticky="e")

        body = ctk.CTkFrame(self.basic_frame, fg_color="transparent")
        body.grid(row=1, column=0, padx=20, pady=(10, 20), sticky="nsew")
        body.grid_columnconfigure(0, weight=0)
        body.grid_columnconfigure(1, weight=1)
        body.grid_rowconfigure(0, weight=1)

        controls = ctk.CTkFrame(body, corner_radius=18)
        controls.grid(row=0, column=0, padx=(0, 12), sticky="ns")
        controls.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            controls,
            text="Carga y conteo",
            font=ctk.CTkFont(size=18, weight="bold"),
        ).pack(anchor="w", padx=18, pady=(18, 8))

        self.basic_load_button = ctk.CTkButton(
            controls,
            text="Cargar imagen",
            command=self.load_image,
        )
        self.basic_load_button.pack(fill="x", padx=18, pady=(0, 10))

        self.basic_run_button = ctk.CTkButton(
            controls,
            text="Conteo y análisis",
            height=44,
            font=ctk.CTkFont(weight="bold"),
            command=self.run_basic_pipeline,
        )
        self.basic_run_button.pack(fill="x", padx=18, pady=(0, 10))

        self.basic_go_advanced_button = ctk.CTkButton(
            controls,
            text="Ir a procesamiento avanzado",
            fg_color="#355070",
            hover_color="#28415a",
            command=lambda: self.show_screen("advanced"),
        )
        self.basic_go_advanced_button.pack(fill="x", padx=18, pady=(0, 12))

        ctk.CTkLabel(
            controls,
            text="Estado del pipeline",
            font=ctk.CTkFont(size=15, weight="bold"),
        ).pack(anchor="w", padx=18, pady=(6, 6))

        self.basic_status_box = ctk.CTkTextbox(controls, width=280, height=220)
        self.basic_status_box.pack(fill="both", expand=False, padx=18, pady=(0, 18))
        self.basic_status_box.insert("0.0", self.basic_status_var.get())
        self.basic_status_box.configure(state="disabled")

        preview = ctk.CTkFrame(body, corner_radius=18)
        preview.grid(row=0, column=1, sticky="nsew")
        preview.grid_columnconfigure((0, 1), weight=1)
        preview.grid_rowconfigure(1, weight=1)

        self.basic_before_label = self._create_image_panel(
            preview, 0, "Antes", "Sin imagen cargada"
        )
        self.basic_after_label = self._create_image_panel(
            preview, 1, "Después", "Sin resultado aún"
        )
        self.preview_before_labels.append(self.basic_before_label)
        self.preview_after_labels.append(self.basic_after_label)

        Tooltip(self.basic_load_button, "Selecciona una imagen para empezar el flujo básico.")
        Tooltip(
            self.basic_run_button,
            "Ejecuta el flujo base. Por ahora es un espacio reservado para el pipeline principal.",
        )
        Tooltip(
            self.basic_go_advanced_button,
            "Abre la pantalla con el conjunto completo de herramientas de PDI.",
        )

    def _build_advanced_screen(self):
        self.advanced_frame.grid_columnconfigure(0, weight=0)
        self.advanced_frame.grid_columnconfigure(1, weight=1)
        self.advanced_frame.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(self.advanced_frame, corner_radius=18)
        header.grid(row=0, column=0, columnspan=2, padx=20, pady=(20, 10), sticky="ew")
        header.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(
            header,
            text="Procesamiento avanzado",
            font=ctk.CTkFont(size=22, weight="bold"),
        ).grid(row=0, column=0, padx=18, pady=16, sticky="w")

        nav_right = ctk.CTkFrame(header, fg_color="transparent")
        nav_right.grid(row=0, column=2, padx=18, pady=16, sticky="e")

        self.advanced_go_home_button = ctk.CTkButton(
            nav_right,
            text="Volver al inicio",
            width=140,
            command=lambda: self.show_screen("home"),
        )
        self.advanced_go_home_button.pack(side="left", padx=(0, 8))

        self.advanced_go_basic_button = ctk.CTkButton(
            nav_right,
            text="Ir a análisis",
            width=120,
            fg_color="#355070",
            hover_color="#28415a",
            command=lambda: self.show_screen("basic"),
        )
        self.advanced_go_basic_button.pack(side="left")

        controls = ctk.CTkFrame(self.advanced_frame, corner_radius=18)
        controls.grid(row=1, column=0, padx=(20, 12), pady=(10, 20), sticky="ns")
        controls.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            controls,
            text="Herramientas de PDI",
            font=ctk.CTkFont(size=18, weight="bold"),
        ).pack(anchor="w", padx=18, pady=(18, 8))

        self.advanced_load_button = ctk.CTkButton(
            controls,
            text="Cargar imagen",
            command=self.load_image,
        )
        self.advanced_load_button.pack(fill="x", padx=18, pady=(0, 10))

        self.advanced_reset_button = ctk.CTkButton(
            controls,
            text="Restablecer a original",
            command=self.reset_to_original,
        )
        self.advanced_reset_button.pack(fill="x", padx=18, pady=(0, 14))

        ctk.CTkLabel(
            controls,
            text="Categoría",
            font=ctk.CTkFont(size=14, weight="bold"),
        ).pack(anchor="w", padx=18, pady=(0, 6))

        self.category_menu = ctk.CTkOptionMenu(
            controls,
            variable=self.category_var,
            values=list(MENU_OPTIONS.keys()),
            command=self.update_technique_menu,
        )
        self.category_menu.pack(fill="x", padx=18, pady=(0, 12))

        ctk.CTkLabel(
            controls,
            text="Técnica",
            font=ctk.CTkFont(size=14, weight="bold"),
        ).pack(anchor="w", padx=18, pady=(0, 6))

        self.tech_menu = ctk.CTkOptionMenu(
            controls,
            variable=self.tech_var,
            values=["Selecciona categoría primero"],
            command=self.update_technique_description,
        )
        self.tech_menu.pack(fill="x", padx=18, pady=(0, 12))

        self.tech_description_label = ctk.CTkLabel(
            controls,
            textvariable=self.tech_description_var,
            wraplength=290,
            justify="left",
            anchor="w",
        )
        self.tech_description_label.pack(fill="x", padx=18, pady=(0, 14))

        self.apply_button = ctk.CTkButton(
            controls,
            text="Aplicar técnica",
            height=44,
            font=ctk.CTkFont(weight="bold"),
            command=self.apply_technique,
        )
        self.apply_button.pack(fill="x", padx=18, pady=(0, 10))

        ctk.CTkLabel(
            controls,
            text="Historial",
            font=ctk.CTkFont(size=15, weight="bold"),
        ).pack(anchor="w", padx=18, pady=(8, 6))

        self.history_textbox = ctk.CTkTextbox(controls, width=300, height=240)
        self.history_textbox.pack(fill="both", expand=False, padx=18, pady=(0, 18))
        self.history_textbox.insert("0.0", "Carga una imagen y explora las herramientas.\n")
        self.history_textbox.configure(state="disabled")

        preview = ctk.CTkFrame(self.advanced_frame, corner_radius=18)
        preview.grid(row=1, column=1, padx=(12, 20), pady=(10, 20), sticky="nsew")
        preview.grid_columnconfigure((0, 1), weight=1)
        preview.grid_rowconfigure(1, weight=1)

        self.advanced_before_label = self._create_image_panel(
            preview, 0, "Antes", "Sin imagen cargada"
        )
        self.advanced_after_label = self._create_image_panel(
            preview, 1, "Después", "Sin resultado aún"
        )
        self.preview_before_labels.append(self.advanced_before_label)
        self.preview_after_labels.append(self.advanced_after_label)

        Tooltip(self.advanced_load_button, "Carga la imagen que vas a procesar.")
        Tooltip(self.advanced_reset_button, "Vuelve a la imagen original sin aplicar cambios.")
        Tooltip(self.category_menu, self.get_category_tooltip)
        Tooltip(self.tech_menu, self.get_technique_tooltip)
        Tooltip(self.apply_button, "Ejecuta la técnica seleccionada sobre la imagen actual.")
        Tooltip(self.advanced_go_home_button, "Regresa a la pantalla principal del proyecto.")
        Tooltip(self.advanced_go_basic_button, "Pasa al flujo base de conteo y análisis.")

        self.update_technique_menu(self.category_var.get())

    def _create_image_panel(self, parent, column, title, placeholder_text):
        card = ctk.CTkFrame(parent, corner_radius=16)
        card.grid(row=0, column=column, rowspan=2, padx=14, pady=14, sticky="nsew")
        card.grid_columnconfigure(0, weight=1)
        card.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(
            card,
            text=title,
            font=ctk.CTkFont(size=18, weight="bold"),
        ).grid(row=0, column=0, pady=(16, 10))

        label = ctk.CTkLabel(
            card,
            text=placeholder_text,
            anchor="center",
            justify="center",
        )
        label.grid(row=1, column=0, padx=16, pady=(0, 16), sticky="nsew")
        return label

    def show_screen(self, screen_name):
        frames = {
            "home": self.home_frame,
            "basic": self.basic_frame,
            "advanced": self.advanced_frame,
        }
        if screen_name not in frames:
            return

        for frame in frames.values():
            frame.grid_remove()

        frames[screen_name].grid()
        self._update_nav_state(screen_name)
        self.refresh_image_views()

    def _update_nav_state(self, active_screen):
        for name, button in self.nav_buttons.items():
            button.configure(state="disabled" if name == active_screen else "normal")

    def refresh_image_views(self):
        for label in self.preview_before_labels:
            self._set_label_image(label, self.img_original_cv, "Sin imagen cargada")

        for label in self.preview_after_labels:
            self._set_label_image(label, self.img_current_cv, "Sin resultado aún")

    def _set_label_image(self, label, cv_img, placeholder_text):
        if cv_img is None:
            label.configure(image=None, text=placeholder_text)
            label.image = None
            return

        if len(cv_img.shape) == 2:
            rgb_img = cv2.cvtColor(cv_img, cv2.COLOR_GRAY2RGB)
        else:
            rgb_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)

        pil_img = Image.fromarray(rgb_img)
        max_w, max_h = 620, 420
        ratio = min(max_w / pil_img.width, max_h / pil_img.height)
        new_w = max(1, int(pil_img.width * ratio))
        new_h = max(1, int(pil_img.height * ratio))
        pil_img = pil_img.resize((new_w, new_h), Image.LANCZOS)

        ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(new_w, new_h))
        label.configure(image=ctk_img, text="")
        label.image = ctk_img

    def update_status_box(self, text):
        self.basic_status_var.set(text)
        self.basic_status_box.configure(state="normal")
        self.basic_status_box.delete("0.0", "end")
        self.basic_status_box.insert("0.0", text)
        self.basic_status_box.configure(state="disabled")

    def log_history(self, message):
        self.history_textbox.configure(state="normal")
        self.history_textbox.insert("end", f"> {message}\n")
        self.history_textbox.see("end")
        self.history_textbox.configure(state="disabled")

    def load_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
        )
        if not path:
            return

        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("Error", "No se pudo abrir la imagen seleccionada.")
            return

        self.original_image_path = path
        self.img_original_cv = img
        self.img_current_cv = img.copy()

        self.update_status_box(
            "Imagen cargada. El siguiente paso del flujo básico podrá usar esta imagen como entrada."
        )
        self.log_history("Imagen cargada exitosamente.")
        self.refresh_image_views()

    def run_basic_pipeline(self):
        if self.img_original_cv is None:
            messagebox.showwarning("Aviso", "Primero carga una imagen.")
            return

        self.img_current_cv = self.img_original_cv.copy()
        self.refresh_image_views()
        self.update_status_box(
            "Pipeline base pendiente de definición. Por ahora la salida se mantiene igual a la imagen original."
        )
        self.log_history("Conteo y análisis ejecutado como marcador de posición.")

    def reset_to_original(self):
        if self.img_original_cv is None:
            messagebox.showwarning("Aviso", "Primero carga una imagen.")
            return

        self.img_current_cv = self.img_original_cv.copy()
        self.refresh_image_views()
        self.log_history("La imagen procesada volvió al estado original.")

    def update_technique_menu(self, choice):
        options = [item[0] for item in MENU_OPTIONS.get(choice, [])]
        if not options:
            self.tech_menu.configure(values=["Selecciona una categoría válida"])
            self.tech_var.set("Selecciona una categoría válida")
            self.tech_description_var.set("Selecciona una categoría válida para continuar.")
            return

        self.tech_menu.configure(values=options)
        self.tech_var.set(options[0])
        self.update_technique_description(options[0])

    def update_technique_description(self, choice):
        category = self.category_var.get()
        self.tech_description_var.set(self.get_technique_description(category, choice))

    def get_category_tooltip(self):
        return self.get_category_description(self.category_var.get())

    def get_technique_tooltip(self):
        return self.get_technique_description(self.category_var.get(), self.tech_var.get())

    def get_category_description(self, category):
        return {
            "Transformaciones Geométricas": "Cambian la posición, orientación o tamaño de la imagen.",
            "Operaciones Aritméticas": "Combina la imagen con otra entrada para sumar, restar o escalar intensidades.",
            "Operaciones Lógicas": "Trabaja a nivel binario o por bits para combinar la imagen con la original.",
            "Espacios de Color": "Separa canales para aislar información de color, tono o brillo.",
            "Modelado de Ruido": "Inyecta ruido simulado para probar robustez y limpieza de la imagen.",
            "Filtros Paso Bajas": "Suaviza la imagen y reduce detalles finos o ruido.",
            "Filtros Paso Altas": "Resalta bordes y cambios bruscos de intensidad.",
            "Detección de Líneas": "Destaca estructuras con orientación horizontal, vertical o diagonal.",
            "Filtros No Lineales": "Usa vecindarios para conservar mejor bordes y eliminar valores extremos.",
            "Segmentación": "Separa regiones relevantes mediante umbrales o agrupamiento.",
            "Ajuste de Brillo": "Redistribuye intensidades para mejorar contraste o visibilidad.",
            "Morfología Matemática": "Opera sobre formas binarias para limpiar, expandir o extraer estructura.",
            "Análisis": "Cuenta, etiqueta y mide objetos en la imagen segmentada.",
        }.get(category, "Selecciona una categoría para ver una explicación.")

    def get_technique_description(self, category, technique_name):
        func_id = self._resolve_func_id(category, technique_name)
        if func_id is None:
            return "Selecciona una técnica para ver su descripción."

        if category == "Transformaciones Geométricas":
            return {
                "escalamiento": "Escalamiento: cambia el tamaño de la imagen.",
                "rotacion": "Rotación: gira la imagen alrededor de su centro.",
                "traslacion": "Traslación: desplaza la imagen en el plano.",
            }.get(func_id, "Transformación geométrica aplicada a la imagen.")

        if category == "Operaciones Aritméticas":
            return {
                "suma": "Suma: combina la imagen actual con la original sumando intensidades.",
                "resta": "Resta: resta la original para resaltar diferencias.",
                "mult_escalar": "Multiplicación escalar: amplifica o atenúa intensidades.",
            }.get(func_id, "Operación aritmética aplicada a la imagen.")

        if category == "Operaciones Lógicas":
            return {
                "AND": "AND: conserva solo los valores que coinciden entre imágenes.",
                "OR": "OR: une zonas activas de ambas imágenes.",
                "XOR": "XOR: resalta las diferencias entre las imágenes.",
                "NOT": "NOT: invierte los valores de la imagen.",
            }.get(func_id, "Operación lógica aplicada a la imagen.")

        if category == "Espacios de Color":
            if func_id == "convertir_gris_espacio":
                return (
                    "Convierte la imagen a escala de grises usando el componente de luminosidad "
                    "del espacio de color elegido (ej. V en HSV, Y en YCrCb, L en LAB)."
                )
            channel = func_id.split("_")[-1].upper()
            channel_name = {
                "R": "rojo",
                "G": "verde",
                "B": "azul",
                "H": "tono",
                "S": "saturación",
                "V": "brillo",
            }.get(channel, channel)
            return f"{technique_name}: extrae el canal {channel_name} para aislar información útil del color."

        if category == "Modelado de Ruido":
            return {
                "ruido_gaussiano": "Gaussiano: agrega variaciones suaves de intensidad.",
                "ruido_sal_pimienta": "Sal y pimienta: introduce píxeles aislados muy claros u oscuros.",
                "ruido_speckle": "Speckle: aplica ruido multiplicativo que simula granulado.",
            }.get(func_id, "Ruido simulado aplicado a la imagen.")

        if category == "Filtros Paso Bajas":
            return {
                "promediador_blur": "Promediador blur: suaviza la imagen usando el promedio local.",
                "promediador_pesado": "Promediador pesado: suaviza dando más importancia al centro.",
                "gaussiano": "Gaussiano: reduce ruido con un suavizado más natural.",
                "bilateral": "Bilateral: suaviza sin borrar tanto los bordes.",
            }.get(func_id, "Filtro paso bajas para suavizar la imagen.")

        if category == "Filtros Paso Altas":
            return {
                "sobel": "Sobel: destaca bordes mediante gradientes.",
                "prewitt": "Prewitt: detecta bordes con un operador simple.",
                "roberts": "Roberts: resalta cambios fuertes en diagonales cortas.",
                "kirsch": "Kirsch: busca bordes con máscaras direccionales.",
                "canny": "Canny: detector de bordes robusto y limpio.",
                "laplaciano": "Laplaciano: resalta cambios bruscos en todas las direcciones.",
                "laplaciano_8": "Laplaciano 8 vecinos: refuerza bordes usando una máscara ampliada.",
            }.get(func_id, "Filtro paso altas para destacar bordes.")

        if category == "Detección de Líneas":
            return {
                "horizontal": "Líneas horizontales: resalta trazos horizontales.",
                "vertical": "Líneas verticales: resalta trazos verticales.",
                "diagonal_p": "Diagonal principal: resalta estructuras inclinadas en la diagonal principal.",
                "diagonal_s": "Diagonal secundaria: resalta estructuras inclinadas en la diagonal secundaria.",
            }.get(func_id, "Detector de líneas orientado a una dirección específica.")

        if category == "Filtros No Lineales":
            return {
                "mediana": "Mediana: elimina ruido impulsivo sin deformar tanto los bordes.",
                "moda": "Moda: reemplaza por el valor que más se repite en el vecindario.",
                "maximo": "Máximo: conserva los valores más altos del vecindario.",
                "minimo": "Mínimo: conserva los valores más bajos del vecindario.",
            }.get(func_id, "Filtro no lineal aplicado a la imagen.")

        if category == "Segmentación":
            return {
                "manual": "Umbral manual: separa regiones usando un valor elegido por el usuario.",
                "otsu": "Otsu: calcula un umbral automático que separa dos clases.",
                "kapur": "Kapur: aproxima un umbral usando entropía de la imagen.",
                "min_histo": "Mínimo de histogramas: busca un valle entre picos para segmentar.",
                "media": "Media: usa el promedio de intensidades como umbral.",
                "multi": "Multiumbralización: divide la imagen en varias regiones de intensidad.",
                "banda": "Umbral por banda: selecciona una franja de intensidades.",
            }.get(func_id, "Técnica de segmentación aplicada a la imagen.")

        if category == "Ajuste de Brillo":
            return f"{technique_name}: ajusta la distribución de intensidades para mejorar la visibilidad."

        if category == "Morfología Matemática":
            return f"{technique_name}: modifica la forma de regiones binarias para limpiar o extraer estructura."

        if category == "Análisis":
            return {
                "componentes_conexas": "Componentes conexas: etiqueta regiones separadas para identificarlas.",
                "conectividad_4": "Conectividad 4: analiza conexiones usando vecinos ortogonales.",
                "conectividad_8": "Conectividad 8: analiza conexiones usando vecinos ortogonales y diagonales.",
                "conteo_objetos": "Conteo de objetos: estima cuántas regiones aparecen en la imagen.",
                "area": "Área: mide el tamaño de la región principal en píxeles.",
                "perimetro": "Perímetro: calcula el contorno de la región principal.",
            }.get(func_id, "Análisis sobre la imagen segmentada.")

        return f"{technique_name}: técnica disponible dentro de la categoría seleccionada."

    def _resolve_func_id(self, category, technique_name):
        for name, func_id in MENU_OPTIONS.get(category, []):
            if name == technique_name:
                return func_id
        return None

    def apply_technique(self):
        if self.img_current_cv is None:
            messagebox.showwarning("Aviso", "Primero carga una imagen.")
            return

        category = self.category_var.get()
        technique_name = self.tech_var.get()
        func_id = self._resolve_func_id(category, technique_name)

        if func_id is None:
            messagebox.showwarning("Aviso", "Selecciona una categoría y una técnica válidas.")
            return

        try:
            source = self.img_current_cv.copy()
            new_img = self._apply_pdi_function(category, func_id, source)
            if new_img is None:
                return

            # Si la técnica retorna una imagen de un solo canal (gris), pero la imagen
            # original tiene 3 canales, convertimos a BGR para mantener compatibilidad
            # con operaciones posteriores que esperan 3 canales.
            if len(getattr(new_img, 'shape', [])) == 2 and self.img_original_cv is not None and len(self.img_original_cv.shape) == 3:
                try:
                    new_img = pdi.to_bgr(new_img)
                except Exception:
                    # Si la conversión falla, dejamos la imagen tal cual para mostrarla.
                    pass

            self.img_current_cv = new_img
            self.refresh_image_views()
            self.log_history(f"Aplicado: {technique_name}")
        except Exception as exc:
            messagebox.showerror("Error de Procesamiento", f"No se pudo aplicar la técnica: {exc}")

    def _apply_pdi_function(self, category, func_id, source):
        if category == "Transformaciones Geométricas":
            if func_id == "escalamiento":
                return pdi.escalamiento(source)
            if func_id == "rotacion":
                return pdi.rotacion(source)
            if func_id == "traslacion":
                return pdi.traslacion(source)

        if category == "Espacios de Color":
            if func_id == "convertir_gris_espacio":
                dialog = ctk.CTkInputDialog(
                    text="Espacio de color (BGR, HSV, YCrCb, LAB, HLS):",
                    title="Convertir a Gris (Espacio)",
                )
                res = dialog.get_input()
                if res is None:
                    return None
                espacio = res.strip()
                return pdi.convertir_a_gris_por_espacio(source, espacio)

            if func_id.startswith("canal_"):
                canal_letra = func_id.split("_")[1].upper()
                return pdi.extraer_canal(source, canal_letra)

        if category == "Operaciones Aritméticas":
            return pdi.op_aritmetica(
                source,
                self.img_original_cv if func_id != "mult_escalar" else None,
                func_id,
            )

        if category == "Operaciones Lógicas":
            return pdi.op_logica(
                source,
                self.img_original_cv if func_id != "NOT" else None,
                func_id,
            )

        if category == "Modelado de Ruido":
            if func_id == "ruido_gaussiano":
                return pdi.ruido_gaussiano(source)
            if func_id == "ruido_sal_pimienta":
                return pdi.ruido_sal_pimienta(source)
            if func_id == "ruido_speckle":
                return pdi.ruido_speckle(source)

        if category == "Filtros Paso Bajas":
            return pdi.filtros_pb(source, func_id)

        if category == "Filtros Paso Altas":
            return pdi.filtros_pa(source, func_id)

        if category == "Detección de Líneas":
            return pdi.deteccion_lineas(source, func_id)

        if category == "Filtros No Lineales":
            return pdi.filtros_nl(source, func_id)

        if category == "Segmentación":
            if func_id == "manual":
                dialog = ctk.CTkInputDialog(
                    text="Umbral (0-255). Escribe 'inv' para invertir el resultado, por ejemplo '80 inv':",
                    title="Umbral Manual",
                )
                res = dialog.get_input()
                if res is None:
                    return None
                res = res.strip().lower()
                inv = "inv" in res
                try:
                    value = int(res.replace("inv", "").strip())
                except ValueError:
                    value = 127
                return pdi.segmentacion_umbral(source, func_id, umbral_val=value, inv=inv)

            if func_id == "banda":
                dialog = ctk.CTkInputDialog(
                    text="Rango min,max por ejemplo 100,200:",
                    title="Umbral por Banda",
                )
                res = dialog.get_input()
                if res is None:
                    return None
                try:
                    lower, upper = map(int, res.split(","))
                except ValueError:
                    lower, upper = 100, 200
                return pdi.segmentacion_umbral(source, func_id, banda_r=(lower, upper))

            if func_id in ["otsu", "kapur", "min_histo", "media"]:
                dialog = ctk.CTkInputDialog(
                    text="Invertir máscara? escribe 'si' o deja vacío:",
                    title="Invertir Umbral",
                )
                res = dialog.get_input()
                if res is None:
                    return None
                inv = res.strip().lower() in ["si", "s", "yes", "y"]
                return pdi.segmentacion_umbral(source, func_id, inv=inv)

            return pdi.segmentacion_umbral(source, func_id)

        if category == "Ajuste de Brillo":
            return pdi.ajuste_brillo(source, func_id)

        if category == "Morfología Matemática":
            return pdi.morfologia(source, func_id)

        if category == "Análisis":
            return pdi.analisis(source, func_id)

        return source


if __name__ == "__main__":
    app = PDIApp()
    app.mainloop()