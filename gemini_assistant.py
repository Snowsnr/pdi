from google import genai
import PIL.Image


def get_segmentation_recommendation(image_path, api_key, techniques_list):
    """
    Envía la imagen a Gemini con la API Key proporcionada y pide
    una recomendación basada en la lista de técnicas.
    """
    try:
        # Configurar cliente
        client = genai.Client(api_key=api_key)

        # Cargar imagen
        img = PIL.Image.open(image_path)

        # Preparar el prompt
        prompt = f"""
Eres un experto en Procesamiento Digital de Imágenes.
A continuación te proporcionaré una imagen. El objetivo es segmentar el objeto que más resalta.

REGLAS ESTRICTAS:
1. Omite CUALQUIER introducción larga, saludo o confirmación. Ve directo a las secciones solicitadas.
2. Solo puedes utilizar las técnicas EXACTAS de esta lista:
{techniques_list}
3. IMPORTANTE: La aplicación funciona de manera estrictamente secuencial y acumulativa.
4. ADVERTENCIA: Ten en cuenta que aplicar umbralizaciones simples u Otsu directamente sobre una imagen a color la convertirá internamente a escala de grises. Si el objeto y el fondo tienen luminancias similares (ej. verde y azul), la segmentación será una basura. ¡Piensa bien! Considera usar "Umbral por banda" o "Extraer canal S" antes si el color es lo que distingue al objeto.
5. Las Operaciones Lógicas (AND, OR, XOR) y Aritméticas (Suma, Resta) SOLO actúan entre la "Imagen Original" y la "Imagen Procesada" acumulada.
6. PARÁMETROS OBLIGATORIOS: Si sugieres técnicas que en la práctica requieren valores (por ejemplo, "segmentación umbral por banda" que pide un rango min,max o "segmentación umbralizado simple manual" que pide un umbral de 0-255 e indicar si es inverso 'inv'), DEBES sugerir los valores numéricos exactos en tu explicación para que el usuario sepa qué escribir en la interfaz. Toma en cuenta que "Umbral por banda" en nuestra app se aplica sobre la intensidad en escala de grises de la imagen que se tiene en ese paso, NO por color RGB separado.

FORMATO DE RESPUESTA (Usa exactamente estas tres secciones y nada más):

### Objeto a Segmentar
[Describe de forma muy breve y objetiva cuál es el objeto principal que identificaste y vas a segmentar. Máximo 15 palabras]

### Lista de Pasos
1. [Nombre exacto de la técnica]
2. [Nombre exacto de la técnica]
...

### Explicación
1. **[Nombre exacto de la técnica]**: [Explicación técnica del porqué. ¡SI REQUIERE PARÁMETROS (RANGOS, VALORES), DÁSELOS AQUÍ AL USUARIO!]
...
"""

        response = client.models.generate_content(
            model="gemini-2.5-flash", contents=[prompt, img]
        )
        return response.text

    except Exception as e:
        return f"Ocurrió un error al contactar a Gemini:\n{str(e)}"
