# Reconocimiento de Lenguaje de Señas en Tiempo Real

Sistema de visión por computadora y aprendizaje automático desarrollado en **Python** para capturar puntos clave (landmarks) de la mano mediante cámara web, entrenar un modelo de clasificación y reconocer señas en tiempo real.

## Estructura del proyecto

* **`capturar_datos.py`**: captura coordenadas de la mano desde la cámara web y almacena las muestras etiquetadas en el dataset.
* **`datos_señas`**: dataset tabular con los vectores de características extraídos para cada seña.
* **`entrenar_modelo.py`**: entrena el clasificador supervisado a partir de los datos recolectados y serializa el modelo entrenado.
* **`modelo_señas.pkl`**: modelo ya entrenado listo para realizar inferencia sin necesidad de reentrenar.
* **`detectar_en_vivo.py`**: carga `modelo_señas.pkl`, captura video en tiempo real y muestra la predicción de la seña en pantalla.

## Tecnologías utilizadas

* **Lenguaje:** Python 3
* **Visión por Computadora:** OpenCV, MediaPipe
* **Machine Learning y Datos:** Scikit-Learn, NumPy, Pandas

## Cómo ejecutarlo

1. Clona este repositorio:
   ```bash
   git clone [https://github.com/iagiacosa/lenguaje_de_se-as.git](https://github.com/iagiacosa/lenguaje_de_se-as.git)
   cd lenguaje_de_se-as
 2. Instala las dependencias
    pip install opencv-python mediapipe scikit-learn pandas numpy
 4. Si queres agregar nuevas señas o reentrenar desde cero, ejecutar primero 'capturar_datos.py' y luego 'entrenar_modelo.py'
