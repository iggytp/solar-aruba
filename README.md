# Solar Aruba - entrega de modelos

El proyecto clasifica imágenes de paneles como limpias o sucias y pronostica
energía estimada a 15 minutos. La energía corresponde a intervalos de 5 minutos
de una instalación tipo de 7,5 MW con factor de suciedad 1. No es generación
medida. Las fotos no están asociadas a estaciones o fechas de Aruba.

## Entrega

- [Informe conjunto](docs/INFORME_MODELOS.md) y [PDF](output/pdf/Informe_Modelos_Solar_Aruba.pdf).
- [Matriz de requisitos](docs/REQUISITOS_ENTREGA.md).
- [Guía del checkpoint](docs/GUIA_CHECKPOINT.md).
- [Comparación forecasting](resultados/comparacion/forecasting_final.csv).
- [Comparación clasificación](resultados/comparacion/clasificacion_final.csv).

Los tres modelos previstos son CNN, ARIMA y SARIMAX. Gris y RGB son alternativas
de la rama visual; persistencia es un control. Las ejecuciones son propias desde
cero. La selección utiliza validación. El test histórico ya se había evaluado
en versiones anteriores: el cierre mantiene un protocolo fijo y no ajusta
arquitecturas, épocas o umbrales a partir de sus resultados.

## Orden de los cuadernos

| Cuaderno | Función |
| --- | --- |
| [forecasting_energia](notebooks/forecasting_energia.ipynb) | Serie, contrato 5 min/+15 min, particiones, persistencia, primer ARIMA y diseño de búsqueda. |
| [arima_forecasting_h15](notebooks/arima_forecasting_h15.ipynb) | Seis configuraciones, selección, métricas train/val/test y exportación ARIMA. |
| [sarimax_forecasting_h15](notebooks/sarimax_forecasting_h15.ipynb) | Entrenamiento, búsqueda, variables y sección autónoma de cierre, recarga y nuevas predicciones. |
| [etl_eda_preprocesamiento_imagenes](notebooks/etl_eda_preprocesamiento_imagenes.ipynb) | Inventario congelado, calidad, exclusiones y preprocesamiento común. Scraping desactivado. |
| [cnn_imagenes_grayscale](notebooks/cnn_imagenes_grayscale.ipynb) | Tres CNN propias en gris, selección, métricas y carga desde imagen original. |
| [cnn_imagenes_rgb](notebooks/cnn_imagenes_rgb.ipynb) | Dos CNN propias RGB, selección, métricas y carga desde imagen original. |
| [demo_integracion](notebooks/demo_integracion.ipynb) | Uso de modelos exportados y escenario de suciedad con pérdida supuesta explícita. |

Los cuadernos se conectan mediante CSV, JSON y modelos guardados, sin depender de
mantener variables abiertas en otro kernel. Las funciones comunes están en
`src/arima_forecasting.py`, `src/sarimax_delivery.py`, `src/image_data.py`,
`src/image_models.py`, `src/image_evaluation.py` y `src/inference.py`.

## Datos y decisiones congeladas

- Forecasting: Queen Beatrix Airport, UTC, registros cada 5 minutos; objetivo
  situado 15 minutos adelante (tercer paso, no suma de los tres intervalos).
  Particiones cronológicas en `data/processed/aeropuerto_5min_h15_v1/`.
  Se conservan NaN y ceros nocturnos.
- Imágenes: PVSDL, revisión `adb5be58b27d58f3631496df187817380b0b75de`, más las
  13 imágenes extra publicadas, conservadas con etiqueta limpia según el equipo.
  Manifest, hashes, exclusiones y normalización en `data/processed/images_v1/`.
  Se conservan los splits de la fuente.
- La caché `data/cache/` es regenerable y no se versiona ni decide el inventario.
  RGB y gris utilizan exactamente las mismas rutas y etiquetas.

## Entorno comprobado y reproducción

Python 3.13.15, Windows x64, CPU. Versiones exactas en `requirements-entrega.txt`.
Desde la raíz del repositorio, PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/descargar_imagenes.py
.\.venv\Scripts\python.exe scripts/reproducir_entrega.py
```

No hace falta activar el entorno ni cambiar la política de PowerShell.
La descarga verifica los archivos contra el manifest de la entrega.
`reproducir_entrega.py` recupera nuestra ejecución de CNN, verifica los cuadernos,
regenera resultados y ejecuta las pruebas. Para repetir las CNN desde cero:

```powershell
.\.venv\Scripts\python.exe scripts/reproducir_entrega.py --entrenar-cnn
```

Para repetir ARIMA desde cero, ejecutar `arima_forecasting_h15.ipynb` completo.
Para repetir la búsqueda SARIMAX desde cero, ejecutar su cuaderno completo; su
sección `cierre_entrega_sarimax` verifica los coeficientes guardados sin repetir
el ajuste. Los tiempos dependen del equipo. No se activa transferencia de
aprendizaje automáticamente aunque torchvision esté instalado.

Para regenerar el PDF de forma opcional:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-informe.txt
.\.venv\Scripts\python.exe scripts/exportar_informe_pdf.py
```

## Modelos finales y cómo cargarlos

| Archivo | Carga y preprocesamiento |
| --- | --- |
| `models/arima_aeropuerto_h15.pkl` | `ARIMAResults.load`; contrato y JSON adjunto. Sin escalado ni imputación. |
| `models/sarimax_h15/sarimax_final.pkl` | `src.sarimax_delivery.load_sarimax` y `forecast_loaded`; aplica calendario, escalado y restricciones guardadas. |
| `models/cnn_gray.pkl` | `src.image_models.load_cnn` o `src.inference.predict_image`; pesos, arquitectura, umbral y normalización exacta en el archivo. |
| `models/cnn_rgb.pkl` | Mismas funciones; pad RGB, normalización por canal y sin augmentation en inferencia. |

Los `.pkl` de CNN contienen un paquete guardado con `torch.save`; el cargador usa
`torch.load(weights_only=True)` y reconstruye la arquitectura. Los de forecasting
son resultados de statsmodels. El JSON del SARIMAX permite reconstruir sus estados
desde los coeficientes propios y las particiones congeladas.
Los resultados compactos guardan su estado final: su `nobs` no representa el
tamaño de la muestra con la que se entrenaron los coeficientes.

Ejemplo desde la raíz:

```python
from src.inference import predict_image
prediction = predict_image("models/cnn_rgb.pkl", "ruta/a/nueva_imagen.jpg")
print(prediction)
```

## Alcance de la integración

`demo_integracion.ipynb` demuestra la conexión técnica entre clasificación y
forecasting. La pérdida de energía por suciedad se introduce como supuesto,
nunca como efecto aprendido. Solo asumiendo una imagen por panel se interpreta
la fracción de imágenes limpias como fracción de paneles limpios. La red no
segmenta ni mide superficie sucia. Para validar ese vínculo hacen falta imágenes,
limpieza y producción real emparejadas por planta e instante.

## Fuentes

- [Dataset PVSDL](https://huggingface.co/datasets/asdmd/PVSDL_DATASET).
- [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api).
- Meteorología y catálogo de estaciones de la entrega anterior.
- Imágenes extra archivadas desde Pixabay; etiquetas según la decisión del equipo.

El repositorio conserva los scripts y el EDA anteriores como trazabilidad. Los
checkpoints intermedios se pueden regenerar con los cuadernos; la entrega destaca
los modelos finales y sus configuraciones. Licencia: [LICENSE](LICENSE).
