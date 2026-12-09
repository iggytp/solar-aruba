# Matriz de requisitos de la entrega

El enunciado exige dos modelos y permite un tercero extra. El equipo entrega CNN,
ARIMA y SARIMAX; gris y RGB son alternativas comparadas del modelo de imágenes.
La concesión de la puntuación corresponde al profesor y depende de la calidad.

| Requisito | Evidencia y decisión |
| --- | --- |
| Dataset anterior y modificaciones justificadas | Forecasting conserva contrato y particiones; imágenes publica originales, manifest, hashes, exclusiones y parámetros. ETL y sección 4 del informe. |
| Validación y separación de test | Fechas cronológicas en forecasting; splits originales en imágenes. Selecciones por MAE o balanced accuracy exclusivamente en validación. |
| Modelo propio desde cero | CNN propias inicializadas con semilla42; ARIMA y SARIMAX estiman coeficientes con train. No hay pesos preentrenados externos. |
| Segundo modelo y diferencias | ARIMA sparse diferenciado frente a SARIMAX estacional con hora cíclica; CNN resuelve otra tarea y no se compara con kWh. |
| Modelo de imágenes | CNN gris y RGB, datos comunes, cinco configuraciones, sin ResNet automático. |
| Forecasting hiperparametrizado | Seis configuraciones ARIMA; seis SARIMAX, con descarte de no convergentes y comparación de variables. |
| Arquitectura y entrenamiento DL | Configuraciones y protocolo en notebooks, src/image_models.py y plan_previo.json: capas, activaciones, BCE, optimizador, LR, batch, épocas y regularización. |
| Variables y preprocesamiento | Estadísticas solo con train o constantes RGB fijadas; escalador SARIMAX final de dos columnas. Parámetros numéricos conservados. |
| Métricas train/test y generalización | Tablas train/validación/test de cada modelo final; train CNN determinista; análisis de brechas en informe. |
| Errores y límites | Residuos, matrices, ROC/PR, errores por ruta, sensibilidad local, limitaciones del objetivo estimado y del test histórico. |
| Visualizaciones | Curvas de aprendizaje, matrices, curvas de clasificación y pronósticos/residuos energéticos, guardados y mostrados en notebooks. |
| Tablas y elección | resultados/comparacion separa ambas tareas. Selección guardada por criterio de validación. No se elige con test. |
| Tercer modelo | SARIMAX adicional a CNN y ARIMA, con configuración, métricas, exportación y ejemplo de recarga. |
| Todos los finales en .pkl | models/arima_aeropuerto_h15.pkl; models/sarimax_h15/sarimax_final.pkl; models/cnn_gray.pkl; models/cnn_rgb.pkl. |
| Preprocesamiento conservado | En paquetes CNN y contrato JSON; JSON y scaler_final.pkl para SARIMAX; contrato y calendario para ARIMA. |
| Carga y predicción en notebooks | ARIMA, cierre SARIMAX, ambos cuadernos CNN y demo_integracion.ipynb. Verificaciones publicadas. |
| Informe | docs/INFORME_MODELOS.md y output/pdf/Informe_Modelos_Solar_Aruba.pdf. |
| Notebooks ejecutados y comentados | Se entregan salidas. SARIMAX conserva su entrenamiento histórico y añade un cierre autónomo ejecutado. |
| Dependencias e instrucciones | README, requirements-entrega.txt, requirements-informe.txt y scripts de reproducción/pruebas. |

El archivo `resultados/comparacion/verificacion_pruebas.json` registra el resultado
real de las pruebas, sin sustituir el análisis de métricas.

## Alcance científico delimitado

La energía es un escenario calculado de paneles limpios. No hay generación real,
fotos y limpieza emparejadas por planta/instante. La demostración integrada usa
una pérdida por suciedad supuesta y una imagen por panel. No se presenta como
modelo calibrado ni como estimación de superficie sucia. Esto debe mantenerse
explícito en la defensa y es el paso de investigación que requiere datos nuevos.
