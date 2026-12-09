# Solar Aruba - entrenamiento y comparación de modelos
Fecha de cierre: 2026-12-09

## 1. Problema, alcance y fuentes

Se estudian dos tareas: clasificar imágenes como limpias o sucias y pronosticar energía estimada a 15 minutos. Los modelos previstos son CNN, ARIMA y SARIMAX. Gris y RGB son alternativas del clasificador. Persistencia es una referencia, no un modelo entrenado adicional.

El objetivo energético es energia_estimada_kwh: kWh asociados a un intervalo de cinco minutos. Se predice el registro situado tres pasos adelante; no se suman los próximos quince minutos. Estación: Queen Beatrix Airport, calendario UTC.

La energía se calculó con radiación, temperatura y viento mediante un escenario simplificado de potencia nominal 7,5 MW y factor de suciedad 1. No es generación medida ni se afirma que esa sea la potencia real de la planta del aeropuerto. Las fotos PVSDL y las extras no están emparejadas con esa estación o sus fechas.

| Rama | Entrada | Preparación y trazabilidad |
| --- | --- | --- |
| Forecasting | Meteorología + radiación histórica | CSV cruzado y energía estimada; contrato y particiones congeladas |
| Imágenes | PVSDL fijado + 13 extras archivadas | Manifest común, hashes, exclusiones y estadísticas de train |

Los dos cuadernos de ARIMA se conectan por train.csv, validacion.csv, test.csv, contrato.json y plan_busqueda.json. El primero prepara el experimento y la referencia inicial; el segundo ejecuta la comparación. SARIMAX reutiliza sus fechas y objetivos. Las CNN comparten un manifest y no dependen de tensores previos de otro ordenador.


## 2. Forecasting: diseño y resultados

| Conjunto | Registros | Observados | Ausentes |
| --- | --- | --- | --- |
| Train | 65988 | 63684 | 2304 |
| Validación | 21996 | 19980 | 2016 |
| Test | 22008 | 22008 | 0 |

Los coeficientes se estiman con train; validación elige hiperparámetros; test informa del resultado final. Se conservan NaN y ceros nocturnos. Se puntúan orígenes y objetivos observados dentro del mismo tramo. El estado incorpora solo datos disponibles hasta cada origen. Los parámetros no se reajustan en validación o test.

| Modelo | Configuración final | Variables y tratamiento |
| --- | --- | --- |
| ARIMA | AR=[1,12], d=1, q=0, sin deriva | Histórico energético; seis configuraciones comparadas |
| SARIMAX | (1,0,0)(1,0,0,12), constante | Hora seno/coseno escalados con train; no negatividad y horas sin producción inferidas en train |

La dependencia de doce registros equivale a una hora, compatible con la radiación horaria repetida. No es estacionalidad diaria: esta correspondería a 288 registros. SARIMAX probó seis configuraciones, cuatro convergentes, y comparó variables; el final temporal redujo complejidad y coste sin empeorar la validación.

| Conjunto | Modelo | n | MAE kWh | RMSE kWh |
| --- | --- | --- | --- | --- |
| train | Persistencia | 63675 | 10.749177 | 33.397506 |
| train | ARIMA | 63675 | 6.018939 | 18.920453 |
| validacion | Persistencia | 19974 | 11.353106 | 34.082606 |
| validacion | ARIMA | 19974 | 6.054250 | 18.474369 |
| test | Persistencia | 22005 | 11.343141 | 34.361056 |
| test | ARIMA | 22005 | 6.058166 | 18.861886 |
| train | SARIMAX final | 63672 | 6.037175 | 16.243385 |
| validacion | SARIMAX final | 19974 | 6.037567 | 15.452882 |
| test | SARIMAX final | 22005 | 6.101758 | 15.889657 |

Selección de forecasting por MAE de validación: SARIMAX final. La diferencia con ARIMA es pequeña y no demuestra superioridad estadística. En test ARIMA presenta menor MAE y SARIMAX menor RMSE; se conserva el criterio de validación. Train de SARIMAX excluye tres registros iniciales por el lag15 histórico: sus métricas in-sample usan 63672 orígenes frente a 63675 en ARIMA. Validación y test comparten exactamente sus orígenes.

ARIMA: diferencia de MAE test menos train = 0.039227 kWh. La brecha es pequeña en esta partición; no demuestra por sí sola ausencia de sobreajuste ni generalización a otras plantas.

SARIMAX final: diferencia de MAE test menos train = 0.064583 kWh. La brecha es pequeña en esta partición; no demuestra por sí sola ausencia de sobreajuste ni generalización a otras plantas.


## 3. Forecasting: errores y límites

![Misma estación, fechas, objetivos y horizonte para ambos modelos.](../resultados/comparacion/figuras/forecast_test.png)

![Residuos finales en test; recuento en escala logarítmica para ver las colas.](../resultados/comparacion/figuras/residuos_forecasting.png)

La proyección desde estados filtrados se contrastó con el forecast nativo. SARIMAX reproduce las métricas históricas y añade train y recarga verificadas. Parte de su mejora procede de las restricciones: el MAE de test pasa de 8,924388 sin corregir a 6,101758 con el pipeline final. Deben conservarse esas reglas en inferencia. Las horas inferidas en train no constituyen una ley universal de amanecer y atardecer.

Los mayores errores coinciden con cambios que no se explican bien por el histórico reciente. No se asigna una causa meteorológica concreta sin contrastar esos datos. Una única partición, valores energéticos calculados y repetición horaria limitan la generalización. No se presentan estas métricas como validación de una planta real.


## 4. Imágenes: datos y entrenamiento desde cero

Se corrigió la discrepancia entre el inventario versionado y salidas de otros ordenadores. Fuente congelada: 1713 imágenes; selección final: 1680. Hay 31 exclusiones por grupos duplicados/cercanos y dos imágenes en cuarentena por etiquetas diferentes dentro de un grupo candidato. El carácter heurístico de los grupos está documentado: no prueba que una etiqueta sea incorrecta ni independencia por instalación.

| Split | Limpias 0 | Sucias 1 | Total |
| --- | --- | --- | --- |
| train | 726 | 461 | 1187 |
| val | 140 | 104 | 244 |
| test | 139 | 110 | 249 |

Se conservan los splits y etiquetas de la fuente; las imágenes extra mantienen la etiqueta limpia decidida por el equipo. Las exclusiones no borran los originales. Hash por imagen, manifest y estadísticas de train quedan publicados. El scraping está desactivado; la caché se regenera y no filtra por presencia de archivos .npy.

Gris: EXIF, conversión L, pad 224x224 con relleno 128 y LANCZOS; [0,1] y normalización de train (media=0.477012561, std=0.214739850). RGB: EXIF, pad 224x224 negro, BILINEAR y constantes ImageNet por canal. En RGB se añade augmentation solo en train. Estas constantes no son pesos preentrenados.

| Candidato | Parámetros | Épocas | Mejor época | Umbral | BA val |
| --- | --- | --- | --- | --- | --- |
| gray_3_bn | 25521 | 21 | 17 | 0.500000 | 0.745742 |
| gray_2 | 5889 | 25 | 25 | 0.580000 | 0.698214 |
| gray_3 | 25409 | 25 | 25 | 0.590000 | 0.697390 |
| rgb_4_bn | 106001 | 21 | 17 | 0.480000 | 0.820604 |
| rgb_3_bn | 27921 | 25 | 21 | 0.490000 | 0.813599 |

Convoluciones 3x3, ReLU, MaxPool, pooling global y cabeza densa con un logit. Se comparan profundidad, BatchNorm y Dropout según las configuraciones guardadas. BCEWithLogitsLoss con pos_weight de train; batch 32; LR 0,001; weight_decay 0,0001; máximo 25 épocas; parada tras 4 sin mejora; scheduler a la mitad con paciencia 2. Adam para gris y AdamW para RGB. Se restauran pesos por val_loss. No se utiliza ResNet ni transferencia de aprendizaje.

| Arquitectura | Filtros conv. | BatchNorm | Dropout | Densa |
| --- | --- | --- | --- | --- |
| gray_2 | 16/32 | No | 0.000000 | 32 |
| gray_3 | 16/32/64 | No | 0.000000 | 32 |
| gray_3_bn | 16/32/64 | Sí | 0.250000 | 32 |
| rgb_3_bn | 16/32/64 | Sí | 0.300000 | 64 |
| rgb_4_bn | 16/32/64/128 | Sí | 0.350000 | 64 |

Cada convolución usa kernel3x3, stride1 y padding1; MaxPool2 reduce a la mitad. La cabeza aplica AdaptiveAvgPool, capa densa, ReLU, Dropout cuando corresponde y un logit. Sigmoid solo se utiliza al convertir la salida en puntuación para inferencia.


## 5. CNN: selección, métricas y aprendizaje

Se ajusta el umbral en val entre 0,20 y 0,80 en pasos de 0,01, maximizando balanced accuracy; empate por cercanía a 0,50. La arquitectura se elige con la misma métrica y menor número de parámetros en empate. La familia ganadora también se fija con validación antes de evaluar test.

| Familia | Split | n | Accuracy | BA | Recall sucio | F1 sucio |
| --- | --- | --- | --- | --- | --- | --- |
| gray | train | 1187 | 0.724516 | 0.740351 | 0.811280 | 0.695814 |
| gray | val | 244 | 0.729508 | 0.745742 | 0.855769 | 0.729508 |
| gray | test | 249 | 0.751004 | 0.757063 | 0.809091 | 0.741667 |
| rgb | train | 1187 | 0.806234 | 0.803592 | 0.791757 | 0.760417 |
| rgb | val | 244 | 0.819672 | 0.820604 | 0.826923 | 0.796296 |
| rgb | test | 249 | 0.795181 | 0.793787 | 0.781818 | 0.771300 |

CNN seleccionada con validación: rgb. Train de la tabla se mide sin augmentation y con el modelo en evaluación, igual que val/test. Las curvas de entrenamiento usan augmentation en RGB y umbral 0,50; no sustituyen esa tabla final. F1, precision y recall se refieren a suciedad, clase1. ROC-AUC y PR-AUC completos se conservan en los CSV.

gray: balanced accuracy train=0.7404, validación=0.7457, test=0.7571. El rendimiento parecido y moderado es compatible con infraajuste o información limitada en las imágenes; no es una prueba concluyente. No se modifica la selección con ese resultado.

rgb: balanced accuracy train=0.8036, validación=0.8206, test=0.7938. No aparece una gran brecha train-test en esta medida; el rendimiento sigue siendo imperfecto. No se modifica la selección con ese resultado.

![Gris: pérdida y accuracy durante el entrenamiento del modelo seleccionado.](../resultados/comparacion/figuras/cnn_gray_aprendizaje.png)

![RGB: pérdida y accuracy durante el entrenamiento del modelo seleccionado.](../resultados/comparacion/figuras/cnn_rgb_aprendizaje.png)


## 6. CNN: errores y generalización

![Modelo de grises: matriz de confusión y ROC en test.](../resultados/comparacion/figuras/cnn_gray_test.png)

![Modelo RGB: matriz de confusión y ROC en test.](../resultados/comparacion/figuras/cnn_rgb_test.png)

Las predicciones y errores con mayor confianza están publicados por ruta y etiqueta. Conviene distinguir falsos limpios (suciedad no detectada) de falsos sucios (revisión innecesaria). Una caída de validación a test se informa sin cambiar retrospectivamente el modelo o el umbral. RGB y gris difieren también en augmentation, normalización y arquitectura; esta comparación no aísla solo el efecto del color.

gray: 21 falsos limpios y 41 falsos sucios en 249 imágenes de test. Las rutas permiten revisar visualmente cada caso sin atribuir de antemano el error al polvo, sombras o color.

rgb: 24 falsos limpios y 27 falsos sucios en 249 imágenes de test. Las rutas permiten revisar visualmente cada caso sin atribuir de antemano el error al polvo, sombras o color.

El test histórico ya se había evaluado en versiones exploratorias. En este cierre se ejecutó un protocolo fijo y no se usó su rendimiento para ajustar hiperparámetros. La fuente de imágenes, el tamaño de val/test y posibles relaciones por instalación limitan la extrapolación. La red clasifica la imagen completa: su puntuación sigmoid no mide porcentaje de superficie sucia ni pérdida energética.


## 7. Exportación, carga y escenario integrado

| Archivo | Uso |
| --- | --- |
| arima_aeropuerto_h15.pkl | Resultado statsmodels; contrato y JSON adjunto |
| sarimax_final.pkl | Resultado statsmodels compacto; escalador final y JSON de inferencia |
| cnn_gray.pkl / cnn_rgb.pkl | Paquetes torch.save con pesos, arquitectura, umbral, preprocesamiento exacto, manifest y versiones |

Cada cuaderno final incluye carga y generación de predicciones. La carga CNN usa weights_only=True y reconstruye su arquitectura. SARIMAX genera las variables temporales, aplica el escalado y las correcciones seleccionadas. Los modelos compactos conservan coeficientes entrenados y estado final; su nobs no es el tamaño de entrenamiento. Se comprobaron inferencia desde archivo de imagen y pronósticos a +15 minutos.

La demostración enlaza clasificación y forecasting bajo dos supuestos: una imagen por panel y una pérdida energética indicada para paneles sucios. Factor = 1 - (1 - fracción limpia) x pérdida en sucios. Por ejemplo, 100 kWh, 75% limpio y pérdida supuesta 15% en sucios producen 96,25 kWh. No es una relación aprendida ni calibrada.

El escenario supone además paneles con aportaciones energéticas equivalentes. Si sus potencias o condiciones son diferentes, harían falta pesos por panel; contar imágenes no bastaría.

El ejemplo ejecutado declara pérdida supuesta=0.15 y fracción clasificada limpia=1.00. Las fotos no se identifican con mediciones de Aruba y el escenario no se puntúa con MAE/RMSE como si tuviera una verdad observada. Para calibrarlo hacen falta fotografías, limpieza y producción medida emparejadas por planta e instante.


## 8. Reproducibilidad y comprobaciones

Entorno de cierre: Python 3.13.15, Windows x64, CPU, ocho hilos de PyTorch. Las versiones exactas están en requirements-entrega.txt y entorno_verificado.json. Los coeficientes SARIMAX proceden de su ejecución histórica desde cero; se reconstruyeron y verificaron en el entorno común actual sin reajuste con test. Los tiempos históricos de distintos equipos no permiten comparar velocidades directamente.

Orden: instalar dependencias, descargar PVSDL en la revisión fijada y verificar hashes; abrir ETL; consultar/entrenar ambas familias CNN; verificar SARIMAX con la etiqueta de cierre; ejecutar demo y pruebas; generar informe. Scripts y comandos completos en README. La opción --entrenar-cnn repite las CNN desde cero. ARIMA y la búsqueda SARIMAX se repiten con sus cuadernos completos.

Pruebas registradas: 12; fallos=0; errores=0; omitidas=0. Cubren horizonte, causalidad, persistencia, objetivos sin sumar, integridad de splits, exportación, umbral cargado, calendario y escenarios. Los cuadernos finales se entregan con salidas y las recargas verificadas.

Se adjuntan notebooks, modelos finales .pkl, preprocesamiento, métricas train/validación/test, comparaciones, errores y este informe. El alcance medible pendiente para investigación futura es validar producción real y calibrar suciedad con datos emparejados. No se presentan los supuestos de ese escenario como resultados experimentales.

Fuentes: PVSDL (https://huggingface.co/datasets/asdmd/PVSDL_DATASET), Open-Meteo Historical Weather API (https://open-meteo.com/en/docs/historical-weather-api), meteorología de la entrega anterior y extras archivadas desde Pixabay. Implementación: PyTorch y statsmodels; documentación de guarda/carga y forecasting enlazada en los cuadernos y código.
