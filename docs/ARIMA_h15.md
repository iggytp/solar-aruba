# ARIMA desde cero e hiperparámetros — Solar Aruba

El experimento ha entrenado seis configuraciones ARIMA con train y ha elegido
**mixto_1_12**, con retardos AR **1 y 12**, una diferencia, sin término MA y sin
deriva. La selección se hizo por MAE en validación y se guardó antes de cargar
test. El notebook entregado está ejecutado completo y sin errores.

## Qué predice y con qué datos

Estación Queen Beatrix Airport. Variable `energia_estimada_kwh`, kWh por intervalo
de 5 minutos. Predice el **registro situado 15 minutos adelante**, tres pasos;
no suma la energía de los tres intervalos. Es energía calculada con el escenario
de 7,5 MW y factor de suciedad 1 de la entrega anterior, no producción medida.
Este modelo usa solo el histórico de energía estimada. No conecta las imágenes
con pérdidas reales por suciedad.

Se parte del dataset preparado y del contrato ya guardado. No se modifican los
valores ni las particiones, y no se escala, interpola ni imputan las ausencias.
Se conservan el calendario UTC regular y los ceros nocturnos. Los cuatro archivos
de desarrollo se verifican por SHA-256 contra el plan anterior.

| Conjunto | Registros | Observados | Ausentes | Inicio UTC | Fin UTC |
| --- | ---: | ---: | ---: | --- | --- |
| Train | 65988 | 63684 | 2304 | 2025-09-01 04:00 | 2026-04-18 06:55 |
| Validación | 21996 | 19980 | 2016 | 2026-04-18 07:00 | 2026-07-03 15:55 |
| Test | 22008 | 22008 | 0 | 2026-07-03 16:00 | 2026-09-18 01:55 |

En cada tramo solo se puntúan orígenes con valor actual y objetivo observados,
ambos dentro del tramo. Hay 63675 pronósticos en train, 19974 en validación y
22005 en test. Los instantes excluidos de las métricas siguen formando parte
del calendario al actualizar el estado: no se comprimen los huecos.

## Entrenamiento desde cero y ajuste de hiperparámetros

`ARIMA(...).fit(method="statespace", method_kwargs={"maxiter": 100},
low_memory=True)` estima los coeficientes únicamente con train. No carga pesos o
coeficientes de otro modelo. El espacio de estados permite conservar NaN.
Se exige convergencia y todas las predicciones comparables para elegir.

Los hiperparámetros son la selección de retardos, el número de diferencias,
el orden MA y la constante/deriva. Los coeficientes numéricos son parámetros
aprendidos por `.fit()`. En `order=([1, 12], 1, 0)`, la lista incluye solo los
retardos 1 y 12, no los doce primeros. La primera diferencia se calcula dentro
de ARIMA, sin diferenciar los datos dos veces.

La ACF/PACF previa de train mostraba dependencia inmediata y, en diferencias,
un pico a 12 registros (una hora). Esto justifica probar dependencia local y
horaria. Es compatible con la radiación horaria repetida a 5 minutos; no acredita
una relación física causal. La lista se fijó antes del test:

| id | orden | trend | numero_parametros | convergencia | MAE_kWh | RMSE_kWh | segundos_ajuste |
| --- | --- | --- | --- | --- | --- | --- | --- |
| mixto_1_12 | [[1, 12], 1, 0] | n | 3 | True | 6.054250 | 18.474369 | 5.355366 |
| hora_12 | [[12], 1, 0] | n | 2 | True | 6.054386 | 18.474484 | 3.432019 |
| control_110 | [1, 1, 0] | n | 2 | True | 11.352045 | 34.082580 | 1.562792 |
| errores_011 | [0, 1, 1] | n | 2 | True | 11.352053 | 34.082581 | 1.457236 |
| control_010 | [0, 1, 0] | n | 1 | True | 11.353106 | 34.082606 | 0.761309 |
| base_100 | [1, 0, 0] | c | 3 | True | 13.421885 | 33.968821 | 2.466692 |

La métrica principal es MAE: error absoluto medio, expresado en las unidades del
objetivo. RMSE penaliza más los errores grandes. No se usa MAPE por los ceros.
Los empates numéricos de MAE a 1e-6 kWh se resuelven por menos parámetros y después
menor RMSE. No es una prueba de significancia estadística. Los dos candidatos
horarios están muy próximos: una mejora mínima del mixto no demuestra una ventaja
robusta sobre `hora_12`. Se aplica el criterio fijado y se documenta esa limitación.

Coeficientes aprendidos por la configuración elegida:

```json
{
  "ar.L1": 0.00018879779713065748,
  "ar.L12": 0.8233674757298889,
  "sigma2": 119.2145503954044
}
```

El término de una hora domina al término inmediato. De forma aproximada,
el modelo relaciona el cambio actual con 0,823367 veces el cambio de una hora
antes y 0,000189 veces el cambio de cinco minutos antes. Para pronosticar tres
pasos, los cambios futuros aún desconocidos se calculan recursivamente.
`sigma2` es la varianza estimada de la innovación, en kWh².

## Evaluación temporal y controles

Se mantienen fijos los coeficientes en validación y test. El estado se actualiza
con observaciones que ya han llegado en cada origen. No se usan los valores
reales de los pasos intermedios futuros al emitir un pronóstico a tres pasos.
Es una evaluación secuencial a 15 minutos, no una previsión única de varios meses.

La implementación vectoriza el avance desde estados **filtrados** de cada
instante, no desde estados suavizados que incorporarían el futuro. Se contrastó
con `extend().forecast(3)` en fechas repartidas y cerca de huecos; el error máximo
del contraste en test fue 1.14e-13 kWh.
También se comprobaron las 19974 predicciones completas de ambos controles:
ARIMA(1,0,0) reproduce su referencia guardada; ARIMA(0,1,0) sin deriva reproduce
persistencia. Los seis tests de código incluyen alterar el futuro y comprobar
que las predicciones anteriores no cambian. Véase la documentación de
[extend de statsmodels](https://www.statsmodels.org/stable/generated/statsmodels.tsa.arima.model.ARIMAResults.extend.html).

## Resultados finales

| conjunto | modelo | pronosticos | MAE_kWh | RMSE_kWh | sesgo_kWh |
| --- | --- | --- | --- | --- | --- |
| train | Persistencia | 63675 | 10.749177 | 33.397506 | 0.000000 |
| train | mixto_1_12 | 63675 | 6.018939 | 18.920453 | -0.000000 |
| validacion | Persistencia | 19974 | 11.353106 | 34.082606 | -0.055868 |
| validacion | mixto_1_12 | 19974 | 6.054250 | 18.474369 | -0.014599 |
| test | Persistencia | 22005 | 11.343141 | 34.361056 | 0.049052 |
| test | mixto_1_12 | 22005 | 6.058166 | 18.861886 | 0.007255 |

Train es una evaluación **in-sample** con coeficientes estimados con todo train;
validación y test son posteriores al período de ajuste. No se reentrena con
train+validación antes de test. La selección escrita está en
`resultados/arima_h15/seleccion_validacion.json`.

El MAE de train y test del elegido es parecido (6,018939 y 6,058166 kWh), sin una
gran degradación aparente en esta partición. No basta para descartar todo
sobreajuste ni demostrar rendimiento en otras plantas o fechas. El test también
mejora a persistencia, manteniendo la configuración elegida sin cambios.

![Comparación en validación y residuos en test](../resultados/arima_h15/comparacion_y_residuos.png)

![Pronósticos a 15 minutos en la primera semana de test](../resultados/arima_h15/pronosticos_test_semana.png)

## Errores y límites

El mayor error absoluto del test ocurre desde 2026-07-18 19:45:00+00:00,
para 2026-07-18 20:00:00+00:00: real estimada 353.190,
pronóstico 88.195 y error 264.996
kWh. Los mayores errores completos están en `mayores_errores_test.csv`.
La dependencia de cambios pasados puede fallar cuando el cambio siguiente
se aparta del observado una hora antes. No se atribuye el fallo a una causa
meteorológica concreta sin contrastar esos datos.

ARIMA no impone energía no negativa. Se conservan las predicciones originales:
no se introduce un recorte decidido después de ver test.

| conjunto | pronosticos_negativos | minimo_kWh |
| --- | --- | --- |
| train | 3136 | -94.268695 |
| validacion | 1004 | -92.231791 |
| test | 1080 | -99.290896 |

Los negativos al terminar la producción y la repetición horaria de la radiación
son límites visibles del modelo y del escenario. Las métricas por objetivo cero
o positivo están en `metricas_por_segmento.csv`; no se confunden con una
clasificación astronómica de día/noche. Los ceros no invalidan MAE ni RMSE.

Solo se ha probado una estación, una partición temporal y una búsqueda pequeña.
No hay exógenas meteorológicas, estacionalidad diaria explícita ni calibración
con producción real o porcentaje de paneles sucios. Este trabajo entrega la
parte **ARIMA**; el CNN y el SARIMAX son otros modelos del proyecto y no se dan
por completados con este experimento.

## Archivos y reproducción

- `notebooks/forecasting_energia.ipynb`: cuaderno anterior de Andrea; selecciona
  la serie, define y guarda el contrato y las particiones, entrena el primer
  ARIMA, compara persistencia y prepara el plan de seis configuraciones.
- `notebooks/arima_forecasting_h15.ipynb`: notebook ejecutado y comentado.
- `src/arima_forecasting.py`: ajuste y evaluador con guardas y controles.
- `data/processed/aeropuerto_5min_h15_v1/`: contrato, particiones congeladas,
  plan y referencias previas. La energía procede de `data/aruba_cruzado_5min_con_energia.csv`.
- `resultados/arima_h15/`: búsqueda, parámetros, métricas, predicciones, errores,
  selección y figuras. Los seis órdenes son configuraciones de este ARIMA;
  el modelo final exportado es la configuración seleccionada.
- `models/arima_aeropuerto_h15.pkl` y `.json`: modelo y sus metadatos.
- `requirements-arima.txt`: dependencias directas con versiones comprobadas.

Verificado con Python 3.13.15. Desde la raíz de la copia de trabajo, en PowerShell:

El segundo notebook lee los CSV y JSON que produjo el primero; no depende de
mantener abiertas sus variables en Jupyter. Como esos archivos están incluidos,
se puede ejecutar directamente el segundo. El primero conserva la preparación
y el razonamiento. `.gitattributes` evita que los cambios automáticos de finales
de línea alteren las huellas SHA-256 de las fuentes al descargar el repositorio.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-arima.txt
.\.venv\Scripts\python.exe scripts/ejecutar_arima.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

No hace falta activar el entorno ni cambiar la política de PowerShell.
También se puede abrir el notebook con ese mismo entorno y ejecutar sus celdas
en orden. El script guarda los resultados de la ejecución y no utiliza los
notebooks de imágenes ni sus procesos de descarga.

## Cargar el modelo y pronosticar

El pickle conserva los coeficientes aprendidos con los 65988 registros de train
y el estado al final de validación, **2026-07-03 15:55 UTC**. Su representación es
compacta: el objeto guarda el último registro con su estado previo conocido;
su `nobs` no representa el tamaño de entrenamiento. La compactación comprueba
que conserva exactamente los coeficientes y los pronósticos del ajuste completo.
El tamaño de train, fechas y parámetros figuran en el JSON adjunto.

```python
from statsmodels.tsa.arima.model import ARIMAResults

modelo = ARIMAResults.load("models/arima_aeropuerto_h15.pkl")
predicciones = modelo.forecast(steps=3)
print(predicciones)                 # 16:00, 16:05 y 16:10 UTC
print(predicciones.iloc[-1])        # horizonte de 15 minutos desde 15:55
```

Para avanzar a otra fecha hay que incorporar las observaciones que faltan desde
ese estado, en una serie UTC cada 5 minutos, sin saltarse las ausencias:
`modelo = modelo.extend(nuevas_observaciones)`. Esto actualiza su estado sin
reestimar coeficientes. El notebook demuestra carga y actualización con el
primer registro de test y comprueba su pronóstico a +15 minutos.
No se requiere otro archivo de escalado o imputación.

La representación y los órdenes admitidos están documentados en
[ARIMA de statsmodels](https://www.statsmodels.org/stable/generated/statsmodels.tsa.arima.model.ARIMA.html).
Las versiones exactas usadas se conservan también en el JSON del modelo.
