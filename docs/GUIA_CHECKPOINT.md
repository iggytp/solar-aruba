# Guía del checkpoint: entender y defender el proyecto

## Recorrido del trabajo

Datos meteorológicos y radiación -> cruce por estación/UTC -> energía calculada ->
primer cuaderno de forecasting (contrato, particiones, referencia y plan) -> ARIMA
y SARIMAX entrenados y comparados -> .pkl y predicción. En paralelo: fotos ->
inventario y exclusiones -> transformaciones -> CNN desde cero -> .pkl y clase.
La demostración enlaza las salidas bajo supuestos; no prueba pérdidas reales.

## Preguntas que conviene saber responder

**¿Qué predecimos exactamente?**
El valor de energia_estimada_kwh del registro situado quince minutos adelante.
La frecuencia es cinco minutos, así que son tres pasos. Cada valor representa
kWh de un intervalo de cinco minutos; no sumamos la energía de quince minutos.

**¿Es generación medida de Aruba?**
No. Se calcula un escenario con radiación, temperatura, viento, potencia nominal
7,5 MW y factor de suciedad1. Los registros meteorológicos corresponden a Aruba,
pero no se afirma que la planta del aeropuerto tenga esa potencia ni que el CSV
sea producción medida. Los errores evalúan ese objetivo estimado.

**¿Cómo se conectan los dos cuadernos de ARIMA?**
El primero prepara la serie y guarda CSV, contrato y plan; además entrena un
primer ARIMA(1,0,0) y compara persistencia. El segundo lee esos archivos, verifica
su integridad, compara seis configuraciones, evalúa test y exporta el elegido.
No se necesitan variables abiertas en el kernel del otro cuaderno.

**¿Qué hacen train, validación y test?**
Train aprende coeficientes o pesos. Validación elige configuraciones, épocas y
umbrales. Test informa del resultado final. En forecasting la separación es
cronológica; las observaciones que ya llegaron actualizan el estado, sin volver
a ajustar coeficientes ni consultar los valores futuros del pronóstico.

**¿Qué significa entrenar desde cero usando librerías?**
Las CNN parten de pesos iniciales aleatorios y los actualizan con train. ARIMA y
SARIMAX estiman sus coeficientes con nuestra serie. Las librerías implementan los
algoritmos; no se cargan coeficientes preentrenados de otro modelo. Las constantes
de normalización RGB ImageNet no equivalen a usar pesos de una red preentrenada.

**¿Parámetros e hiperparámetros son lo mismo?**
No. El orden, los retardos, el número de capas, el dropout o la tasa de aprendizaje
son configuraciones. Los coeficientes AR y los pesos de convoluciones se aprenden
durante entrenamiento. Nosotros comparamos configuraciones usando validación.

**¿Qué es persistencia y para qué sirve?**
Predecir que el valor a +15 minutos será igual al actual. Es una referencia
exigente porque la radiación horaria se repite en los registros de cinco minutos.
ARIMA(0,1,0) sin deriva reproduce sus predicciones y permite verificar el evaluador.

**¿Por qué importan los retardos1 y12?**
Representan cinco minutos y una hora. En diferencias apareció dependencia horaria,
compatible con la repetición de la radiación. Un día son288 pasos, no12. El ARIMA
elegido utiliza solo los retardos indicados, no todos los del1 al12.

**¿Qué añade el SARIMAX final?**
Una componente estacional de una hora y seno/coseno de la hora local. Se probaron
variables meteorológicas, pero la comparación favoreció la variante temporal por
rendimiento y menor complejidad. Aplica además las restricciones que se escogieron
en validación; estas deben acompañar la inferencia exportada.

**¿Qué problemas reales hubo?**
Inventarios de imágenes distintos entre ordenadores, tensores antiguos sin una
exportación reciente verificada, casi duplicados entre splits, diferencia entre
guardar pesos y entregar una inferencia completa, y manejo correcto del horizonte
y las ausencias. El cierre publica hashes, manifest, estadísticas, selecciones,
recargas y pruebas que permiten enseñar la solución concreta.

**¿Por qué no quitar las filas de energía ausente?**
Comprimiríamos el calendario: doce filas dejarían de equivaler a una hora. Se
conserva NaN y se omiten de las métricas los objetivos sin observación. En cada
estación hay4320 registros ausentes, equivalentes a15 días de intervalos de cinco
minutos;8640 es el total de dos estaciones, no8640 días.

**¿Qué hace la CNN y qué significan sus dimensiones?**
Un lote es batch x canales x alto x ancho. Usamos32 imágenes y224x224; los canales
son1 en gris y3 en RGB. Sale un logit por imagen. BCEWithLogitsLoss usa etiquetas
binarias float; sigmoid transforma el logit en una puntuación y el umbral elegido
en validación decide la clase. Las capas y pérdidas de otra configuración podrían
requerir otro tipo de etiqueta.

**¿Qué hacen pos_weight y balanced accuracy?**
Hay más limpias que sucias. pos_weight usa el balance de train para ponderar la
pérdida de la clase sucia. Balanced accuracy promedia los recalls de ambas clases.
Precision, recall y F1 de suciedad ayudan a distinguir falsas alarmas de suciedad
que el modelo deja sin detectar.

**¿Un resultado0,7 significa70% del panel sucio?**
No. Es una puntuación del clasificador para la clase sucia, no área sucia ni
porcentaje de pérdida energética. La red clasifica la imagen completa.
es_sucio=1 significa clase sucia; soiling_factor=1 significa ausencia de pérdida:
son variables distintas y sus unos tienen significados distintos.

**¿Cómo pasamos de imágenes a energía?**
Solo como escenario: asumiendo una imagen por panel, se obtiene una fracción
clasificada limpia y se introduce una pérdida por panel sucio. Factor =
1-(1-fracción limpia)*pérdida supuesta. Con75% limpio y pérdida15% en sucios,
100 kWh limpios se convierten en96,25 kWh de escenario. Hace falta producción real
emparejada para calibrar esa relación.

**¿Qué modelo es mejor?**
Hay dos tareas y dos elecciones: CNN por balanced accuracy de validación;
forecasting por MAE de validación. No se compara una accuracy con un error en kWh.
Los nombres y valores definitivos están en resultados/comparacion y el informe.
Un resultado de test mejor no autoriza a cambiar retrospectivamente la selección.

**¿Por qué puede aparecer nobs=1 en un .pkl entrenado?**
La exportación es compacta: conserva los coeficientes aprendidos y el estado
final necesario para continuar pronosticando. El tamaño de train está documentado
en metadatos. La compactación comprueba que las predicciones se conservan; no
significa que los coeficientes se hayan entrenado con una sola observación.
