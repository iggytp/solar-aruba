"""Genera comparaciones, informe y datos de su PDF con resultados reales."""
from pathlib import Path
import json
from datetime import datetime
from zoneinfo import ZoneInfo

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

ROOT = Path(__file__).resolve().parents[1]


def md_table(headers, rows):
    def value(x): return f"{x:.6f}" if isinstance(x, float) else str(x)
    return "\n".join(["| "+" | ".join(headers)+" |", "| "+" | ".join(["---"]*len(headers))+" |"] +
                     ["| "+" | ".join(value(v) for v in row)+" |" for row in rows])


def main():
    out = ROOT / "resultados/comparacion"
    figures = out / "figuras"
    figures.mkdir(parents=True, exist_ok=True)
    docs = ROOT / "docs"
    docs.mkdir(exist_ok=True)
    verification = json.loads((out / "verificacion_pruebas.json").read_text())
    assert verification["correcto"] and not verification["omitidas"]
    image_contract = json.loads((ROOT / "data/processed/images_v1/contrato_imagenes.json").read_text())
    manifest = pd.read_csv(ROOT / "data/processed/images_v1/manifest.csv")
    image_metrics = pd.read_csv(out / "clasificacion_final.csv")
    cnn_choice = json.loads((out / "seleccion_cnn.json").read_text())
    a = pd.read_csv(ROOT / "resultados/arima_h15/metricas_train_validacion_test.csv")
    a.loc[a.modelo.ne("Persistencia"), "modelo"] = "ARIMA"
    s = pd.read_csv(ROOT / "resultados/sarimax_h15/metricas_train_validacion_test.csv")
    forecasting = pd.concat([a, s.loc[s.modelo.eq("SARIMAX final")]], ignore_index=True)
    forecasting.to_csv(out / "forecasting_final.csv", index=False, lineterminator="\n")
    validation = forecasting.loc[forecasting.conjunto.eq("validacion") & forecasting.modelo.ne("Persistencia")]
    chosen_forecast = validation.sort_values("MAE_kWh").iloc[0].modelo
    model_selection = {"forecasting": chosen_forecast, "forecasting_criterion": "MAE en validacion",
                       "cnn": cnn_choice["family"], "cnn_criterion": "balanced_accuracy en validacion",
                       "test_used_for_selection": False, "historical_test_previously_evaluated": True}
    (out / "seleccion_modelos.json").write_text(json.dumps(model_selection, indent=2), encoding="utf-8")
    (ROOT / "models/seleccion_modelos.json").write_text(json.dumps(model_selection, indent=2), encoding="utf-8")
    assert chosen_forecast == "SARIMAX final", "Actualizar demostración si cambia el ganador de validación"

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 11, "axes.labelsize": 9})
    ap = pd.read_csv(ROOT / "resultados/arima_h15/predicciones_test_modelo_elegido.csv", index_col=0)
    sp = pd.read_csv(ROOT / "resultados/sarimax_h15/predicciones_cierre_test.csv", index_col=0)
    assert ap.index.equals(sp.index)
    np.testing.assert_allclose(ap.real_kwh, sp.real_kwh, atol=1e-10, rtol=0)
    dates = pd.to_datetime(sp.fecha_objetivo, utc=True)
    week = dates < dates.iloc[0]+pd.Timedelta(days=7)
    fig, ax = plt.subplots(figsize=(7.1, 2.8))
    ax.plot(dates[week], sp.real_kwh[week], label="Objetivo estimado", c="black", lw=1.2)
    ax.plot(dates[week], ap.arima_kwh[week], label="ARIMA", alpha=.75, lw=.8)
    ax.plot(dates[week], sp.sarimax_final_kwh[week], label="SARIMAX final", alpha=.85, lw=.8)
    ax.set(xlabel="Fecha objetivo (UTC)", ylabel="kWh por intervalo de 5 min", title="Test: pronósticos a +15 minutos")
    ax.legend(ncol=3, fontsize=8); fig.autofmt_xdate(); fig.tight_layout()
    fig.savefig(figures / "forecast_test.png", dpi=200); plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(7.1,2.7))
    for ax, pred, name in ((axes[0], ap.arima_kwh, "ARIMA"), (axes[1], sp.sarimax_final_kwh, "SARIMAX final")):
        ax.hist(sp.real_kwh-pred, bins=60, log=True, color="#26718c")
        ax.set(title=name, xlabel="Objetivo - predicción (kWh)", ylabel="Recuento (log)")
    fig.tight_layout(); fig.savefig(figures / "residuos_forecasting.png", dpi=200); plt.close(fig)
    for mode in ("gray", "rgb"):
        folder = ROOT / f"resultados/cnn_{mode}"
        test = pd.read_csv(folder / "predicciones_test.csv")
        fig, axes = plt.subplots(1,2,figsize=(7.1,2.8))
        ConfusionMatrixDisplay.from_predictions(test.es_sucio,test.prediccion,display_labels=["Limpio","Sucio"], ax=axes[0],colorbar=False)
        RocCurveDisplay.from_predictions(test.es_sucio,test.probabilidad_sucio,ax=axes[1])
        fig.suptitle("CNN "+mode+": test, umbral fijado en validación")
        fig.tight_layout(); fig.savefig(figures / f"cnn_{mode}_test.png", dpi=200); plt.close(fig)
        choice = cnn_choice["selections"][mode]["candidate"]
        history = pd.read_csv(folder / f"history_{choice}.csv")
        fig, axes = plt.subplots(1,2,figsize=(7.1,2.7))
        history.plot(x="epoch",y=["train_loss","val_loss"],ax=axes[0])
        history.plot(x="epoch",y=["train_accuracy_augmented","val_accuracy_050"],ax=axes[1])
        axes[0].set_ylabel("BCE ponderada"); axes[1].set_ylabel("Accuracy durante entrenamiento")
        for ax in axes: ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(figures / f"cnn_{mode}_aprendizaje.png",dpi=200); plt.close(fig)

    pages = []
    def page(title):
        item = {"title":title,"blocks":[]}; pages.append(item); return item["blocks"]
    def paragraph(blocks,text):
        for old,new in {"batch32":"batch 32", "LR0":"LR 0", "weight_decay0":"weight_decay 0",
                        "máximo25":"máximo 25", "tras4":"tras 4", "paciencia2":"paciencia 2",
                        "umbral0":"umbral 0", "Python3":"Python 3", "Con75":"Con 75",
                        "supuesta15":"supuesta 15", "producen96":"producen 96"}.items():
            text = text.replace(old,new)
        blocks.append({"type":"paragraph","text":text})
    def table(blocks,headers,rows): blocks.append({"type":"table","headers":headers,"rows":rows})
    def figure(blocks,name,caption): blocks.append({"type":"figure","path":"resultados/comparacion/figuras/"+name,"caption":caption})
    b = page("1. Problema, alcance y fuentes")
    paragraph(b,"Se estudian dos tareas: clasificar imágenes como limpias o sucias y pronosticar energía estimada a 15 minutos. Los modelos previstos son CNN, ARIMA y SARIMAX. Gris y RGB son alternativas del clasificador. Persistencia es una referencia, no un modelo entrenado adicional.")
    paragraph(b,"El objetivo energético es energia_estimada_kwh: kWh asociados a un intervalo de cinco minutos. Se predice el registro situado tres pasos adelante; no se suman los próximos quince minutos. Estación: Queen Beatrix Airport, calendario UTC.")
    paragraph(b,"La energía se calculó con radiación, temperatura y viento mediante un escenario simplificado de potencia nominal 7,5 MW y factor de suciedad 1. No es generación medida ni se afirma que esa sea la potencia real de la planta del aeropuerto. Las fotos PVSDL y las extras no están emparejadas con esa estación o sus fechas.")
    table(b,["Rama","Entrada","Preparación y trazabilidad"],[
        ["Forecasting","Meteorología + radiación histórica","CSV cruzado y energía estimada; contrato y particiones congeladas"],
        ["Imágenes","PVSDL fijado + 13 extras archivadas","Manifest común, hashes, exclusiones y estadísticas de train"]])
    paragraph(b,"Los dos cuadernos de ARIMA se conectan por train.csv, validacion.csv, test.csv, contrato.json y plan_busqueda.json. El primero prepara el experimento y la referencia inicial; el segundo ejecuta la comparación. SARIMAX reutiliza sus fechas y objetivos. Las CNN comparten un manifest y no dependen de tensores previos de otro ordenador.")

    b = page("2. Forecasting: diseño y resultados")
    table(b,["Conjunto","Registros","Observados","Ausentes"],[["Train",65988,63684,2304],["Validación",21996,19980,2016],["Test",22008,22008,0]])
    paragraph(b,"Los coeficientes se estiman con train; validación elige hiperparámetros; test informa del resultado final. Se conservan NaN y ceros nocturnos. Se puntúan orígenes y objetivos observados dentro del mismo tramo. El estado incorpora solo datos disponibles hasta cada origen. Los parámetros no se reajustan en validación o test.")
    table(b,["Modelo","Configuración final","Variables y tratamiento"],[
        ["ARIMA","AR=[1,12], d=1, q=0, sin deriva","Histórico energético; seis configuraciones comparadas"],
        ["SARIMAX","(1,0,0)(1,0,0,12), constante","Hora seno/coseno escalados con train; no negatividad y horas sin producción inferidas en train"]])
    paragraph(b,"La dependencia de doce registros equivale a una hora, compatible con la radiación horaria repetida. No es estacionalidad diaria: esta correspondería a 288 registros. SARIMAX probó seis configuraciones, cuatro convergentes, y comparó variables; el final temporal redujo complejidad y coste sin empeorar la validación.")
    table(b,["Conjunto","Modelo","n","MAE kWh","RMSE kWh"],forecasting[["conjunto","modelo","pronosticos","MAE_kWh","RMSE_kWh"]].values.tolist())
    paragraph(b,f"Selección de forecasting por MAE de validación: {chosen_forecast}. La diferencia con ARIMA es pequeña y no demuestra superioridad estadística. En test ARIMA presenta menor MAE y SARIMAX menor RMSE; se conserva el criterio de validación. Train de SARIMAX excluye tres registros iniciales por el lag15 histórico: sus métricas in-sample usan 63672 orígenes frente a 63675 en ARIMA. Validación y test comparten exactamente sus orígenes.")
    for model_name in ("ARIMA", "SARIMAX final"):
        measured = forecasting.loc[forecasting.modelo.eq(model_name)].set_index("conjunto")
        gap = measured.loc["test", "MAE_kWh"]-measured.loc["train", "MAE_kWh"]
        paragraph(b,f"{model_name}: diferencia de MAE test menos train = {gap:.6f} kWh. La brecha es pequeña en esta partición; no demuestra por sí sola ausencia de sobreajuste ni generalización a otras plantas.")

    b = page("3. Forecasting: errores y límites")
    figure(b,"forecast_test.png","Misma estación, fechas, objetivos y horizonte para ambos modelos.")
    figure(b,"residuos_forecasting.png","Residuos finales en test; recuento en escala logarítmica para ver las colas.")
    paragraph(b,"La proyección desde estados filtrados se contrastó con el forecast nativo. SARIMAX reproduce las métricas históricas y añade train y recarga verificadas. Parte de su mejora procede de las restricciones: el MAE de test pasa de 8,924388 sin corregir a 6,101758 con el pipeline final. Deben conservarse esas reglas en inferencia. Las horas inferidas en train no constituyen una ley universal de amanecer y atardecer.")
    paragraph(b,"Los mayores errores coinciden con cambios que no se explican bien por el histórico reciente. No se asigna una causa meteorológica concreta sin contrastar esos datos. Una única partición, valores energéticos calculados y repetición horaria limitan la generalización. No se presentan estas métricas como validación de una planta real.")

    b = page("4. Imágenes: datos y entrenamiento desde cero")
    paragraph(b,f"Se corrigió la discrepancia entre el inventario versionado y salidas de otros ordenadores. Fuente congelada: {image_contract['registros_originales']} imágenes; selección final: {image_contract['registros_finales']}. Hay 31 exclusiones por grupos duplicados/cercanos y dos imágenes en cuarentena por etiquetas diferentes dentro de un grupo candidato. El carácter heurístico de los grupos está documentado: no prueba que una etiqueta sea incorrecta ni independencia por instalación.")
    counts = pd.crosstab(manifest.split,manifest.es_sucio).reindex(["train","val","test"])
    table(b,["Split","Limpias 0","Sucias 1","Total"],[[i,int(r[0]),int(r[1]),int(r.sum())] for i,r in counts.iterrows()])
    paragraph(b,"Se conservan los splits y etiquetas de la fuente; las imágenes extra mantienen la etiqueta limpia decidida por el equipo. Las exclusiones no borran los originales. Hash por imagen, manifest y estadísticas de train quedan publicados. El scraping está desactivado; la caché se regenera y no filtra por presencia de archivos .npy.")
    p = image_contract["preprocesamiento"]
    paragraph(b,f"Gris: EXIF, conversión L, pad 224x224 con relleno 128 y LANCZOS; [0,1] y normalización de train (media={p['gray_mean']:.9f}, std={p['gray_std']:.9f}). RGB: EXIF, pad 224x224 negro, BILINEAR y constantes ImageNet por canal. En RGB se añade augmentation solo en train. Estas constantes no son pesos preentrenados.")
    ranking = pd.concat([pd.read_csv(ROOT/f"resultados/cnn_{m}/candidatos_validacion.csv") for m in ("gray","rgb")],ignore_index=True)
    table(b,["Candidato","Parámetros","Épocas","Mejor época","Umbral","BA val"],ranking[["candidate","parameters","epochs","best_epoch","threshold","balanced_accuracy"]].values.tolist())
    paragraph(b,"Convoluciones 3x3, ReLU, MaxPool, pooling global y cabeza densa con un logit. Se comparan profundidad, BatchNorm y Dropout según las configuraciones guardadas. BCEWithLogitsLoss con pos_weight de train; batch32; LR0,001; weight_decay0,0001; máximo25 épocas; parada tras4 sin mejora; scheduler a la mitad con paciencia2. Adam para gris y AdamW para RGB. Se restauran pesos por val_loss. No se utiliza ResNet ni transferencia de aprendizaje.")
    architecture_rows = []
    for family in ("gray", "rgb"):
        model_plan = json.loads((ROOT / f"resultados/cnn_{family}/plan_previo.json").read_text())
        for name, cfg in model_plan["configurations"].items():
            architecture_rows.append([name, "/".join(map(str,cfg["channels"])), "Sí" if cfg["batchnorm"] else "No", cfg["dropout"], cfg["hidden"]])
    table(b,["Arquitectura","Filtros conv.","BatchNorm","Dropout","Densa"],architecture_rows)
    paragraph(b,"Cada convolución usa kernel3x3, stride1 y padding1; MaxPool2 reduce a la mitad. La cabeza aplica AdaptiveAvgPool, capa densa, ReLU, Dropout cuando corresponde y un logit. Sigmoid solo se utiliza al convertir la salida en puntuación para inferencia.")

    b = page("5. CNN: selección, métricas y aprendizaje")
    paragraph(b,"Se ajusta el umbral en val entre 0,20 y 0,80 en pasos de 0,01, maximizando balanced accuracy; empate por cercanía a 0,50. La arquitectura se elige con la misma métrica y menor número de parámetros en empate. La familia ganadora también se fija con validación antes de evaluar test.")
    table(b,["Familia","Split","n","Accuracy","BA","Recall sucio","F1 sucio"],image_metrics[["familia","conjunto","muestras","accuracy","balanced_accuracy","recall_sucio","f1_sucio"]].values.tolist())
    paragraph(b,f"CNN seleccionada con validación: {cnn_choice['family']}. Train de la tabla se mide sin augmentation y con el modelo en evaluación, igual que val/test. Las curvas de entrenamiento usan augmentation en RGB y umbral0,50; no sustituyen esa tabla final. F1, precision y recall se refieren a suciedad, clase1. ROC-AUC y PR-AUC completos se conservan en los CSV.")
    for family in ("gray", "rgb"):
        measured = image_metrics.loc[image_metrics.familia.eq(family)].set_index("conjunto")
        tr, va, te = [float(measured.loc[key,"balanced_accuracy"]) for key in ("train","val","test")]
        interpretation = "La brecha requiere considerar sobreajuste o diferencias de distribución." if tr-te > .05 else ("El rendimiento parecido y moderado es compatible con infraajuste o información limitada en las imágenes; no es una prueba concluyente." if tr < .8 else "No aparece una gran brecha train-test en esta medida; el rendimiento sigue siendo imperfecto.")
        paragraph(b,f"{family}: balanced accuracy train={tr:.4f}, validación={va:.4f}, test={te:.4f}. {interpretation} No se modifica la selección con ese resultado.")
    figure(b,"cnn_gray_aprendizaje.png","Gris: pérdida y accuracy durante el entrenamiento del modelo seleccionado.")
    figure(b,"cnn_rgb_aprendizaje.png","RGB: pérdida y accuracy durante el entrenamiento del modelo seleccionado.")

    b = page("6. CNN: errores y generalización")
    figure(b,"cnn_gray_test.png","Modelo de grises: matriz de confusión y ROC en test.")
    figure(b,"cnn_rgb_test.png","Modelo RGB: matriz de confusión y ROC en test.")
    paragraph(b,"Las predicciones y errores con mayor confianza están publicados por ruta y etiqueta. Conviene distinguir falsos limpios (suciedad no detectada) de falsos sucios (revisión innecesaria). Una caída de validación a test se informa sin cambiar retrospectivamente el modelo o el umbral. RGB y gris difieren también en augmentation, normalización y arquitectura; esta comparación no aísla solo el efecto del color.")
    for family in ("gray", "rgb"):
        errors = pd.read_csv(ROOT / f"resultados/cnn_{family}/predicciones_test.csv")
        fn = int((errors.es_sucio.eq(1)&errors.prediccion.eq(0)).sum())
        fp = int((errors.es_sucio.eq(0)&errors.prediccion.eq(1)).sum())
        paragraph(b,f"{family}: {fn} falsos limpios y {fp} falsos sucios en {len(errors)} imágenes de test. Las rutas permiten revisar visualmente cada caso sin atribuir de antemano el error al polvo, sombras o color.")
    paragraph(b,"El test histórico ya se había evaluado en versiones exploratorias. En este cierre se ejecutó un protocolo fijo y no se usó su rendimiento para ajustar hiperparámetros. La fuente de imágenes, el tamaño de val/test y posibles relaciones por instalación limitan la extrapolación. La red clasifica la imagen completa: su puntuación sigmoid no mide porcentaje de superficie sucia ni pérdida energética.")

    b = page("7. Exportación, carga y escenario integrado")
    table(b,["Archivo","Uso"],[
        ["arima_aeropuerto_h15.pkl","Resultado statsmodels; contrato y JSON adjunto"],
        ["sarimax_final.pkl","Resultado statsmodels compacto; escalador final y JSON de inferencia"],
        ["cnn_gray.pkl / cnn_rgb.pkl","Paquetes torch.save con pesos, arquitectura, umbral, preprocesamiento exacto, manifest y versiones"]])
    paragraph(b,"Cada cuaderno final incluye carga y generación de predicciones. La carga CNN usa weights_only=True y reconstruye su arquitectura. SARIMAX genera las variables temporales, aplica el escalado y las correcciones seleccionadas. Los modelos compactos conservan coeficientes entrenados y estado final; su nobs no es el tamaño de entrenamiento. Se comprobaron inferencia desde archivo de imagen y pronósticos a +15 minutos.")
    demo = json.loads((out / "demo_escenario.json").read_text(encoding="utf-8"))
    paragraph(b,"La demostración enlaza clasificación y forecasting bajo dos supuestos: una imagen por panel y una pérdida energética indicada para paneles sucios. Factor = 1 - (1 - fracción limpia) x pérdida en sucios. Por ejemplo, 100 kWh, 75% limpio y pérdida supuesta15% en sucios producen96,25 kWh. No es una relación aprendida ni calibrada.")
    paragraph(b,"El escenario supone además paneles con aportaciones energéticas equivalentes. Si sus potencias o condiciones son diferentes, harían falta pesos por panel; contar imágenes no bastaría.")
    paragraph(b,f"El ejemplo ejecutado declara pérdida supuesta={demo['perdida_sucia_supuesta']:.2f} y fracción clasificada limpia={demo['fraccion_limpia_supuesta']:.2f}. Las fotos no se identifican con mediciones de Aruba y el escenario no se puntúa con MAE/RMSE como si tuviera una verdad observada. Para calibrarlo hacen falta fotografías, limpieza y producción medida emparejadas por planta e instante.")

    b = page("8. Reproducibilidad y comprobaciones")
    paragraph(b,"Entorno de cierre: Python3.13.15, Windows x64, CPU, ocho hilos de PyTorch. Las versiones exactas están en requirements-entrega.txt y entorno_verificado.json. Los coeficientes SARIMAX proceden de su ejecución histórica desde cero; se reconstruyeron y verificaron en el entorno común actual sin reajuste con test. Los tiempos históricos de distintos equipos no permiten comparar velocidades directamente.")
    paragraph(b,"Orden: instalar dependencias, descargar PVSDL en la revisión fijada y verificar hashes; abrir ETL; consultar/entrenar ambas familias CNN; verificar SARIMAX con la etiqueta de cierre; ejecutar demo y pruebas; generar informe. Scripts y comandos completos en README. La opción --entrenar-cnn repite las CNN desde cero. ARIMA y la búsqueda SARIMAX se repiten con sus cuadernos completos.")
    paragraph(b,f"Pruebas registradas: {verification['pruebas']}; fallos={verification['fallos']}; errores={verification['errores']}; omitidas={verification['omitidas']}. Cubren horizonte, causalidad, persistencia, objetivos sin sumar, integridad de splits, exportación, umbral cargado, calendario y escenarios. Los cuadernos finales se entregan con salidas y las recargas verificadas.")
    paragraph(b,"Se adjuntan notebooks, modelos finales .pkl, preprocesamiento, métricas train/validación/test, comparaciones, errores y este informe. El alcance medible pendiente para investigación futura es validar producción real y calibrar suciedad con datos emparejados. No se presentan los supuestos de ese escenario como resultados experimentales.")
    paragraph(b,"Fuentes: PVSDL (https://huggingface.co/datasets/asdmd/PVSDL_DATASET), Open-Meteo Historical Weather API (https://open-meteo.com/en/docs/historical-weather-api), meteorología de la entrega anterior y extras archivadas desde Pixabay. Implementación: PyTorch y statsmodels; documentación de guarda/carga y forecasting enlazada en los cuadernos y código.")

    doc = {"title":"Solar Aruba - entrenamiento y comparación de modelos", "date": datetime.now(ZoneInfo("Europe/Madrid")).date().isoformat(),
           "pages": pages, "selection": model_selection, "verification": verification}
    (docs / "informe_datos.json").write_text(json.dumps(doc,ensure_ascii=False,indent=2),encoding="utf-8")
    markdown = ["# "+doc["title"], "Fecha de cierre: "+doc["date"]]
    for item in pages:
        markdown.append("\n## "+item["title"]+"\n")
        for block in item["blocks"]:
            if block["type"] == "paragraph": markdown.append(block["text"]+"\n")
            elif block["type"] == "table": markdown.append(md_table(block["headers"], block["rows"])+"\n")
            else: markdown.append(f"![{block['caption']}](../{block['path']})\n")
    (docs / "INFORME_MODELOS.md").write_text("\n".join(markdown),encoding="utf-8")
    print("Informe, comparaciones y selección generados con resultados verificados.")


if __name__ == "__main__": main()
