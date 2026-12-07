"""ARIMA a 15 minutos: ajuste, evaluación causal y exportación reproducible.

Los seis candidatos son ARIMA sin variables exógenas y sin tendencia temporal.
El evaluador vectoriza el pronóstico desde cada estado FILTRADO, nunca desde
estados suavizados. Se contrasta con extend().forecast() antes de seleccionar.
"""

from __future__ import annotations

import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

EXPERIMENTO = "aeropuerto_5min_h15_v1"
ATOL_PRED = 1e-7  # kWh; precisión numérica, muy inferior a la precisión del dato.
RTOL_PRED = 1e-9


def cargar_desarrollo(raiz):
    """Verifica las fuentes congeladas; no abre test durante la búsqueda."""
    carpeta = Path(raiz) / "data" / "processed" / EXPERIMENTO
    plan = json.loads((carpeta / "plan_busqueda_arima_v1" / "plan_busqueda.json").read_text(encoding="utf-8"))
    for nombre, archivo in plan["archivos_fuente"].items():
        huella = hashlib.sha256((carpeta / archivo).read_bytes()).hexdigest()
        if huella != plan["sha256_fuentes"][nombre]:
            raise ValueError(f"Fuente modificada: {nombre}")
    contrato = json.loads((carpeta / "contrato.json").read_text(encoding="utf-8"))
    if (contrato["frecuencia_minutos"], contrato["pasos_pronostico"], contrato["horizonte_minutos"]) != (5, 3, 15):
        raise ValueError("El evaluador requiere el contrato 5 min / horizonte 15 min")
    series = {nombre: cargar_serie(carpeta, contrato, nombre) for nombre in ("train", "validacion")}
    if series["train"].index[-1] + pd.Timedelta(minutes=5) != series["validacion"].index[0]:
        raise ValueError("Train y validación no son consecutivos")
    referencia = pd.read_csv(carpeta / plan["archivos_fuente"]["origenes"], encoding="utf-8-sig")
    for columna in ("fecha_origen", "fecha_objetivo"):
        referencia[columna] = pd.to_datetime(referencia[columna], utc=True)
    referencia = referencia.set_index("fecha_origen")
    tabla = tabla_objetivos(series["validacion"], 3)
    pd.testing.assert_index_equal(tabla.index.rename("fecha_origen"), referencia.index)
    if len(tabla) != plan["protocolo"]["numero_origenes"]:
        raise ValueError("Han cambiado los orígenes comparables")
    np.testing.assert_allclose(tabla["real_kwh"], referencia["objetivo_15min_kwh"], rtol=0, atol=0)
    return carpeta, contrato, plan, series, referencia


def cargar_serie(carpeta, contrato, nombre):
    tabla = pd.read_csv(Path(carpeta) / contrato["archivos"][nombre]["archivo"], encoding="utf-8-sig")
    fechas = pd.DatetimeIndex(pd.to_datetime(tabla["timestamp"], utc=True), name="timestamp")
    if not fechas.is_unique or not fechas.is_monotonic_increasing:
        raise ValueError(f"Fechas duplicadas o desordenadas: {nombre}")
    esperado = pd.date_range(fechas[0], fechas[-1], freq="5min", name="timestamp")
    pd.testing.assert_index_equal(fechas, esperado, check_names=True)
    serie = pd.Series(tabla[contrato["variable"]].to_numpy(dtype=float), index=esperado, name=contrato["variable"])
    registro = contrato["archivos"][nombre]
    if len(serie) != registro["registros"] or int(serie.isna().sum()) != registro["ausentes"]:
        raise ValueError(f"Recuento inesperado: {nombre}")
    if np.isinf(serie.to_numpy()).any():
        raise ValueError(f"Valores infinitos: {nombre}")
    return serie


def tabla_objetivos(serie, pasos=3):
    tabla = pd.DataFrame({"actual_kwh": serie, "real_kwh": serie.shift(-pasos)})
    tabla["fecha_objetivo"] = tabla.index + pasos * pd.Timedelta(minutes=5)
    # shift introduce NaN en los últimos tres objetivos: quedan fuera del tramo.
    return tabla.dropna(subset=["actual_kwh", "real_kwh"]).copy()


def ajustar_candidato(serie, candidato, protocolo):
    """Aprende los coeficientes desde cero, exclusivamente con train."""
    inicio = time.perf_counter()
    with warnings.catch_warnings(record=True) as capturadas:
        warnings.simplefilter("always")
        ajuste = ARIMA(serie, order=tuple(candidato["orden"]), trend=candidato["trend"], missing="none").fit(
            method=protocolo["ajuste"]["metodo"],
            method_kwargs={"maxiter": protocolo["ajuste"]["maxiter"]},
            low_memory=protocolo["ajuste"]["low_memory"],
        )
    registro = {
        "id": candidato["id"], "orden": candidato["orden"], "trend": candidato["trend"],
        "parametros": {str(k): float(v) for k, v in ajuste.params.items()},
        "numero_parametros": len(ajuste.params),
        "convergencia": bool(ajuste.mle_retvals.get("converged", False)),
        "iteraciones": int(ajuste.mle_retvals.get("iterations", -1)),
        "segundos_ajuste": time.perf_counter() - inicio,
        "avisos": list(dict.fromkeys(str(w.message) for w in capturadas)),
        "registros_entrenamiento": len(serie),
    }
    return compactar_estado(ajuste), registro


def compactar_estado(ajuste):
    """Conserva coeficientes y estado final sin almacenar todas las covarianzas.

    En statsmodels 0.15, low_memory=True deja predicted_state público en None,
    aunque el filtro retiene sus estados finales. Reconstruimos el último
    registro con su estado previo conocido y verificamos el mismo forecast.
    El ajuste se hizo sobre TODO train; esta compactación no reentrena.
    """
    filtro = ajuste.filter_results
    ultimo = ajuste.model.data.orig_endog.iloc[-1:]
    modelo = ajuste.model.clone(ultimo, trend_offset=ajuste.nobs)
    modelo.ssm.initialize_known(filtro.predicted_state[:, -2], filtro.predicted_state_cov[:, :, -2])
    compacto = modelo.filter(ajuste.params, low_memory=False, conserve_memory=0, cov_type="none")
    np.testing.assert_allclose(compacto.forecast(3), ajuste.forecast(3), atol=1e-9, rtol=1e-10)
    np.testing.assert_array_equal(compacto.params, ajuste.params)
    return compacto


def _constante(matriz, nombre):
    """Prohíbe aplicar la vectorización a sistemas que varían con el tiempo."""
    matriz = np.asarray(matriz)
    if matriz.shape[-1] > 1 and not np.allclose(matriz, matriz[..., :1], rtol=0, atol=0):
        raise ValueError(f"{nombre} variable: utilizar evaluador específico")
    return matriz[..., 0]


def pronosticos_desde_filtro(resultado, pasos=3):
    """Cada columna contiene E[y(t+pasos) | observaciones hasta t].

    El filtro avanza cronológicamente por todos los registros, incluidos NaN.
    Aunque se filtre un bloque completo, su estado filtrado de t solo depende
    de datos hasta t. No se usan estados suavizados, que sí verían el futuro.
    """
    filtro = resultado.filter_results
    estados = np.array(filtro.filtered_state, dtype=float, copy=True)
    if estados.shape[1] != resultado.nobs:
        raise ValueError("Se necesitan todos los estados filtrados")
    transicion = _constante(filtro.transition, "transition")
    desplazamiento = _constante(filtro.state_intercept, "state_intercept")
    observacion = _constante(filtro.design, "design")
    nivel = _constante(filtro.obs_intercept, "obs_intercept")
    for _ in range(pasos):
        estados = transicion @ estados + desplazamiento[:, None]
    valores = (observacion @ estados + nivel[:, None])[0]
    return pd.Series(valores, index=resultado.model.data.row_labels, name="arima_kwh")


def evaluar_tramo(ajuste, serie, pasos=3, dentro_train=False):
    inicio = time.perf_counter()
    parametros_antes = np.asarray(ajuste.params).copy()
    if dentro_train:
        # Mismos parámetros aprendidos; conserva estados de train para métricas
        # in-sample. No vuelve a optimizar ni utiliza el conjunto de test.
        modelo_train = ARIMA(serie, order=ajuste.model.order, trend=ajuste.model.trend, missing="none")
        filtrado = modelo_train.filter(ajuste.params, low_memory=False, conserve_memory=0, cov_type="none")
    else:
        filtrado = ajuste.extend(serie, fit_kwargs={"conserve_memory": 0})
    predicciones = pronosticos_desde_filtro(filtrado, pasos)
    tabla = tabla_objetivos(serie, pasos)
    tabla["persistencia_kwh"] = tabla["actual_kwh"]
    tabla["arima_kwh"] = predicciones.reindex(tabla.index)
    if not np.isfinite(tabla[["persistencia_kwh", "arima_kwh"]].to_numpy()).all():
        raise ValueError("Predicciones incompletas o no finitas")
    np.testing.assert_array_equal(parametros_antes, np.asarray(filtrado.params))
    return tabla, time.perf_counter() - inicio


def metricas(tabla, columna):
    error = tabla[columna].to_numpy() - tabla["real_kwh"].to_numpy()
    return {"pronosticos": len(tabla), "MAE_kWh": float(np.mean(np.abs(error))),
            "RMSE_kWh": float(np.sqrt(np.mean(error**2))), "sesgo_kWh": float(np.mean(error))}


def auditar_forecast_nativo(ajuste, serie, tabla, pasos=3):
    """Contrasta el evaluador con el método público de statsmodels.

    Incluye extremos, posiciones repartidas, cambios de hora y vecindad de
    ausencias. Avanza solo hasta cada origen: nunca incorpora datos futuros.
    """
    posiciones = set(np.linspace(0, len(serie) - pasos - 1, 16, dtype=int).tolist())
    cambios_nan = np.flatnonzero(np.diff(serie.isna().astype(int).to_numpy()) != 0) + 1
    for posicion in cambios_nan:
        posiciones.update([posicion - 1, posicion, posicion + 1])
    posiciones.update(np.flatnonzero(serie.index.minute == 0)[:6].tolist())
    posiciones = sorted(p for p in posiciones if 0 <= p < len(serie) - pasos)
    estado = ajuste
    anterior = -1
    diferencias = []
    for posicion in posiciones:
        estado = estado.extend(serie.iloc[anterior + 1:posicion + 1])
        futuro = estado.forecast(steps=pasos)
        esperado = serie.index[posicion] + pasos * pd.Timedelta(minutes=5)
        if futuro.index[-1] != esperado:
            raise AssertionError("El forecast no termina a +15 minutos")
        fecha = serie.index[posicion]
        if fecha in tabla.index:
            valor = float(futuro.iloc[-1])
            calculado = float(tabla.at[fecha, "arima_kwh"])
            np.testing.assert_allclose(calculado, valor, atol=ATOL_PRED, rtol=RTOL_PRED)
            diferencias.append(abs(calculado - valor))
        anterior = posicion
    if not diferencias:
        raise AssertionError("No se pudo contrastar ningún origen")
    return {"origenes_contrastados": len(diferencias), "diferencia_maxima_kwh": max(diferencias),
            "atol_kwh": ATOL_PRED, "rtol": RTOL_PRED}


def comprobar_controles(resultados, referencia, evaluacion_anterior):
    evidencia = {}
    for identificador, columna, nombre in (
        ("base_100", "arima_100_kwh", "ARIMA(1,0,0)"),
        ("control_010", "persistencia_kwh", "Persistencia"),
    ):
        tabla = resultados[identificador]["predicciones"]
        pd.testing.assert_index_equal(tabla.index.rename("fecha_origen"), referencia.index)
        np.testing.assert_allclose(tabla["arima_kwh"], referencia[columna], atol=ATOL_PRED, rtol=RTOL_PRED)
        medidas = metricas(tabla, "arima_kwh")
        for metrica in ("MAE_kWh", "RMSE_kWh"):
            np.testing.assert_allclose(medidas[metrica], evaluacion_anterior["metricas"][nombre][metrica], atol=1e-6, rtol=0)
        evidencia[identificador] = {"pronosticos": len(tabla), "diferencia_maxima_kwh": float(np.max(np.abs(tabla["arima_kwh"].to_numpy() - referencia[columna].to_numpy()))), **medidas}
    return evidencia


def seleccionar(resultados, protocolo):
    """MAE en validación; empates numéricos por sencillez y después RMSE."""
    filas = []
    for identificador, resultado in resultados.items():
        registro = resultado["registro"]
        filas.append({"id": identificador, "orden": json.dumps(registro["orden"]),
                      "trend": registro["trend"], "numero_parametros": registro["numero_parametros"],
                      "convergencia": registro["convergencia"],
                      "segundos_ajuste": registro["segundos_ajuste"],
                      **metricas(resultado["predicciones"], "arima_kwh")})
    tabla = pd.DataFrame(filas).set_index("id")
    validos = tabla.loc[tabla["convergencia"] & (tabla["pronosticos"] == protocolo["numero_origenes"])]
    if validos.empty:
        raise RuntimeError("Ningún candidato convergente y completo")
    limite = validos["MAE_kWh"].min() + protocolo["tolerancia_empate_mae_kwh"]
    empatados = validos.loc[validos["MAE_kWh"] <= limite]
    ganador = empatados.sort_values(["numero_parametros", "RMSE_kWh"], kind="stable").index[0]
    return ganador, tabla.sort_values("MAE_kWh")
