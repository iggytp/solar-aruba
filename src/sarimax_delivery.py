"""Cierre reproducible del SARIMAX entrenado: evaluación, exportación e inferencia."""
from __future__ import annotations

import json
from pathlib import Path
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX, SARIMAXResults

from .arima_forecasting import cargar_desarrollo, cargar_serie, tabla_objetivos, metricas


def calendar_exog(index, scaling):
    local = index.tz_convert("America/Aruba")
    hour = local.hour + local.minute/60
    raw = pd.DataFrame({"hora_sin": np.sin(2*np.pi*hour/24), "hora_cos": np.cos(2*np.pi*hour/24)}, index=index)
    return (raw-pd.Series(scaling["mean"], index=scaling["columns"])) / pd.Series(scaling["scale"], index=scaling["columns"])


def corrected(values, target_dates, night_hours):
    values = np.maximum(np.asarray(values, dtype=float), 0)
    local_hours = pd.DatetimeIndex(pd.to_datetime(target_dates, utc=True)).tz_convert("America/Aruba").hour
    values[np.isin(local_hours, night_hours)] = 0
    return values


def forecast_loaded(model, metadata, observations=None):
    """Actualiza solo el estado con datos llegados y emite 5, 10 y 15 minutos."""
    if observations is not None and len(observations):
        observations = observations.copy()
        if observations.index.tz is None:
            raise ValueError("Las observaciones deben tener zona horaria UTC")
        observations.index = observations.index.tz_convert("UTC")
        expected = pd.date_range(model.model._index[-1]+pd.Timedelta(minutes=5), periods=len(observations), freq="5min")
        if not observations.index.equals(expected):
            raise ValueError("Se requiere calendario consecutivo de 5 minutos, incluidos NaN")
        model = model.extend(observations, exog=calendar_exog(observations.index, metadata["scaling"]), validate_exog=False)
    dates = pd.date_range(model.model._index[-1]+pd.Timedelta(minutes=5), periods=3, freq="5min")
    raw = model.forecast(3, exog=calendar_exog(dates, metadata["scaling"]))
    return pd.DataFrame({"raw_kwh": raw.to_numpy(),
                         "energia_estimada_kwh": corrected(raw, dates, metadata["night_hours"])}, index=dates)


def load_sarimax(root):
    folder = Path(root) / "models/sarimax_h15"
    meta = json.loads((folder / "inferencia_sarimax.json").read_text(encoding="utf-8"))
    return SARIMAXResults.load(str(folder / "sarimax_final.pkl")), meta


def complete_sarimax(root, trained_result=None, fitted_scaler=None):
    """Reutiliza coeficientes propios ya entrenados, sin reajustarlos con test."""
    root = Path(root)
    folder, contract, plan, series, reference = cargar_desarrollo(root)
    model_dir = root / "models/sarimax_h15"
    old_meta = json.loads((root / "resultados/sarimax_h15/configuracion_final_sarimax.json").read_text(encoding="utf-8"))
    snapshot_path = model_dir / "inferencia_sarimax.json"
    if trained_result is not None:
        learned, scaler_old = trained_result, fitted_scaler
    elif snapshot_path.exists():
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
        scaling_saved = snapshot["scaling"]
        scaler_old = StandardScaler()
        scaler_old.mean_ = np.asarray(scaling_saved["mean"])
        scaler_old.scale_ = np.asarray(scaling_saved["scale"])
        scaler_old.var_ = scaler_old.scale_**2
        scaler_old.feature_names_in_ = np.asarray(scaling_saved["columns"], dtype=object)
        scaler_old.n_samples_seen_ = len(series["train"])-3
        train_original = series["train"].iloc[3:]
        model_original = SARIMAX(train_original, exog=calendar_exog(train_original.index, scaling_saved),
                                 order=tuple(old_meta["order"]), seasonal_order=tuple(old_meta["seasonal_order"]), trend="c")
        params_original = pd.Series(snapshot["parameters"]).reindex(model_original.param_names)
        if params_original.isna().any(): raise ValueError("Coeficientes incompletos")
        learned = model_original.filter(params_original, conserve_memory=0, cov_type="none")
    else:
        learned = SARIMAXResults.load(str(model_dir / "sarimax_temporal.pkl"))
        scaler_old = joblib.load(model_dir / "scaler_sarimax.pkl")
    columns = ["hora_sin", "hora_cos"]
    selected = [list(scaler_old.feature_names_in_).index(c) for c in columns]
    scaling = {"columns": columns, "mean": scaler_old.mean_[selected].tolist(),
               "scale": scaler_old.scale_[selected].tolist()}
    # Eliminar la dependencia del pickle antiguo del escalador de siete columnas.
    scaler = StandardScaler()
    scaler.mean_ = np.asarray(scaling["mean"])
    scaler.scale_ = np.asarray(scaling["scale"])
    scaler.var_ = scaler_old.var_[selected].copy()
    scaler.n_features_in_ = 2
    scaler.feature_names_in_ = np.asarray(columns, dtype=object)
    scaler.n_samples_seen_ = int(scaler_old.n_samples_seen_)
    joblib.dump(scaler, model_dir / "scaler_final.pkl")
    train = series["train"].iloc[3:]  # Descarte histórico por retardo de 15 minutos.
    np.testing.assert_allclose(np.asarray(learned.model.data.orig_endog).ravel(), train.to_numpy(), rtol=0, atol=1e-10, equal_nan=True)
    validation = series["validacion"]
    test = cargar_serie(folder, contract, "test")
    total = pd.concat([train, validation, test]).asfreq("5min")
    exog = calendar_exog(total.index, scaling)
    spec = {"order": tuple(old_meta["order"]), "seasonal_order": tuple(old_meta["seasonal_order"]), "trend": "c"}
    native = SARIMAX(total, exog=exog, **spec)
    filtered = native.filter(learned.params, low_memory=False, conserve_memory=0, cov_type="none")
    fr = filtered.filter_results
    states = fr.filtered_state.copy()
    for _ in range(3):
        states = fr.transition[..., 0] @ states + fr.state_intercept
    raw = pd.Series((fr.design[..., 0] @ states).ravel(), index=total.index)
    raw += pd.Series(fr.obs_intercept[0], index=total.index).shift(-3)
    tables, rows, audit = {}, [], []
    night = old_meta["horas_nocturnas"]
    out = root / "resultados/sarimax_h15"
    for name, y in (("train", train), ("validacion", validation), ("test", test)):
        table = tabla_objetivos(y, 3)
        table["persistencia_kwh"] = table.actual_kwh
        table["sarimax_raw_kwh"] = raw.reindex(table.index)
        table["sarimax_final_kwh"] = corrected(table.sarimax_raw_kwh, table.fecha_objetivo, night)
        assert np.isfinite(table.sarimax_final_kwh).all()
        for label, column in (("Persistencia", "persistencia_kwh"), ("SARIMAX sin restricciones", "sarimax_raw_kwh"), ("SARIMAX final", "sarimax_final_kwh")):
            rows.append({"conjunto": name, "modelo": label, **metricas(table, column)})
        tables[name] = table
        table.rename_axis("fecha_origen").to_csv(out / f"predicciones_cierre_{name}.csv", encoding="utf-8-sig", lineterminator="\n")
        if name != "train":
            old_path = out / ("predicciones_finales_test.csv" if name == "test" else "predicciones_finales_validacion.csv")
            old = pd.read_csv(old_path, index_col=0, parse_dates=True)
            pd.testing.assert_index_equal(table.index.rename(None), old.index.rename(None))
            np.testing.assert_allclose(table.sarimax_final_kwh, old.sarimax_corregido, atol=1e-6, rtol=0)
        # Con un único registro, ambas exógenas se consideran constantes;
        # el contraste de train empieza tras una hora de historial.
        for pos in np.linspace(12 if name == "train" else 0, len(table)-1, 5, dtype=int):
            origin = table.index[pos]
            historical = total.loc[:origin]
            result = SARIMAX(historical, exog=exog.loc[:origin], **spec).filter(learned.params, cov_type="none")
            dates = pd.date_range(origin+pd.Timedelta(minutes=5), periods=3, freq="5min")
            check = float(result.forecast(3, exog=calendar_exog(dates, scaling)).iloc[-1])
            difference = abs(check-table.loc[origin, "sarimax_raw_kwh"])
            np.testing.assert_allclose(check, table.loc[origin, "sarimax_raw_kwh"], atol=1e-7, rtol=1e-9)
            audit.append({"conjunto": name, "origen": origin.isoformat(), "diferencia_kwh": difference})
    result_table = pd.DataFrame(rows)
    result_table.to_csv(out / "metricas_train_validacion_test.csv", index=False, lineterminator="\n")
    # Exportar un estado compacto anterior a test, sin cambiar coeficientes.
    position = total.index.get_loc(validation.index[-1])
    compact_model = learned.model.clone(validation.iloc[-1:], exog=exog.loc[validation.index[-1:]], trend_offset=position+1, validate_exog=False)
    compact_model.ssm.initialize_known(fr.predicted_state[:, position], fr.predicted_state_cov[:, :, position])
    compact = compact_model.filter(learned.params, conserve_memory=0, cov_type="none")
    dates = pd.date_range(validation.index[-1]+pd.Timedelta(minutes=5), periods=3, freq="5min")
    reference_model = SARIMAX(total.loc[:validation.index[-1]], exog=exog.loc[:validation.index[-1]], **spec).filter(learned.params, cov_type="none")
    np.testing.assert_allclose(compact.forecast(3, exog=calendar_exog(dates, scaling)), reference_model.forecast(3, exog=calendar_exog(dates, scaling)), atol=1e-9, rtol=1e-10)
    compact.save(str(model_dir / "sarimax_final.pkl"), remove_data=False)
    metadata = {"scaling": scaling, "night_hours": night, "horizon_minutes": 15, "frequency_minutes": 5,
                "state_until_utc": validation.index[-1].isoformat(), "trained_with": "65985 registros de train; primeros 3 excluidos por lag15 histórico",
                "coefficients_refitted": False, "parameters": {k:float(v) for k,v in learned.params.items()},
                "original_training_versions": old_meta["versiones"],
                "verified_versions": {p:version(p) for p in ("statsmodels", "numpy", "pandas", "scikit-learn")},
                "representation": "estado compacto con coeficientes originales; nobs del objeto no es el tamaño de entrenamiento",
                "metrics": rows, "native_checks": audit}
    (model_dir / "inferencia_sarimax.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    loaded, meta_loaded = load_sarimax(root)
    after = forecast_loaded(loaded, meta_loaded, test.iloc[:1])
    np.testing.assert_allclose(after.iloc[-1].energia_estimada_kwh, tables["test"].iloc[0].sarimax_final_kwh, atol=1e-7, rtol=1e-9)
    (out / "verificacion_recarga.json").write_text(json.dumps({"carga_y_prediccion_verificadas": True,
                "metricas_historicas_reproducidas": True, "coeficientes_reajustados": False,
                "max_diferencia_nativa": max(x["diferencia_kwh"] for x in audit)}, indent=2), encoding="utf-8")
    return result_table, metadata
