"""Pruebas de contratos e inferencia entre datos, exportación y modelos."""
from pathlib import Path
import json
import tempfile
import unittest

import numpy as np
import pandas as pd
import torch

from src.image_data import load_images, transform_base
from src.image_models import load_cnn
from src.inference import predict_image, image_tensor, soiling_scenario, scenario_from_images
from src.sarimax_delivery import load_sarimax, forecast_loaded
from src.sarimax_delivery import calendar_exog
from src.arima_forecasting import cargar_desarrollo, cargar_serie

ROOT = Path(__file__).resolve().parents[1]


class ContratosEntrega(unittest.TestCase):
    def test_inventario_conserva_etiquetas_y_splits(self):
        manifest, contract = load_images(ROOT)
        original = pd.read_csv(ROOT / "data/processed/images_v1/inventario_original.csv")
        self.assertEqual(len(original), 1713)
        self.assertEqual(len(manifest), contract["registros_finales"])
        self.assertTrue(manifest.ruta_imagen.is_unique)
        self.assertTrue(manifest.grupo_duplicados.is_unique)
        reference = original.set_index("ruta_imagen").loc[manifest.ruta_imagen]
        np.testing.assert_array_equal(reference.es_sucio, manifest.es_sucio)
        np.testing.assert_array_equal(reference.split, manifest.split)
        self.assertEqual(set(manifest.split), {"train", "val", "test"})

    def test_escenario_extremos_y_unidades(self):
        np.testing.assert_array_equal(soiling_scenario([0, 100], 1, 1)["energia_escenario_kwh"], [0, 100])
        self.assertEqual(soiling_scenario(100, 0, 1)["energia_escenario_kwh"], 0)
        self.assertAlmostEqual(soiling_scenario(100, .75, .15)["energia_escenario_kwh"], 96.25)
        self.assertFalse(soiling_scenario(100, .75, .15)["perdida_calibrada_con_mediciones"])
        with self.assertRaises(ValueError): soiling_scenario(100, 1.1, .2)
        with self.assertRaises(ValueError): soiling_scenario(-1, .5, .2)
        with self.assertRaises(ValueError): scenario_from_images(None, [], 100, .1, assume_one_panel_per_image=False)

    def test_cnn_recarga_y_umbral_exportado(self):
        manifest, _ = load_images(ROOT)
        # Imagen extra incluida en Git: no requiere descargar las 1700 fotos.
        extra = manifest.loc[manifest.source.eq("extra_clean")].iloc[0].ruta_imagen
        image = ROOT / extra
        temporary_root = ROOT / "tmp/tests"
        temporary_root.mkdir(parents=True, exist_ok=True)
        for mode in ("gray", "rgb"):
            path = ROOT / f"models/cnn_{mode}.pkl"
            _, artifact = load_cnn(path)
            self.assertTrue(artifact["reload_raw_image_verified"])
            self.assertFalse(artifact["protocol"]["pretrained"])
            p1 = predict_image(path, image)["probabilidad_sucio"]
            p2 = predict_image(path, image)["probabilidad_sucio"]
            self.assertAlmostEqual(p1, p2, places=7)
            tensor = image_tensor(image, artifact)
            self.assertEqual(tuple(tensor.shape), (1, 1 if mode == "gray" else 3, 224, 224))
            self.assertTrue(torch.isfinite(tensor).all())
            with tempfile.TemporaryDirectory(dir=temporary_root) as tmp:
                self.assertTrue(Path(tmp).resolve().is_relative_to(temporary_root.resolve()))
                for threshold, expected in ((0., 1), (1., 0)):
                    artifact["threshold"] = threshold
                    temporary_model = Path(tmp) / "modelo.pkl"
                    torch.save(artifact, temporary_model)
                    self.assertEqual(predict_image(temporary_model, image)["es_sucio"], expected)

    def test_sarimax_recarga_prediccion_y_calendario(self):
        model, metadata = load_sarimax(ROOT)
        folder, contract, _, _, _ = cargar_desarrollo(ROOT)
        test = cargar_serie(folder, contract, "test")
        forecast = forecast_loaded(model, metadata, test.iloc[:1])
        self.assertEqual(len(forecast), 3)
        self.assertEqual(forecast.index[-1], test.index[0]+pd.Timedelta(minutes=15))
        expected = pd.read_csv(ROOT / "resultados/sarimax_h15/predicciones_cierre_test.csv").iloc[0].sarimax_final_kwh
        self.assertAlmostEqual(forecast.iloc[-1].energia_estimada_kwh, expected, places=6)
        self.assertTrue((forecast.energia_estimada_kwh >= 0).all())
        wrong_dates = test.iloc[1:2]
        with self.assertRaises(ValueError): forecast_loaded(model, metadata, wrong_dates)

    def test_selecciones_solo_validacion(self):
        selection = json.loads((ROOT / "resultados/comparacion/seleccion_cnn.json").read_text())
        self.assertFalse(selection["test_used_for_selection"])
        expected = max(selection["selections"], key=lambda k: selection["selections"][k]["validation_metrics"]["balanced_accuracy"])
        self.assertEqual(selection["family"], expected)

    def test_escalador_final_usa_solo_dos_variables(self):
        import joblib
        _, metadata = load_sarimax(ROOT)
        scaler = joblib.load(ROOT / "models/sarimax_h15/scaler_final.pkl")
        self.assertEqual(scaler.n_features_in_, 2)
        np.testing.assert_array_equal(scaler.feature_names_in_, ["hora_sin", "hora_cos"])
        dates = pd.date_range("2026-07-03 15:55", periods=7, freq="5min", tz="UTC")
        local = dates.tz_convert("America/Aruba")
        hours = local.hour+local.minute/60
        raw = pd.DataFrame({"hora_sin": np.sin(2*np.pi*hours/24), "hora_cos": np.cos(2*np.pi*hours/24)}, index=dates)
        np.testing.assert_allclose(scaler.transform(raw), calendar_exog(dates, metadata["scaling"]), atol=1e-12, rtol=0)


if __name__ == "__main__":
    unittest.main()
