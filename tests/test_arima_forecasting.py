"""Controles de horizonte, causalidad y compatibilidad con statsmodels."""
import unittest

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from src.arima_forecasting import (
    auditar_forecast_nativo, compactar_estado, evaluar_tramo,
    pronosticos_desde_filtro, tabla_objetivos,
)


class EvaluadorARIMA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(42)
        indice = pd.date_range("2025-01-01", periods=600, freq="5min", tz="UTC", name="timestamp")
        serie = pd.Series(20 + np.cumsum(rng.normal(size=600)), index=indice, name="energia_estimada_kwh")
        cls.train, cls.val = serie.iloc[:300], serie.iloc[300:].copy()
        cls.val.iloc[35:42] = np.nan

    def test_ar1_coincide_con_formula_a_tres_pasos(self):
        ajuste = ARIMA(self.train, order=(1, 0, 0), trend="c").filter([20., .8, 1.])
        tabla, _ = evaluar_tramo(compactar_estado(ajuste), self.val)
        esperado = 20 + .8**3 * (tabla["actual_kwh"] - 20)
        np.testing.assert_allclose(tabla["arima_kwh"], esperado, atol=1e-8)

    def test_random_walk_sin_deriva_es_persistencia_con_huecos(self):
        ajuste = ARIMA(self.train, order=(0, 1, 0), trend="n").filter([1.])
        tabla, _ = evaluar_tramo(compactar_estado(ajuste), self.val)
        np.testing.assert_allclose(tabla["arima_kwh"], tabla["actual_kwh"], atol=1e-8)

    def test_ma_y_retardos_seleccionados_coinciden_con_forecast(self):
        for orden, parametros in (((0, 1, 1), [.2, 1.]), (([1, 12], 1, 0), [.1, .2, 1.])):
            with self.subTest(orden=orden):
                ajuste = compactar_estado(ARIMA(self.train, order=orden, trend="n").filter(parametros))
                tabla, _ = evaluar_tramo(ajuste, self.val)
                auditoria = auditar_forecast_nativo(ajuste, self.val, tabla)
                self.assertGreater(auditoria["origenes_contrastados"], 10)

    def test_modificar_futuro_no_cambia_predicciones_previas(self):
        ajuste = compactar_estado(ARIMA(self.train, order=(0, 1, 1), trend="n").filter([.2, 1.]))
        original, _ = evaluar_tramo(ajuste, self.val)
        alterada = self.val.copy()
        alterada.iloc[200:] += 1000
        otra, _ = evaluar_tramo(ajuste, alterada)
        comunes = original.index[original.index < self.val.index[200]]
        np.testing.assert_array_equal(original.loc[comunes, "arima_kwh"], otra.loc[comunes, "arima_kwh"])

    def test_objetivo_es_registro_a_15min_no_suma(self):
        tabla = tabla_objetivos(self.val)
        for fecha in tabla.index:
            self.assertEqual(tabla.at[fecha, "real_kwh"], self.val.loc[fecha + pd.Timedelta(minutes=15)])
        self.assertLessEqual(tabla["fecha_objetivo"].max(), self.val.index[-1])

    def test_rechaza_tendencia_temporal_variable(self):
        ajuste = ARIMA(self.train, order=(0, 1, 0), trend="t").filter([.1, 1.])
        with self.assertRaises(ValueError):
            pronosticos_desde_filtro(ajuste)


if __name__ == "__main__":
    unittest.main()
