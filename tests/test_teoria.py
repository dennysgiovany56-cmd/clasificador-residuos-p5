import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clasificador import teoria, generar_piezas, generar_lecturas, primera_lectura, voto_mayoritario, suma_confianza
from clasificador.modelo import INCONCLUSO, NINGUNA


def test_conteo_teorico_igual_a_enumeracion():
    e = teoria.contar_enumerando()
    assert e["total"] == teoria.total_ternas() == 64
    assert e["sin_repeticion"] == teoria.ternas_sin_repeticion() == 24
    assert e["con_mayoria"] == teoria.ternas_con_mayoria_de_clase() == 30


def test_formula_mayoria():
    a = teoria.prob_lectura_correcta()
    assert teoria.prob_mayoria_correcta() == pytest.approx(3 * a**2 - 2 * a**3)


def test_simulacion_reproduce_probabilidades_teoricas():
    rng = np.random.default_rng(123)
    y = generar_piezas(20000, rng)
    lec, conf = generar_lecturas(y, "sin_relacion", rng)
    assert (primera_lectura(lec) == y).mean() == pytest.approx(teoria.prob_primera_correcta(), abs=0.01)
    assert (voto_mayoritario(lec) == y).mean() == pytest.approx(teoria.prob_mayoria_correcta(), abs=0.01)


def test_metodos_en_casos_simples():
    lec = np.array([[0, 0, 1], [0, 1, 2], [NINGUNA, NINGUNA, NINGUNA], [NINGUNA, 2, 2]])
    conf = np.array([[0.9, 0.8, 0.7], [0.2, 0.9, 0.3], [0, 0, 0], [0, 0.6, 0.5]])
    assert voto_mayoritario(lec).tolist() == [0, INCONCLUSO, INCONCLUSO, 2]
    assert suma_confianza(lec, conf).tolist() == [0, 1, INCONCLUSO, 2]
    assert primera_lectura(lec).tolist() == [0, 0, INCONCLUSO, INCONCLUSO]
