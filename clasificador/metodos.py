"""Funciones de decisión f : R³ (con confianzas) → {Plástico, Papel, Metal, Inconcluso}."""
import numpy as np
from sklearn.neural_network import MLPClassifier

from .modelo import CLASES, NINGUNA, INCONCLUSO

N_CLASES = len(CLASES)


def votos(lecturas):
    """Número de lecturas de cada clase, forma (n, 3)."""
    return np.stack([(lecturas == c).sum(axis=1) for c in range(N_CLASES)], axis=1)


def suma_conf(lecturas, confianzas):
    """Suma de las confianzas de cada clase, forma (n, 3)."""
    return np.stack([np.where(lecturas == c, confianzas, 0.0).sum(axis=1) for c in range(N_CLASES)], axis=1)


def primera_lectura(lecturas, confianzas=None):
    """Usa solo la primera lectura; si no detectó nada, la pieza es inconclusa."""
    d = lecturas[:, 0].copy()
    d[d == NINGUNA] = INCONCLUSO
    return d


def voto_mayoritario(lecturas, confianzas=None):
    """Clase con al menos 2 de 3 votos; si ninguna la tiene, inconcluso."""
    v = votos(lecturas)
    ganador = v.argmax(axis=1)
    return np.where(v.max(axis=1) >= 2, ganador, INCONCLUSO)


def suma_confianza(lecturas, confianzas):
    """Clase con mayor suma de confianza; si no hubo detecciones, inconcluso."""
    s = suma_conf(lecturas, confianzas)
    return np.where(s.max(axis=1) > 0, s.argmax(axis=1), INCONCLUSO)


def caracteristicas(lecturas, confianzas):
    """Entrada de la red: 3 votos, 3 sumas de confianza y n.º de lecturas sin detección."""
    k = lecturas.shape[1]
    v = votos(lecturas) / k
    s = suma_conf(lecturas, confianzas) / k
    n = (lecturas == NINGUNA).sum(axis=1, keepdims=True) / k
    return np.hstack([v, s, n])


class RedDecision:
    """Perceptrón multicapa (16 y 8 neuronas ocultas) con umbral de confianza.

    Si la probabilidad de la clase ganadora es menor que el umbral, la pieza es inconclusa.
    """

    def __init__(self, umbral=0.45, semilla=0, max_iter=3000):
        self.umbral = umbral
        self.red = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=max_iter, random_state=semilla)

    def entrenar(self, lecturas, confianzas, y):
        self.red.fit(caracteristicas(lecturas, confianzas), y)
        return self

    def probabilidades(self, lecturas, confianzas):
        return self.red.predict_proba(caracteristicas(lecturas, confianzas))

    def decidir(self, lecturas, confianzas):
        p = self.probabilidades(lecturas, confianzas)
        clase = self.red.classes_[p.argmax(axis=1)]
        return np.where(p.max(axis=1) >= self.umbral, clase, INCONCLUSO)
