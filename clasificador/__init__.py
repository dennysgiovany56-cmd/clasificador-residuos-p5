"""Clasificador de residuos (plástico, papel y metal) a partir de tres lecturas por pieza.

Proyecto 5 - Estructuras Discretas I (070234), Universidad Nacional de Juliaca.
"""

from .modelo import CLASES, ETIQUETAS, NINGUNA, INCONCLUSO, generar_piezas, generar_lecturas
from .metodos import primera_lectura, voto_mayoritario, suma_confianza, RedDecision, caracteristicas
from . import teoria

__all__ = [
    "CLASES", "ETIQUETAS", "NINGUNA", "INCONCLUSO",
    "generar_piezas", "generar_lecturas",
    "primera_lectura", "voto_mayoritario", "suma_confianza", "RedDecision", "caracteristicas",
    "teoria",
]
