"""Resultados de conteo y probabilidad que el software debe reproducir."""
from itertools import product
from math import comb, perm

from .modelo import CLASES, NINGUNA, P_ACIERTO, P_NINGUNA, K_LECTURAS

R = len(CLASES) + 1  # |R| = 4


# ---------- conteo (valores teóricos) ----------
def total_ternas(r=R, k=K_LECTURAS):
    """Principio de la multiplicación: |R^k| = |R|^k."""
    return r ** k


def ternas_sin_repeticion(r=R, k=K_LECTURAS):
    """Permutaciones sin repetición: P(r, k) = r! / (r - k)!."""
    return perm(r, k)


def ternas_con_mayoria_de_clase(c=len(CLASES), r=R, k=K_LECTURAS):
    """Ternas en las que alguna clase aparece al menos 2 veces (con k = 3).

    Para cada clase: exactamente 2 veces -> C(3, 2) * (r - 1); 3 veces -> 1.
    """
    assert k == 3
    return c * (comb(3, 2) * (r - 1) + 1)


# ---------- conteo por enumeración (lo que calcula el software) ----------
def enumerar_ternas(r=R, k=K_LECTURAS):
    return list(product(range(r), repeat=k))


def contar_enumerando():
    ternas = enumerar_ternas()
    sin_rep = sum(1 for t in ternas if len(set(t)) == len(t))
    con_mayoria = sum(
        1 for t in ternas if any(t.count(c) >= 2 for c in range(len(CLASES)))
    )
    return {"total": len(ternas), "sin_repeticion": sin_rep, "con_mayoria": con_mayoria}


# ---------- probabilidad ----------
def prob_lectura_correcta(p_acierto=P_ACIERTO, p_ninguna=P_NINGUNA):
    """a = (1 - p_ninguna) * p_acierto."""
    return (1 - p_ninguna) * p_acierto


def prob_primera_correcta(p_acierto=P_ACIERTO, p_ninguna=P_NINGUNA):
    return prob_lectura_correcta(p_acierto, p_ninguna)


def prob_mayoria_correcta(p_acierto=P_ACIERTO, p_ninguna=P_NINGUNA):
    """El voto mayoritario acierta si al menos 2 de las 3 lecturas son correctas:
    P = C(3,2) a² (1 - a) + a³ = 3a² - 2a³.
    """
    a = prob_lectura_correcta(p_acierto, p_ninguna)
    return 3 * a ** 2 * (1 - a) + a ** 3
