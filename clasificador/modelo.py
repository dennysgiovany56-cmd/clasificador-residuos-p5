"""Simulación de las lecturas de la cámara.

Cada pieza tiene una clase real en C = {Plástico, Papel, Metal}.
La cámara toma k = 3 lecturas; cada lectura pertenece a R = C ∪ {Ninguna}, |R| = 4.

Modelo de una lectura (parámetros por defecto):
  * con probabilidad p_ninguna = 0.08 el detector no ve nada (Ninguna, confianza 0);
  * si ve algo, acierta la clase con probabilidad p_acierto = 0.75;
  * si se equivoca, elige una de las otras dos clases con igual probabilidad.

Confianza de cada lectura según el escenario:
  * "util": las lecturas correctas tienden a tener más confianza (Beta(8, 2))
    que las erróneas (Beta(3, 4));
  * "sin_relacion": todas las lecturas usan la misma distribución (Beta(6, 3)),
    así que la confianza no informa si la lectura es correcta.
"""
import numpy as np

CLASES = ("Plástico", "Papel", "Metal")
NINGUNA = 3          # valor de una lectura sin detección
INCONCLUSO = 3       # valor de una decisión sin clase (va a rechazo)
ETIQUETAS = CLASES + ("Ninguna",)
ESCENARIOS = ("util", "sin_relacion")

P_ACIERTO = 0.75
P_NINGUNA = 0.08
K_LECTURAS = 3


def generar_piezas(n_por_clase, rng):
    """Devuelve las clases reales: n_por_clase piezas de cada clase, en orden aleatorio."""
    y = np.repeat(np.arange(len(CLASES)), n_por_clase)
    rng.shuffle(y)
    return y


def generar_lecturas(y, escenario, rng, p_acierto=P_ACIERTO, p_ninguna=P_NINGUNA, k=K_LECTURAS):
    """Simula k lecturas por pieza.

    Devuelve (lecturas, confianzas), ambas de forma (n, k).
    lecturas[i, j] ∈ {0, 1, 2, 3}, donde 3 = Ninguna.
    """
    if escenario not in ESCENARIOS:
        raise ValueError(f"escenario desconocido: {escenario}")
    n = len(y)
    verdad = np.repeat(np.asarray(y)[:, None], k, axis=1)
    ninguna = rng.random((n, k)) < p_ninguna
    acierta = rng.random((n, k)) < p_acierto
    # error: sumar 1 o 2 (mod 3) da una de las otras dos clases con igual probabilidad
    desplazamiento = rng.integers(1, 3, size=(n, k))
    erronea = (verdad + desplazamiento) % len(CLASES)
    lecturas = np.where(acierta, verdad, erronea)
    lecturas = np.where(ninguna, NINGUNA, lecturas)

    if escenario == "util":
        conf_ok = rng.beta(8, 2, size=(n, k))
        conf_mal = rng.beta(3, 4, size=(n, k))
        confianzas = np.where(lecturas == verdad, conf_ok, conf_mal)
    else:
        confianzas = rng.beta(6, 3, size=(n, k))
    confianzas = np.where(ninguna, 0.0, confianzas)
    return lecturas.astype(int), confianzas
