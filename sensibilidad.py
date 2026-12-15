"""Análisis de sensibilidad: exactitud de cada método según la probabilidad de acierto
de una lectura (p_acierto), en el escenario de confianza útil.

Para cada p_acierto ∈ {0,55; 0,60; …; 0,95} se hacen 10 repeticiones de 900 piezas.
Salida: resultados/sensibilidad.csv
"""
from pathlib import Path
import csv

import numpy as np

from clasificador import (generar_piezas, generar_lecturas, primera_lectura, voto_mayoritario,
                          suma_confianza, RedDecision, teoria)

SALIDA = Path(__file__).resolve().parent / "resultados"
P_VALORES = [round(0.55 + 0.05 * i, 2) for i in range(9)]
REPETICIONES = 10
METODOS = ("Primera", "Mayoría", "Suma", "Red")


def main():
    SALIDA.mkdir(exist_ok=True)
    filas = []
    for p in P_VALORES:
        acc = {m: [] for m in METODOS}
        for r in range(REPETICIONES):
            rng = np.random.default_rng(5000 + int(p * 100) * 100 + r)
            y_tr = generar_piezas(1000, rng)
            l_tr, c_tr = generar_lecturas(y_tr, "util", rng, p_acierto=p)
            red = RedDecision(semilla=r).entrenar(l_tr, c_tr, y_tr)
            y = generar_piezas(300, rng)
            lec, conf = generar_lecturas(y, "util", rng, p_acierto=p)
            dec = {"Primera": primera_lectura(lec), "Mayoría": voto_mayoritario(lec),
                   "Suma": suma_confianza(lec, conf), "Red": red.decidir(lec, conf)}
            for m in METODOS:
                acc[m].append(100 * (dec[m] == y).mean())
        fila = {"p_acierto": p,
                "teoria_primera": round(100 * teoria.prob_primera_correcta(p), 2),
                "teoria_mayoria": round(100 * teoria.prob_mayoria_correcta(p), 2)}
        for m in METODOS:
            fila[m + "_media"] = round(float(np.mean(acc[m])), 2)
            fila[m + "_de"] = round(float(np.std(acc[m], ddof=1)), 2)
        filas.append(fila)
        print(fila)
    with open(SALIDA / "sensibilidad.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)


if __name__ == "__main__":
    main()
