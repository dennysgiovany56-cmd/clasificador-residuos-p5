"""Análisis del perceptrón en una repetición representativa por escenario:
matriz de confusión (clase real × decisión), exactitud por material y curva de pérdida del entrenamiento.

Salidas en resultados/: matriz_confusion.csv, exactitud_por_clase.csv, curva_perdida.csv
"""
from pathlib import Path
import csv

import numpy as np

from clasificador import generar_piezas, generar_lecturas, voto_mayoritario, RedDecision
from clasificador.modelo import CLASES, ESCENARIOS, INCONCLUSO

SALIDA = Path(__file__).resolve().parent / "resultados"
DECISIONES = list(CLASES) + ["Rechazo"]


def main():
    SALIDA.mkdir(exist_ok=True)
    conf_rows, clase_rows, curva_rows = [], [], []
    for i, esc in enumerate(ESCENARIOS):
        rng = np.random.default_rng(9000 + i)
        y_tr = generar_piezas(1000, rng)
        l_tr, c_tr = generar_lecturas(y_tr, esc, rng)
        red = RedDecision(semilla=1).entrenar(l_tr, c_tr, y_tr)
        y = generar_piezas(300, rng)
        lec, conf = generar_lecturas(y, esc, rng)
        for metodo, d in (("Red", red.decidir(lec, conf)), ("Mayoría", voto_mayoritario(lec))):
            m = np.zeros((3, 4), dtype=int)
            for real, dec in zip(y, d):
                m[real, 3 if dec == INCONCLUSO else dec] += 1
            for c in range(3):
                conf_rows.append([esc, metodo, CLASES[c]] + m[c].tolist())
                clase_rows.append([esc, metodo, CLASES[c], round(100 * m[c, c] / m[c].sum(), 2)])
        for it, loss in enumerate(red.red.loss_curve_, start=1):
            curva_rows.append([esc, it, round(float(loss), 5)])
        print(esc, "iteraciones:", red.red.n_iter_, "pérdida final:", round(red.red.loss_curve_[-1], 4))

    with open(SALIDA / "matriz_confusion.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); w.writerow(["escenario", "metodo", "clase_real"] + DECISIONES); w.writerows(conf_rows)
    with open(SALIDA / "exactitud_por_clase.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); w.writerow(["escenario", "metodo", "clase", "exactitud_%"]); w.writerows(clase_rows)
    with open(SALIDA / "curva_perdida.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); w.writerow(["escenario", "iteracion", "perdida"]); w.writerows(curva_rows)
    for r in clase_rows:
        print(r)


if __name__ == "__main__":
    main()
