"""Exporta el dataset completo del experimento: todas las piezas de prueba de las 30 repeticiones de cada
escenario (54 000 filas), con sus tres lecturas, confianzas y la decisión de las cuatro reglas.

Usa exactamente las mismas semillas y el mismo orden de generación que experimentos.py, por lo que la
exactitud calculada sobre este archivo coincide con resultados/repeticiones.csv.

Salidas: datos/dataset_lecturas.csv y datos/dataset_lecturas.xlsx (con la hoja «diccionario»).
"""
from pathlib import Path
import csv

import numpy as np

from clasificador import (generar_piezas, generar_lecturas, primera_lectura, voto_mayoritario,
                          suma_confianza, RedDecision)
from clasificador.modelo import ESCENARIOS, ETIQUETAS, INCONCLUSO, CLASES, P_ACIERTO, P_NINGUNA
from experimentos import REPETICIONES, N_PRUEBA, N_ENTRENAMIENTO

DATOS = Path(__file__).resolve().parent / "datos"
NOMBRE = {INCONCLUSO: "Rechazo", 0: "Plástico", 1: "Papel", 2: "Metal"}
CAMPOS = ["escenario", "repeticion", "semilla", "id_pieza", "clase_real", "r1", "r2", "r3", "c1", "c2", "c3",
          "dec_primera", "dec_mayoria", "dec_suma", "dec_red", "acierto_red"]

DICCIONARIO = [
    ("escenario", "texto", "util | sin_relacion", "Escenario de confianza: informativa (util) o no informativa (sin_relacion)."),
    ("repeticion", "entero", "1 a 30", "Número de repetición del experimento."),
    ("semilla", "entero", "1001 a 2030", "Semilla del generador aleatorio de la repetición (reproducibilidad)."),
    ("id_pieza", "entero", "1 a 900", "Identificador de la pieza dentro de la repetición."),
    ("clase_real", "categórica", "Plástico | Papel | Metal", "Material verdadero de la pieza simulada."),
    ("r1, r2, r3", "categórica", "Plástico | Papel | Metal | Ninguna", "Clase de cada una de las tres lecturas; Ninguna = sin detección."),
    ("c1, c2, c3", "real", "0 a 1", "Confianza de cada lectura (0 cuando la lectura es Ninguna)."),
    ("dec_primera", "categórica", "Plástico | Papel | Metal | Rechazo", "Decisión de la regla de la primera lectura."),
    ("dec_mayoria", "categórica", "Plástico | Papel | Metal | Rechazo", "Decisión del voto mayoritario."),
    ("dec_suma", "categórica", "Plástico | Papel | Metal | Rechazo", "Decisión de la suma de confianzas."),
    ("dec_red", "categórica", "Plástico | Papel | Metal | Rechazo", "Decisión del perceptrón multicapa (16-8, umbral 0,45)."),
    ("acierto_red", "binaria", "0 | 1", "1 si la decisión del perceptrón coincide con la clase real."),
]


def filas():
    for e, esc in enumerate(ESCENARIOS):
        for r in range(1, REPETICIONES + 1):
            semilla = 1000 * (e + 1) + r
            rng = np.random.default_rng(semilla)
            y_tr = generar_piezas(N_ENTRENAMIENTO, rng)
            l_tr, c_tr = generar_lecturas(y_tr, esc, rng)
            red = RedDecision(semilla=semilla).entrenar(l_tr, c_tr, y_tr)
            y = generar_piezas(N_PRUEBA, rng)
            lec, conf = generar_lecturas(y, esc, rng)
            d = [primera_lectura(lec), voto_mayoritario(lec), suma_confianza(lec, conf), red.decidir(lec, conf)]
            for i in range(len(y)):
                yield [esc, r, semilla, i + 1, CLASES[y[i]], *[ETIQUETAS[v] for v in lec[i]],
                       *[round(float(c), 4) for c in conf[i]], *[NOMBRE[int(x[i])] for x in d],
                       int(d[3][i] == y[i])]
            print(f"{esc} rep {r:2d}: exactitud red = {100 * (d[3] == y).mean():.2f} %")


def main():
    DATOS.mkdir(exist_ok=True)
    datos = list(filas())
    with open(DATOS / "dataset_lecturas.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); w.writerow(CAMPOS); w.writerows(datos)
    try:
        import xlsxwriter
        wb = xlsxwriter.Workbook(str(DATOS / "dataset_lecturas.xlsx"))
        b = wb.add_format({"bold": True, "bg_color": "#1E2761", "font_color": "white"})
        ws = wb.add_worksheet("dataset")
        ws.write_row(0, 0, CAMPOS, b)
        for i, f in enumerate(datos, start=1):
            ws.write_row(i, 0, f)
        ws.freeze_panes(1, 0)
        wd = wb.add_worksheet("diccionario")
        wd.write_row(0, 0, ["variable", "tipo", "valores", "descripción"], b)
        for i, f in enumerate(DICCIONARIO, start=1):
            wd.write_row(i, 0, f)
        wd.set_column(0, 0, 14); wd.set_column(1, 1, 11); wd.set_column(2, 2, 34); wd.set_column(3, 3, 80)
        wb.close()
    except ImportError:
        print("xlsxwriter no instalado: solo se generó el CSV")
    print(len(datos), "filas; parámetros p_acierto =", P_ACIERTO, "p_ninguna =", P_NINGUNA)


if __name__ == "__main__":
    main()
