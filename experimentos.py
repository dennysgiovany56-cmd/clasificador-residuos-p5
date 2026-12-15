"""Experimento: 30 repeticiones × 2 escenarios × 4 métodos.

En cada repetición:
  * se entrena la red con 3 000 piezas simuladas (1 000 por clase);
  * se evalúa con 900 piezas nuevas (300 por clase);
  * se mide el % de piezas clasificadas en su clase correcta
    (una pieza inconclusa cuenta como error, porque va a rechazo).

Salidas en resultados/:
  repeticiones.csv, resumen.csv, validacion.csv, prueba_estadistica.txt, figura_resultados.png
"""
from pathlib import Path
import csv

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from clasificador import (generar_piezas, generar_lecturas, primera_lectura, voto_mayoritario,
                          suma_confianza, RedDecision, teoria)
from clasificador.modelo import ESCENARIOS, INCONCLUSO

REPETICIONES = 30
N_PRUEBA = 300        # por clase
N_ENTRENAMIENTO = 1000  # por clase
METODOS = ("Primera", "Mayoría", "Suma", "Red")
NOMBRE_ESC = {"util": "Confianza útil", "sin_relacion": "Sin relación"}
SALIDA = Path(__file__).resolve().parent / "resultados"


def una_repeticion(escenario, semilla):
    rng = np.random.default_rng(semilla)
    y_tr = generar_piezas(N_ENTRENAMIENTO, rng)
    lec_tr, conf_tr = generar_lecturas(y_tr, escenario, rng)
    red = RedDecision(semilla=semilla).entrenar(lec_tr, conf_tr, y_tr)

    y = generar_piezas(N_PRUEBA, rng)
    lec, conf = generar_lecturas(y, escenario, rng)
    decisiones = {
        "Primera": primera_lectura(lec),
        "Mayoría": voto_mayoritario(lec),
        "Suma": suma_confianza(lec, conf),
        "Red": red.decidir(lec, conf),
    }
    fila = {}
    for m, d in decisiones.items():
        fila[m] = 100 * (d == y).mean()
        fila[m + "_inconclusas"] = int((d == INCONCLUSO).sum())
    return fila


def main():
    SALIDA.mkdir(exist_ok=True)
    filas = []
    for esc in ESCENARIOS:
        for r in range(1, REPETICIONES + 1):
            f = una_repeticion(esc, semilla=1000 * (ESCENARIOS.index(esc) + 1) + r)
            f.update({"escenario": esc, "repeticion": r})
            filas.append(f)
            print(f"{esc} rep {r:2d}: " + "  ".join(f"{m}={f[m]:.1f}" for m in METODOS))

    campos = ["escenario", "repeticion"] + [m for m in METODOS] + [m + "_inconclusas" for m in METODOS]
    with open(SALIDA / "repeticiones.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=campos)
        w.writeheader()
        w.writerows(filas)

    # ----- resumen -----
    res = {}
    with open(SALIDA / "resumen.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["escenario", "metodo", "media_%", "desv_est_%", "min_%", "max_%"])
        for esc in ESCENARIOS:
            for m in METODOS:
                v = np.array([f[m] for f in filas if f["escenario"] == esc])
                res[(esc, m)] = v
                w.writerow([esc, m, f"{v.mean():.2f}", f"{v.std(ddof=1):.2f}", f"{v.min():.2f}", f"{v.max():.2f}"])

    # ----- prueba estadística: red vs voto mayoritario (pareada, 30 repeticiones) -----
    lineas = []
    for esc in ESCENARIOS:
        red, may = res[(esc, "Red")], res[(esc, "Mayoría")]
        dif = red - may
        t = stats.ttest_rel(red, may)
        wx = stats.wilcoxon(red, may)
        lineas.append(
            f"{esc}: red {red.mean():.2f} ± {red.std(ddof=1):.2f} %, mayoría {may.mean():.2f} ± {may.std(ddof=1):.2f} %, "
            f"diferencia media {dif.mean():+.2f} pp (DE {dif.std(ddof=1):.2f}); "
            f"t pareada t({len(dif) - 1}) = {t.statistic:.2f}, p = {t.pvalue:.3g}; "
            f"Wilcoxon W = {wx.statistic:.1f}, p = {wx.pvalue:.3g}"
        )
    (SALIDA / "prueba_estadistica.txt").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    print("\n".join(lineas))

    # ----- validación: teoría vs software -----
    e = teoria.contar_enumerando()
    sin_rel = {m: res[("sin_relacion", m)].mean() for m in METODOS}
    val = [
        ("Ternas posibles |R³|", f"4³ = {teoria.total_ternas()}", e["total"]),
        ("Ternas sin repetición", f"P(4,3) = {teoria.ternas_sin_repeticion()}", e["sin_repeticion"]),
        ("Ternas con mayoría de clase", f"3·(3·3 + 1) = {teoria.ternas_con_mayoria_de_clase()}", e["con_mayoria"]),
        ("Acierto de la primera lectura (%)", f"{100 * teoria.prob_primera_correcta():.1f}", f"{sin_rel['Primera']:.1f}"),
        ("Acierto del voto mayoritario (%)", f"{100 * teoria.prob_mayoria_correcta():.1f}", f"{sin_rel['Mayoría']:.1f}"),
    ]
    with open(SALIDA / "validacion.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["caso", "valor_teorico", "software"])
        w.writerows(val)
    for v in val:
        print("VALIDACION", v)

    # ----- figura: medido (media ± DE) con el valor teórico superpuesto -----
    plt.rcParams.update({"font.family": "Arial", "font.size": 26})
    fig, ax = plt.subplots(figsize=(9.6, 7.2), dpi=300)
    x = np.arange(len(METODOS))
    ancho = 0.38
    colores = {"util": "#1E2761", "sin_relacion": "#E8A33D"}
    for i, esc in enumerate(ESCENARIOS):
        medias = [res[(esc, m)].mean() for m in METODOS]
        de = [res[(esc, m)].std(ddof=1) for m in METODOS]
        pos = x + (i - 0.5) * ancho
        ax.bar(pos, medias, ancho, yerr=de, capsize=6, color=colores[esc], label=NOMBRE_ESC[esc],
               error_kw={"elinewidth": 2, "ecolor": "#333333"})
        for px, mv in zip(pos, medias):
            ax.text(px, mv + 2.2, f"{mv:.1f}".replace(".", ","), ha="center", va="bottom", fontsize=21, fontweight="bold")
    teo = {"Primera": 100 * teoria.prob_primera_correcta(), "Mayoría": 100 * teoria.prob_mayoria_correcta()}
    for j, m in enumerate(METODOS):
        if m in teo:
            ax.plot([j - 0.42, j + 0.42], [teo[m]] * 2, color="#C0392B", lw=3.5, ls="--",
                    label="Valor teórico" if j == 0 else None, zorder=5)
    ax.set_xticks(x, METODOS)
    ax.set_ylim(0, 108)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("Piezas bien clasificadas (%)")
    ax.yaxis.grid(True, color="#D9D9D9")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=22, frameon=False, ncol=3, handlelength=1.4, columnspacing=1.0)
    fig.tight_layout()
    fig.savefig(SALIDA / "figura_resultados.png", dpi=300)
    print("listo:", SALIDA)


if __name__ == "__main__":
    main()
