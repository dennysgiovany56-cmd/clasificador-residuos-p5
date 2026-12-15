"""Demostración: clasifica piezas simuladas y guarda cada decisión en registro/historial.csv.

Uso:
    py app.py                      # abre la ventana
    py app.py --captura ruta.png   # procesa 25 piezas, guarda una captura y se cierra
"""
import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk

import numpy as np

from clasificador import generar_piezas, generar_lecturas, primera_lectura, voto_mayoritario, suma_confianza, RedDecision
from clasificador.modelo import CLASES, ETIQUETAS, INCONCLUSO

RAIZ = Path(__file__).resolve().parent
REGISTRO = RAIZ / "registro" / "historial.csv"
CAMPOS = ["fecha", "hora", "id", "clase_real", "r1", "r2", "r3", "c1", "c2", "c3", "clase", "ruta"]
RUTAS = {0: "Contenedor plástico", 1: "Contenedor papel", 2: "Contenedor metal", INCONCLUSO: "Rechazo"}
NAVY, NARANJA, FONDO = "#1E2761", "#E8A33D", "#EEF2FA"


class App:
    def __init__(self, root, escenario="util"):
        self.root = root
        self.rng = np.random.default_rng()
        self.escenario = tk.StringVar(value=escenario)
        self.redes = {}
        self.contador = {k: 0 for k in RUTAS}
        self.n = self._ultimo_id()
        root.title("Clasificador de residuos - Proyecto 5")
        root.configure(bg="white")
        self._interfaz()

    # ---------- modelo ----------
    def red(self):
        esc = self.escenario.get()
        if esc not in self.redes:
            rng = np.random.default_rng(7)
            y = generar_piezas(1000, rng)
            lec, conf = generar_lecturas(y, esc, rng)
            self.redes[esc] = RedDecision(semilla=7).entrenar(lec, conf, y)
        return self.redes[esc]

    def _ultimo_id(self):
        if not REGISTRO.exists():
            return 0
        with open(REGISTRO, encoding="utf-8") as fh:
            return sum(1 for _ in fh) - 1

    # ---------- interfaz ----------
    def _interfaz(self):
        st = ttk.Style()
        st.theme_use("clam")
        st.configure("Treeview", font=("Arial", 11), rowheight=26)
        st.configure("Treeview.Heading", font=("Arial", 11, "bold"), background=NAVY, foreground="white")

        top = tk.Frame(self.root, bg=NAVY)
        top.pack(fill="x")
        tk.Label(top, text="Clasificación de plástico, papel y metal", font=("Arial", 20, "bold"),
                 fg="white", bg=NAVY).pack(side="left", padx=16, pady=12)
        tk.Label(top, text="Grupo 5 · Ingeniería Mecatrónica · UNAJ", font=("Arial", 12),
                 fg=NARANJA, bg=NAVY).pack(side="right", padx=16)

        ctrl = tk.Frame(self.root, bg="white")
        ctrl.pack(fill="x", padx=16, pady=10)
        tk.Label(ctrl, text="Escenario:", font=("Arial", 12), bg="white").pack(side="left")
        ttk.Combobox(ctrl, textvariable=self.escenario, values=["util", "sin_relacion"], width=14,
                     state="readonly", font=("Arial", 12)).pack(side="left", padx=6)
        for txt, n in (("Procesar pieza", 1), ("Procesar 20", 20)):
            tk.Button(ctrl, text=txt, font=("Arial", 12, "bold"), bg=NAVY, fg="white", padx=12,
                      command=lambda n=n: self.procesar(n)).pack(side="left", padx=6)
        tk.Label(ctrl, text=f"Registro: {REGISTRO.relative_to(RAIZ)}", font=("Arial", 11), fg="#595959",
                 bg="white").pack(side="right")

        mid = tk.Frame(self.root, bg="white")
        mid.pack(fill="x", padx=16)
        pieza = tk.LabelFrame(mid, text=" Última pieza ", font=("Arial", 12, "bold"), fg=NAVY, bg=FONDO, padx=12, pady=8)
        pieza.pack(side="left", fill="both", expand=True)
        self.lbl = {}
        filas = ["Pieza", "Clase real", "Lectura 1", "Lectura 2", "Lectura 3", "Primera", "Mayoría", "Suma", "Red (final)"]
        for i, f in enumerate(filas):
            tk.Label(pieza, text=f + ":", font=("Arial", 12, "bold" if f == "Red (final)" else "normal"),
                     bg=FONDO, anchor="w", width=12).grid(row=i, column=0, sticky="w")
            self.lbl[f] = tk.Label(pieza, text="-", font=("Arial", 12, "bold" if f == "Red (final)" else "normal"),
                                   bg=FONDO, anchor="w", width=30)
            self.lbl[f].grid(row=i, column=1, sticky="w")

        cont = tk.LabelFrame(mid, text=" Contenedores ", font=("Arial", 12, "bold"), fg=NAVY, bg="white", padx=8, pady=8)
        cont.pack(side="left", fill="both", padx=(12, 0))
        self.lbl_cont = {}
        for i, (k, nombre) in enumerate(RUTAS.items()):
            caja = tk.Frame(cont, bg=NAVY if k != INCONCLUSO else "#7F7F7F", width=150, height=120)
            caja.grid(row=i // 2, column=i % 2, padx=6, pady=6)
            caja.grid_propagate(False)
            self.lbl_cont[k] = tk.Label(caja, text="0", font=("Arial", 30, "bold"), fg=NARANJA,
                                        bg=caja["bg"])
            self.lbl_cont[k].place(relx=0.5, rely=0.38, anchor="center")
            tk.Label(caja, text=nombre.replace("Contenedor ", "").capitalize(), font=("Arial", 12, "bold"),
                     fg="white", bg=caja["bg"]).place(relx=0.5, rely=0.8, anchor="center")

        tabla = tk.LabelFrame(self.root, text=" Historial (CSV) ", font=("Arial", 12, "bold"), fg=NAVY, bg="white")
        tabla.pack(fill="both", expand=True, padx=16, pady=10)
        cols = ("hora", "id", "real", "lecturas", "conf", "clase", "ruta")
        self.tree = ttk.Treeview(tabla, columns=cols, show="headings", height=8)
        anchos = (90, 80, 90, 260, 170, 90, 170)
        for c, w in zip(cols, anchos):
            self.tree.heading(c, text=c.capitalize())
            self.tree.column(c, width=w, anchor="center")
        self.tree.pack(fill="both", expand=True, padx=6, pady=6)

    # ---------- lógica ----------
    def procesar(self, cuantas):
        esc = self.escenario.get()
        y = self.rng.integers(0, len(CLASES), size=cuantas)
        lec, conf = generar_lecturas(y, esc, self.rng)
        dec = {
            "Primera": primera_lectura(lec),
            "Mayoría": voto_mayoritario(lec),
            "Suma": suma_confianza(lec, conf),
            "Red (final)": self.red().decidir(lec, conf),
        }
        REGISTRO.parent.mkdir(exist_ok=True)
        if not REGISTRO.exists():
            # utf-8-sig para que Excel muestre bien las tildes
            with open(REGISTRO, "w", newline="", encoding="utf-8-sig") as fh:
                csv.writer(fh).writerow(CAMPOS)
        with open(REGISTRO, "a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            for i in range(cuantas):
                self.n += 1
                ahora = datetime.now()
                final = int(dec["Red (final)"][i])
                pid = f"P-{self.n:04d}"
                fila = [ahora.strftime("%Y-%m-%d"), ahora.strftime("%H:%M:%S"), pid, CLASES[y[i]],
                        *[ETIQUETAS[r] for r in lec[i]], *[f"{c:.2f}" for c in conf[i]],
                        ETIQUETAS[final] if final != INCONCLUSO else "Inconclusa", RUTAS[final]]
                w.writerow(fila)
                self.contador[final] += 1
                self.tree.insert("", 0, values=(fila[1], pid, CLASES[y[i]], " / ".join(fila[4:7]),
                                                " / ".join(fila[7:10]), fila[10], fila[11]))
        i = cuantas - 1
        self.lbl["Pieza"]["text"] = f"P-{self.n:04d}"
        self.lbl["Clase real"]["text"] = CLASES[y[i]]
        for j in range(3):
            self.lbl[f"Lectura {j + 1}"]["text"] = f"{ETIQUETAS[lec[i, j]]}  (confianza {conf[i, j]:.2f})"
        for m, d in dec.items():
            v = int(d[i])
            txt = (CLASES[v] if v != INCONCLUSO else "Inconclusa")
            if m == "Red (final)":
                txt += f"  →  {RUTAS[v]}"
            self.lbl[m]["text"] = txt
        for k, l in self.lbl_cont.items():
            l["text"] = str(self.contador[k])


def capturar(root, ruta):
    from PIL import ImageGrab
    root.update()
    x, y = root.winfo_rootx(), root.winfo_rooty()
    w, h = root.winfo_width(), root.winfo_height()
    ImageGrab.grab(bbox=(x, y, x + w, y + h)).save(ruta)
    print("captura:", ruta)
    root.destroy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captura")
    ap.add_argument("--escenario", default="util")
    args = ap.parse_args()
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    root = tk.Tk()
    root.geometry("1040x760+60+40")
    app = App(root, args.escenario)
    if args.captura:
        root.attributes("-topmost", True)
        root.after(800, lambda: app.procesar(24))
        root.after(1600, lambda: app.procesar(1))
        root.after(3000, lambda: capturar(root, args.captura))
    root.mainloop()


if __name__ == "__main__":
    main()
