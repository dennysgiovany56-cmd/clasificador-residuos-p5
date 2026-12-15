# Clasificación de plástico, papel y metal con YOLOv8 y aprendizaje automático

**Proyecto 5 · Estructuras Discretas I (070234)** · Escuela Profesional de Ingeniería Mecatrónica · Universidad Nacional de Juliaca · Docente: Dr. Fidel Huanco Ramos · Semestre 2026-2

Autores: Rubén Laime Condori, Helard Noe Huancollo Huancollo, Dennis Giovani Uturunco Ccori y Ecler Gutierrez Quispe.

## Qué hace

Una cámara toma **tres lecturas** de cada pieza que pasa por la faja. Cada lectura es una de
`R = {Plástico, Papel, Metal, Ninguna}` y trae una confianza entre 0 y 1.
El software decide a qué contenedor va la pieza con cuatro métodos:

| Método | Regla |
|---|---|
| Primera | usa solo la primera lectura |
| Mayoría | clase con al menos 2 de 3 votos; si no la hay, rechazo |
| Suma | clase con mayor suma de confianza |
| Red | perceptrón multicapa (16 y 8 neuronas) con umbral 0,45 |

Las lecturas son **simuladas**: con probabilidad 0,08 el detector no ve nada y, si ve algo,
acierta con probabilidad 0,75. Se prueban dos escenarios: *confianza útil* (las lecturas
correctas tienen más confianza) y *sin relación* (la confianza no depende del acierto).

## Fundamento matemático

* Ternas posibles: |R³| = 4³ = **64** (principio de la multiplicación).
* Ternas sin repetición: P(4, 3) = **24**; ternas con mayoría de clase: 3·(C(3,2)·3 + 1) = **30**.
* Con `a = 0,92 · 0,75 = 0,69`, el voto mayoritario acierta con probabilidad `3a² − 2a³ ≈ 0,771`.

`tests/test_teoria.py` comprueba que el software reproduce estos valores.

## Resultados (30 repeticiones, 900 piezas de prueba cada una)

| Método | Confianza útil | Sin relación |
|---|---|---|
| Primera | 69,2 ± 1,4 % | 68,9 ± 1,4 % |
| Mayoría | 76,9 ± 1,0 % | 77,0 ± 1,6 % |
| Suma | 92,9 ± 0,8 % | 83,9 ± 1,2 % |
| Red | **96,4 ± 0,7 %** | 82,4 ± 1,4 % |

Red frente a mayoría (t pareada, 29 g. l.): +19,5 pp con confianza útil y +5,5 pp sin relación, p < 0,001 en ambos casos.
Detalle en `resultados/`.

![Resultados](resultados/figura_resultados.png)

## Cómo ejecutarlo

```
pip install -r requirements.txt
python -m pytest tests          # pruebas
python experimentos.py          # 30 repeticiones; escribe resultados/
python sensibilidad.py          # exactitud según la calidad del detector (p de 0,55 a 0,95)
python analisis_modelo.py       # matriz de confusión y curva de pérdida de la red
python generar_dataset.py       # dataset completo (54 000 piezas) en datos/ (CSV y XLSX)
python app.py                   # demostración con registro en registro/historial.csv
```

![Demostración](resultados/captura_app.png)

## Estructura

```
clasificador/   modelo.py (simulación), metodos.py (decisión), teoria.py (conteo y probabilidad)
experimentos.py experimento completo y figura
app.py          interfaz Tkinter + historial CSV
tests/          pruebas con pytest
resultados/     CSV, prueba estadística, figura y captura
```

## Limitaciones

Las lecturas no vienen de una cámara real: imitan la salida de un detector como YOLOv8.
El siguiente paso es entrenar el detector con imágenes etiquetadas (por ejemplo, el conjunto TACO) y
probar el sistema con residuos reales.
