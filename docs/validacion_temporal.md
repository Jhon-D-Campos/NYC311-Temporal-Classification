# Validación temporal

Módulo: `src/temporal.py` · Pruebas: `tests/test_temporal.py`

## Objetivo

El modelo predice, **en el momento en que se registra una solicitud**, si se cerrará
en menos de 24 horas (`P_24h = 1`). Para que la evaluación refleje ese uso real, cada
corte entrena **solo con el pasado** y evalúa con el periodo inmediatamente posterior.
Un corte aleatorio (`train_test_split`) mezclaría semanas y permitiría aprender de
solicitudes posteriores a las que se evalúan.

## Diseño

```
fold_1:  [ train ─────────┤ valid 10–14 ene )
fold_2:  [ train ─────────────────┤ valid 15–19 ene )
fold_3:  [ train ─────────────────────────┤ valid 20–24 ene )
test  :  [ train ─────────────────────────────────┤ prueba 25–31 ene )
```

| Parámetro (`src/temporal.py`) | Valor | Significado |
|---|---|---|
| `TEST_DAYS` | 7 | Último bloque reservado para la evaluación final |
| `VALID_DAYS` | 5 | Días de cada ventana de validación |
| `N_FOLDS` | 3 | Cortes de validación |
| `TRAIN_DAYS` | `None` | Ventana expansiva (un número activa la ventana deslizante) |
| `LABEL_HORIZON` | 24 h | Tiempo necesario para conocer `P_24h` |

- **Intervalos semiabiertos `[inicio, fin)`**: una solicitud registrada exactamente en el
  límite pertenece a una sola ventana, la que empieza en ese instante.
- **Ventanas consecutivas**: el fin de cada ventana es el inicio de la siguiente; no hay
  huecos ni solapamientos.

## Decisiones y justificación

### 1. Fechas calculadas a partir de los datos

Las fechas no están escritas a mano: se calculan desde el último día con datos hacia
atrás. El bloque de prueba termina a la medianoche posterior al último día y las
ventanas de validación se colocan una tras otra antes de él. Si cambia el periodo
descargado, los cortes se recalculan sin editar fechas. Para casos especiales,
`splits(df, cuts=[...])` acepta fechas explícitas.

### 2. Ventanas de validación del mismo tamaño y prueba de una semana completa

- **Validación de 5 días en los tres cortes.** Ventanas del mismo largo hacen comparables
  las métricas por corte. En el diseño anterior, una ventana de 6 días tenía más peso
  que las de 5.
- **Prueba de 7 días.** El volumen de NYC 311 cambia entre días hábiles, fines de semana
  y festivos. Una semana completa evalúa al modelo con todos los días de la semana.
- **Limitación.** Una ventana de 5 días no puede contener todos los días de la semana,
  así que cada fold tiene una mezcla distinta: el fold_3 (20–24 ene, lunes a viernes)
  no incluye fin de semana, y los otros dos sí.
- **Por qué no validar con 7 días.** Solo hay 31 días de datos (enero de 2025):
  3 × 7 + 7 = 28 días dejaría apenas 3 días de historia para entrenar el primer corte.
  Con ventanas de 5 días, el primer corte entrena con 8 días.

### 3. Ventana expansiva por defecto, deslizante disponible

- **Expansiva** (`TRAIN_DAYS = None`): cada corte entrena con todo el historial anterior.
  Con solo un mes de datos, conservar toda la historia es más valioso que descartarla.
- **Deslizante** (`splits(df, train_days=N)`): entrena con un tamaño fijo, los últimos
  N días. Es útil si el comportamiento antiguo deja de parecerse al actual.
- **Observación.** En la ventana deslizante, el embargo ocupa el último día: con
  `train_days=7`, cada corte entrena con 6 días efectivos. Además, al descartar historia,
  aumenta el riesgo de que el entrenamiento tenga una sola clase (lo detectó una de las
  pruebas al simular datos sin variación).

### 4. Madurez de etiquetas (embargo de 24 horas)

Una solicitud solo entra al entrenamiento de un corte si **su etiqueta ya se conocía en
la fecha del corte**: `label_ready <= inicio`, con `label_ready = created_date + 24 h`.
Si `target.py` no entrega `label_ready`, el módulo la calcula con `LABEL_HORIZON`.

Ejemplo: una solicitud registrada el 9 de enero a las 12:00 se resuelve hasta el 10 a
las 12:00. En el corte del 10 de enero a las 00:00 su resultado todavía no existe, así
que no entra al entrenamiento. Usarla sería **fuga de datos**: aprender con información
del futuro.

Costo: el día anterior a cada corte no entra al entrenamiento. En la verificación con
datos reales, el entrenamiento del bloque de prueba excluyó 1,220 solicitudes
(las del 24 de enero).

## Verificación

`python -m pytest tests/test_temporal.py` ejecuta 23 pruebas con datos sintéticos
(una solicitud por hora durante enero):

| Grupo | Qué verifica |
|---|---|
| Fronteras | El inicio de cada ventana entra en validación; el fin queda fuera y pertenece al corte siguiente |
| Ausencia de solapamiento | Entrenamiento y validación no comparten filas; las ventanas no se enciman ni dejan huecos; la prueba es el último bloque |
| Madurez de etiquetas | Toda etiqueta de entrenamiento se conocía en el corte; el embargo es exactamente de 24 h; se respeta `label_ready` si existe |
| Ventanas | Número y tamaño de las ventanas; la expansiva crece; la deslizante tiene tamaño fijo |
| Errores y aviso | Columnas faltantes, fechas en texto, historia insuficiente y entrenamiento con una clase detienen el programa; validación con una clase emite un aviso |
| Compatibilidad | Contrato con `train.py`; con las fechas del módulo anterior separa exactamente las mismas filas; `cuts_summary` coincide con `splits` |

**Pruebas de mutación.** Para comprobar que las pruebas detectan errores reales, se
introdujeron errores a propósito en `src/temporal.py`:

| Error introducido | Pruebas que fallaron |
|---|---|
| La validación excluye su inicio (`>=` → `>`) | 2 de fronteras |
| La validación incluye su fin (`<` → `<=`) | 4 (fronteras, solapamiento y compatibilidad) |
| Ventanas encimadas un día | 2 de solapamiento |
| Sin filtro de madurez | Las 3 de madurez; **las 8 de fronteras y solapamiento siguieron pasando** |
| Ventana deslizante por defecto (`TRAIN_DAYS = 7`) | Ventana expansiva y aviso de clase única |

La mutación sin filtro de madurez muestra por qué esas pruebas son necesarias: la fuga
de datos (23 solicitudes con etiqueta desconocida en el fold_1 sintético) pasa
inadvertida para las demás pruebas.

## Tabla de cortes

> **Verificación final:** tabla confirmada después de la integración del proyecto con las 34,803 solicitudes de enero de 2025.

| Corte | Entrenamiento: registros | Solicitudes train | % `P_24h=1` train | Validación / prueba | Solicitudes valid | % `P_24h=1` valid |
|---|---|---|---|---|---|---|
| fold_1 | 1 ene → 9 ene 00:00 | 10,374 | 60.6 | 10 → 14 ene | 6,053 | 64.8 |
| fold_2 | 1 ene → 13 ene 23:56 | 16,917 | 62.1 | 15 → 19 ene | 4,549 | 54.5 |
| fold_3 | 1 ene → 19 ene 00:00 | 21,702 | 60.2 | 20 → 24 ene | 6,011 | 44.5 |
| test | 1 ene → 23 ene 23:59 | 27,272 | 56.8 | 25 → 31 ene | 6,311 | 57.4 |

Para regenerarla desde la raíz del proyecto:

```bash
python -c "from src.io import Dataset; from src.temporal import cuts_summary; print(cuts_summary(Dataset().load_df_target()).to_string())"
```

**Hallazgo.** El porcentaje de solicitudes cerradas en menos de 24 h varía entre
semanas: de 64.8 % (fold_1) a 44.5 % (fold_3). Esto refuerza la necesidad de la
validación temporal y afecta la elección de métrica: un modelo que siempre predice la
clase mayoritaria del entrenamiento (`1`) acierta menos de la mitad en el fold_3.

## Limitaciones

- En el experimento original hay 31 días de datos; las ventanas cortas son un compromiso entre historia y
  representatividad.
- Las ventanas de validación no tienen la misma mezcla de días de la semana.
- La tabla de cortes depende de los filtros de `target.py`; cualquier cambio ahí cambia
  los tamaños.

## Control adicional durante la selección de modelos

El módulo temporal genera 6,011 solicitudes en fold_3.
Sin embargo, train.py aplica un filtro adicional para
utilizar únicamente etiquetas maduras al inicio de la
prueba final, el 25 de enero de 2025.

| Corte | Validación original | Excluidas | Validación efectiva |
|---|---:|---:|---:|
| fold_1 | 6,053 | 0 | 6,053 |
| fold_2 | 4,549 | 0 | 4,549 |
| fold_3 | 6,011 | 1,220 | 4,791 |
| test | 6,311 | 0 | 6,311 |

La corrección se aplica en ambos experimentos y no modifica
los conjuntos de entrenamiento ni la prueba final.
