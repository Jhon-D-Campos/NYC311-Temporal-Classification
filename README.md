# NYC 311 — Clasificación temporal de solicitudes

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Tests](https://img.shields.io/badge/tests-50_passed-brightgreen)
![Ruff](https://img.shields.io/badge/Ruff-passed-brightgreen)
![ML](https://img.shields.io/badge/Machine-Learning-orange)

## Integrantes del equipo

- Jhonatan Enrique Díaz Campos
- Elias Israel Sierra Rangel
- Osmar Adrián Delgado Camacho
- Yuli del Carmen Gutiérrez Rodríguez

## 1. Objetivo

Desarrollar un sistema de clasificación binaria capaz de
predecir, en el momento del registro de una solicitud de NYC 311,
si esta será cerrada en menos de 24 horas.

Adicionalmente, se analiza si incrementar la cantidad de datos
históricos de entrenamiento mejora el rendimiento predictivo.

## 2. Fuente de datos

Los datos se obtienen mediante la API pública de NYC Open Data:

- API: https://data.cityofnewyork.us/resource/erm2-nwe9.json
- Repositorio base: https://github.com/IvTole/Intro_IA_ML_CUGDL
- Referencia académica: tema 05, procesamiento modular de ML.

Se utilizan solicitudes cuyo identificador termina en 0,
siguiendo el criterio de muestreo del código original.
Este subconjunto no garantiza representatividad de toda la población.

### Periodos analizados

| Experimento | Inicio | Fin exclusivo | Solicitudes |
|---|---|---|---:|
| Enero | 2025-01-01 | 2025-02-01 | 34,803 |
| Diciembre y enero | 2024-12-01 | 2025-02-01 | 66,261 |

Ambos conjuntos contienen 11 columnas después del procesamiento
y no presentan identificadores duplicados.

### Distribución de la variable objetivo

| Periodo | Clase 0 | Clase 1 | Total |
|---|---:|---:|---:|
| Enero | 14,988 | 19,815 | 34,803 |
| Diciembre y enero | 29,465 | 36,796 | 66,261 |

## 3. Variable objetivo y características

La variable objetivo P_24h se define de la siguiente manera:

- 1: la solicitud se cierra en menos de 24 horas.
- 0: se cierra a las 24 horas o después, o no consta
  cierre después de observar al menos 24 horas.

Se excluyen registros sin fecha válida de creación,
duraciones negativas y etiquetas que todavía no han madurado.
Los cierres rápidos se conservan.

### Variables predictoras

| Variable | Tipo |
|---|---|
| complaint_type | Categórica |
| borough | Categórica |
| open_data_channel_type | Categórica |
| location_type | Categórica |
| weekday | Categórica |
| hour | Numérica |

La hora y el día de la semana se derivan de created_date.

No se utilizan el identificador, la fecha de cierre,
la duración ni la disponibilidad de la etiqueta como predictores.

## 4. Metodología de validación temporal

Se utiliza una ventana expansiva con tres cortes de validación
de cinco días y un bloque final de prueba de siete días.

La ventana expansiva permite aprovechar toda la información
histórica disponible antes de cada corte.

Para evitar fuga temporal, solamente se utilizan solicitudes
cuyas etiquetas ya están disponibles al inicio de la validación.
Se aplica una espera conservadora de 24 horas desde su creación.

Las fechas corresponden al horario local de Nueva York.
Los intervalos incluyen el inicio y excluyen el final.

### Cortes y tamaños reales

| Corte | Inicio evaluación | Fin exclusivo | Train enero | Train ampliado | Evaluación |
|---|---|---|---:|---:|---:|
| Fold 1 | 2025-01-10 | 2025-01-15 | 10,374 | 41,832 | 6,053 |
| Fold 2 | 2025-01-15 | 2025-01-20 | 16,917 | 48,375 | 4,549 |
| Fold 3 | 2025-01-20 | 2025-01-25 | 21,702 | 53,160 | 4,791 |
| Test | 2025-01-25 | 2025-02-01 | 27,272 | 58,730 | 6,311 |

El entrenamiento comienza el 1 de enero de 2025 para el
primer experimento y el 1 de diciembre de 2024 para el segundo.

Se verificó que ambos experimentos tienen los mismos
identificadores, características y etiquetas en cada conjunto
de validación y prueba.

Esto permite comparar el efecto de incorporar 31,458 solicitudes
históricas adicionales bajo condiciones de evaluación equivalentes.

El bloque final de prueba no se utiliza para seleccionar modelos
ni hiperparámetros.


### Madurez de etiquetas para la selección de hiperparámetros

Además del embargo aplicado al entrenamiento de cada corte,
se exige que las etiquetas de validación estén disponibles
al inicio del bloque de prueba final (25 de enero de 2025).

En el tercer corte se excluyen 1,220 solicitudes cuyas
etiquetas todavía no habían madurado en esa fecha.

Por tanto, el tercer corte conserva 4,791 solicitudes
elegibles de las 6,011 originales. Los intervalos temporales
se mantienen, pero el conjunto efectivo de validación
se reduce.

Esta condición se aplica a ambos experimentos.
Los conjuntos de entrenamiento y prueba permanecen intactos.

## 5. Preprocesamiento

El preprocesamiento se integra en pipelines de scikit-learn:

- Imputación numérica mediante la mediana.
- Estandarización mediante StandardScaler.
- Imputación categórica con el valor sin_dato.
- Codificación mediante OneHotEncoder.
- Manejo de categorías desconocidas con handle_unknown=ignore.

Cada pipeline se ajusta exclusivamente con los datos de
entrenamiento del corte correspondiente.

## 6. Modelos e hiperparámetros

Se comparan tres tipos de modelos y ocho configuraciones.

| Modelo | Hiperparámetros | Configuraciones |
|---|---|---:|
| DummyClassifier | strategy=most_frequent | 1 |
| LogisticRegression | C=0.1, 1, 10; max_iter=1000 | 3 |
| RandomForestClassifier | 80 árboles; profundidad=10,20; hoja mínima=2,10 | 4 |

Se utiliza random_state=42 en los modelos que lo admiten.

DummyClassifier proporciona una referencia basada en la clase
mayoritaria del entrenamiento.

La regresión logística ofrece eficiencia computacional y
una referencia lineal interpretable.

Random Forest permite representar relaciones no lineales
e interacciones entre características, aunque implica
un mayor costo computacional.

## 7. Métricas y selección del modelo

La métrica principal es F1-score de la clase positiva,
porque combina precisión y sensibilidad de los cierres rápidos.

También se reportan:

- Accuracy.
- Precision.
- Recall.
- Balanced accuracy.
- Matriz de confusión.

Balanced accuracy complementa F1 al considerar el rendimiento
sobre ambas clases.

La selección se realiza mediante el F1 promedio de los tres
cortes de validación. En caso de empate exacto se conserva
el orden alfabético de los identificadores de modelo.

El modelo ganador se vuelve a entrenar con los datos elegibles
anteriores al bloque final y se evalúa sobre dicho bloque.

## 8. Resultados de validación

### F1 promedio por configuración

| Modelo | Enero | Diciembre y enero |
|---|---:|---:|
| Logistic C=10 | 0.869089 | 0.873333 |
| Logistic C=1 | 0.868381 | 0.873168 |
| Logistic C=0.1 | 0.864112 | 0.870726 |
| RF depth=20 leaf=10 | 0.855233 | 0.861288 |
| RF depth=20 leaf=2 | 0.854785 | 0.858478 |
| RF depth=10 leaf=2 | 0.847508 | 0.838941 |
| RF depth=10 leaf=10 | 0.836127 | 0.838062 |
| Dummy | 0.691010 | 0.691010 |

La regresión logística con C=10 obtiene el mayor F1 promedio
en ambos experimentos.

### F1 del modelo ganador por corte

| Corte | Enero | Diciembre y enero |
|---|---:|---:|
| Fold 1 | 0.927064 | 0.929721 |
| Fold 2 | 0.866838 | 0.876486 |
| Fold 3 | 0.813364 | 0.813793 |
| Promedio | 0.869089 | 0.873333 |

El rendimiento varía entre cortes, lo que evidencia la
importancia de evaluar el modelo en diferentes periodos.

Las métricas completas de las ocho configuraciones
se encuentran en los siguientes archivos:

- [Validación de enero](results/2025-01-01_2025-02-01/validation.csv)
- [Validación ampliada](results/2024-12-01_2025-02-01/validation.csv)
- [Ranking de enero](results/2025-01-01_2025-02-01/ranking.csv)
- [Ranking ampliado](results/2024-12-01_2025-02-01/ranking.csv)

## 9. Resultados de prueba final

Ambos modelos se evalúan sobre las mismas 6,311 solicitudes
registradas entre el 25 y el 31 de enero de 2025.

| Métrica | Enero | Diciembre y enero | Diferencia (pp) |
|---|---:|---:|---:|
| Accuracy | 86.20% | 86.37% | +0.174 |
| Precision | 92.39% | 92.63% | +0.235 |
| Recall | 82.78% | 82.86% | +0.083 |
| F1 | 87.32% | 87.47% | +0.151 |
| Balanced accuracy | 86.79% | 86.98% | +0.190 |

Las diferencias se expresan en puntos porcentuales y
se calculan antes de redondear.

### Matriz de confusión: enero

| Clase real / predicción | Predicción 0 | Predicción 1 |
|---|---:|---:|
| Real 0 | 2,440 | 247 |
| Real 1 | 624 | 3,000 |

### Matriz de confusión: diciembre y enero

| Clase real / predicción | Predicción 0 | Predicción 1 |
|---|---:|---:|
| Real 0 | 2,448 | 239 |
| Real 1 | 621 | 3,003 |

### Interpretación de los errores

- Verdadero positivo: identifica correctamente un cierre rápido.
- Verdadero negativo: identifica correctamente una solicitud
  que no se cierra en menos de 24 horas.
- Falso positivo: anticipa un cierre rápido que no ocurre.
- Falso negativo: anticipa una demora aunque la solicitud
  se cierra en menos de 24 horas.

El periodo ampliado reduce los errores de 871 a 860,
obteniendo 11 aciertos adicionales.

## 10. Comparación de periodos y conclusiones

La ampliación del periodo de consulta incrementó el conjunto
de datos en 31,458 solicitudes, aproximadamente un 90.4%.

La regresión logística con C=10 fue el modelo seleccionado
en ambos experimentos.

El F1 promedio de validación aumentó de 0.869089 a 0.873333,
mientras que el F1 de prueba final aumentó de 0.873235
a 0.874745.

Aunque incorporar información histórica adicional produjo
una mejora en las cinco métricas finales, su magnitud fue pequeña.

Los resultados muestran que aumentar la cantidad de datos
no garantiza una mejora proporcional del rendimiento.

No se afirma significancia estadística, debido a que
no se realizó una prueba inferencial para demostrarla.

La regresión logística representa una alternativa adecuada
para este problema, al superar al baseline y a las
configuraciones evaluadas de Random Forest en validación.

## 11. Estructura del repositorio

    NYC311-Temporal-Classification/
    ├── docs/
    │   └── validacion_temporal.md
    ├── src/
    │   ├── config.py
    │   ├── io.py
    │   ├── target.py
    │   ├── temporal.py
    │   ├── preprocessor.py
    │   ├── models.py
    │   └── evaluation.py
    ├── tests/
    │   ├── test_target.py
    │   ├── test_temporal.py
    │   ├── test_models.py
    │   ├── test_evaluation.py
│   └── test_train.py
    ├── results/
    │   ├── 2025-01-01_2025-02-01/
    │   ├── 2024-12-01_2025-02-01/
    │   ├── period_comparison.csv
    │   └── period_differences.csv
    ├── compare_periods.py
    ├── train.py
    ├── requirements.txt
    ├── LICENSE
    └── README.md

## 12. Reproducción de los experimentos

Se recomienda Python 3.12.

### Instalación

    git clone https://github.com/Jhon-D-Campos/NYC311-Temporal-Classification.git
    cd NYC311-Temporal-Classification
    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

### Experimento de enero

    NYC311_START_DATE=2025-01-01 NYC311_END_DATE=2025-02-01 python train.py

### Experimento ampliado

    NYC311_START_DATE=2024-12-01 NYC311_END_DATE=2025-02-01 python train.py

### Ejecutar y comparar ambos experimentos

    python -u compare_periods.py

La descarga se realiza automáticamente desde la API.
Los datos se almacenan en una caché local dentro de src/data/.

Los archivos de resultados se guardan por separado para
evitar que un experimento sobrescriba al otro.

## 13. Pruebas y calidad del código

Se implementaron 50 pruebas unitarias:

| Módulo | Pruebas aprobadas |
|---|---:|
| Variable objetivo | 6 |
| Validación temporal | 23 |
| Modelos | 8 |
| Evaluación | 11 |
| Madurez de validación | 2 |
| Total | 50 |

### Ejecutar pruebas

    python -m pytest tests/ -v

### Verificar estilo y formato

    python -m pip install ruff
    ruff check .
    ruff format --check .

Resultados de la verificación final:

- 50 pruebas aprobadas.
- Cero errores de Ruff.
- 17 archivos correctamente formateados.
- Sin dependencias incompatibles detectadas por pip check.

## 14. Limitaciones

- El subconjunto de identificadores terminados en 0 no
  garantiza representatividad de todas las solicitudes.
- La API histórica no garantiza que las características
  categóricas permanezcan idénticas a las del registro inicial.
- Los resultados corresponden a periodos históricos específicos
  y no garantizan el mismo rendimiento en fechas futuras.
- Se observaron advertencias de deprecación relacionadas
  con operaciones temporales de Pandas y NumPy.
  Estas no impidieron ejecutar las pruebas ni los experimentos.
- Los datos de la API pueden actualizarse posteriormente,
  por lo que se recomienda conservar las cachés originales.

## 15. Contribuciones

El desarrollo se organizó mediante ramas de funcionalidad
y Pull Requests hacia develop.

| Integrante | Contribución | Commit |
|---|---|---|
| Jhonatan Enrique Díaz Campos | Datos y target | ceaa50b |
| Elias Israel Sierra Rangel | Validación temporal y pruebas | a20fdee |
| Osmar Adrián Delgado Camacho | Modelos y preprocesamiento | 81f270c |
| Jhonatan Enrique Díaz Campos | Evaluación y pruebas | 0a324b5 |
| Jhonatan Enrique Díaz Campos | Comparación de periodos | f30e043 |
| Jhonatan Enrique Díaz Campos | Integración de resultados | 2cbe460 |

Las contribuciones se documentan de acuerdo con el historial
real de Git.

### Distribución original de responsabilidades

| Integrante | Parte asignada |
|---|---|
| Yuli del Carmen Gutiérrez Rodríguez | Parte 1: ingesta de datos y construcción del target |
| Elias Israel Sierra Rangel | Parte 2: validación temporal |
| Osmar Adrián Delgado Camacho | Parte 3: modelos y preprocesamiento |
| Jhonatan Enrique Díaz Campos | Parte 4: evaluación e integración |

La distribución de responsabilidades corresponde a la
organización original del equipo. La tabla de commits
documenta las contribuciones registradas en Git.

## 16. Documentación complementaria

- [Diseño de validación temporal](docs/validacion_temporal.md)
- [Reproducibilidad de los experimentos](docs/reproducibilidad.md)
- [Comparación de periodos](results/period_comparison.csv)
- [Diferencias entre métricas](results/period_differences.csv)

## 17. Métricas detalladas por corte temporal

Resultados de las ocho configuraciones evaluadas
en los tres cortes temporales de cada experimento.

### Enero de 2025

| Corte | Modelo | Accuracy | Precision | Recall | F1 | Balanced accuracy |
|---|---|---:|---:|---:|---:|---:|
| fold_1 | dummy | 0.647613 | 0.647613 | 1.000000 | 0.786123 | 0.500000 |
| fold_1 | logistic_C=0.1 | 0.905006 | 0.953375 | 0.897194 | 0.924432 | 0.908278 |
| fold_1 | logistic_C=1 | 0.905832 | 0.946429 | 0.905867 | 0.925704 | 0.905817 |
| fold_1 | logistic_C=10 | 0.907484 | 0.947046 | 0.907908 | 0.927064 | 0.907306 |
| fold_1 | rf_depth=10_leaf=2 | 0.896745 | 0.969240 | 0.868112 | 0.915893 | 0.908740 |
| fold_1 | rf_depth=10_leaf=10 | 0.891954 | 0.969253 | 0.860459 | 0.911622 | 0.905148 |
| fold_1 | rf_depth=20_leaf=2 | 0.872956 | 0.953121 | 0.845408 | 0.896039 | 0.884495 |
| fold_1 | rf_depth=20_leaf=10 | 0.898067 | 0.968511 | 0.870918 | 0.917126 | 0.909439 |
| fold_2 | dummy | 0.545395 | 0.545395 | 1.000000 | 0.705832 | 0.500000 |
| fold_2 | logistic_C=0.1 | 0.858430 | 0.927806 | 0.802902 | 0.860847 | 0.863975 |
| fold_2 | logistic_C=1 | 0.863486 | 0.927390 | 0.813382 | 0.866652 | 0.868490 |
| fold_2 | logistic_C=10 | 0.863706 | 0.927816 | 0.813382 | 0.866838 | 0.868731 |
| fold_2 | rf_depth=10_leaf=2 | 0.849637 | 0.936801 | 0.776703 | 0.849273 | 0.856920 |
| fold_2 | rf_depth=10_leaf=10 | 0.846120 | 0.912842 | 0.793632 | 0.849073 | 0.851361 |
| fold_2 | rf_depth=20_leaf=2 | 0.864366 | 0.926740 | 0.815800 | 0.867738 | 0.869215 |
| fold_2 | rf_depth=20_leaf=10 | 0.858650 | 0.923112 | 0.808142 | 0.861810 | 0.863694 |
| fold_3 | dummy | 0.409518 | 0.409518 | 1.000000 | 0.581075 | 0.500000 |
| fold_3 | logistic_C=0.1 | 0.860781 | 0.933110 | 0.711009 | 0.807058 | 0.837830 |
| fold_3 | logistic_C=1 | 0.864329 | 0.934437 | 0.719164 | 0.812788 | 0.842085 |
| fold_3 | logistic_C=10 | 0.864746 | 0.935099 | 0.719674 | 0.813364 | 0.842516 |
| fold_3 | rf_depth=10_leaf=2 | 0.839908 | 0.902900 | 0.682467 | 0.777358 | 0.815783 |
| fold_3 | rf_depth=10_leaf=10 | 0.817992 | 0.864793 | 0.658512 | 0.747685 | 0.793554 |
| fold_3 | rf_depth=20_leaf=2 | 0.855771 | 0.922821 | 0.706932 | 0.800577 | 0.832964 |
| fold_3 | rf_depth=20_leaf=10 | 0.845335 | 0.903503 | 0.696738 | 0.786763 | 0.822565 |

### Diciembre de 2024 y enero de 2025

| Corte | Modelo | Accuracy | Precision | Recall | F1 | Balanced accuracy |
|---|---|---:|---:|---:|---:|---:|
| fold_1 | dummy | 0.647613 | 0.647613 | 1.000000 | 0.786123 | 0.500000 |
| fold_1 | logistic_C=0.1 | 0.910127 | 0.957949 | 0.900765 | 0.928478 | 0.914049 |
| fold_1 | logistic_C=1 | 0.911284 | 0.955316 | 0.905357 | 0.929666 | 0.913766 |
| fold_1 | logistic_C=10 | 0.911284 | 0.954582 | 0.906122 | 0.929721 | 0.913446 |
| fold_1 | rf_depth=10_leaf=2 | 0.900876 | 0.971323 | 0.872704 | 0.919377 | 0.912676 |
| fold_1 | rf_depth=10_leaf=10 | 0.894598 | 0.977312 | 0.857143 | 0.913292 | 0.910287 |
| fold_1 | rf_depth=20_leaf=2 | 0.881216 | 0.970044 | 0.842602 | 0.901843 | 0.897391 |
| fold_1 | rf_depth=20_leaf=10 | 0.901371 | 0.975122 | 0.869898 | 0.919509 | 0.914555 |
| fold_2 | dummy | 0.545395 | 0.545395 | 1.000000 | 0.705832 | 0.500000 |
| fold_2 | logistic_C=0.1 | 0.869202 | 0.927083 | 0.825071 | 0.873107 | 0.873609 |
| fold_2 | logistic_C=1 | 0.872280 | 0.926391 | 0.831923 | 0.876619 | 0.876309 |
| fold_2 | logistic_C=10 | 0.872060 | 0.925594 | 0.832326 | 0.876486 | 0.876027 |
| fold_2 | rf_depth=10_leaf=2 | 0.843922 | 0.957150 | 0.747279 | 0.839294 | 0.853572 |
| fold_2 | rf_depth=10_leaf=10 | 0.845241 | 0.954476 | 0.752116 | 0.841298 | 0.854540 |
| fold_2 | rf_depth=20_leaf=2 | 0.867004 | 0.947947 | 0.800081 | 0.867760 | 0.873686 |
| fold_2 | rf_depth=20_leaf=10 | 0.863047 | 0.944073 | 0.796050 | 0.863766 | 0.869737 |
| fold_3 | dummy | 0.409518 | 0.409518 | 1.000000 | 0.581075 | 0.500000 |
| fold_3 | logistic_C=0.1 | 0.862659 | 0.931217 | 0.717635 | 0.810593 | 0.840436 |
| fold_3 | logistic_C=1 | 0.864329 | 0.932148 | 0.721203 | 0.813218 | 0.842397 |
| fold_3 | logistic_C=10 | 0.864746 | 0.932806 | 0.721713 | 0.813793 | 0.842829 |
| fold_3 | rf_depth=10_leaf=2 | 0.835942 | 0.956522 | 0.627931 | 0.758154 | 0.804068 |
| fold_3 | rf_depth=10_leaf=10 | 0.836569 | 0.955212 | 0.630479 | 0.759595 | 0.804989 |
| fold_3 | rf_depth=20_leaf=2 | 0.860989 | 0.941417 | 0.704383 | 0.805831 | 0.836992 |
| fold_3 | rf_depth=20_leaf=10 | 0.858485 | 0.946453 | 0.693680 | 0.800588 | 0.833231 |

## 18. Declaración de asistencia de inteligencia artificial

Durante el desarrollo del proyecto se utilizó ChatGPT como
herramienta de asistencia para la planificación, generación
y revisión de código, resolución de errores, diseño de
pruebas unitarias, revisión metodológica, interpretación
de resultados y elaboración de documentación técnica.

Las recomendaciones y los fragmentos de código utilizados
fueron sometidos a comprobaciones mediante ejecuciones
locales, pruebas unitarias y herramientas de calidad.

Los resultados numéricos presentados corresponden a
ejecuciones reales de los experimentos.

Las contribuciones individuales se documentan mediante
el historial de commits y Pull Requests del repositorio.
