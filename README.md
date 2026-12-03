# NYC 311 — Predicción de cierre en menos de 24 horas

## Objetivo y datos
Clasificar solicitudes al registrarse. NYC 311 es un servicio no destinado a emergencias. Fuente: https://data.cityofnewyork.us/resource/erm2-nwe9.json. Consulta del tema 05: enero de 2025, identificador terminado en 0 (subconjunto no necesariamente representativo). Código base: https://github.com/IvTole/Intro_IA_ML_CUGDL (licencia incluida).

P_24h=1 si el cierre ocurre antes de 24 horas; 0 si ocurre a las 24 horas o después, o no consta cierre tras observar al menos 24 horas. Se excluyen fechas inválidas y duraciones negativas; no se excluyen cierres rápidos. Se usa una espera conservadora de 24 horas para conocer todas las etiquetas. La API histórica no garantiza que los campos categóricos no hayan sido modificados posteriormente; asumimos que describen el registro inicial. No se usan fecha de cierre, duración ni identificador como predictores. Hora y día se derivan de la creación.

## Reproducción
Python 3.12 recomendado. `python -m venv .venv`, `source .venv/bin/activate`, `pip install -r requirements.txt`, `python train.py`. Descarga automática con caché local; conservar la misma caché para reproducibilidad. Registrar fecha de descarga y hash de la caché. No publicar tokens.

## Validación temporal
Ventana expansiva para aprovechar historia; entrenamiento solo con etiquetas maduras al inicio de cada bloque. Fechas locales de Nueva York, fin exclusivo. Imputación, escalado y codificación ajustados únicamente en entrenamiento.

| Corte | Inicio validación | Fin exclusivo | N entrenamiento | N validación |
|---|---|---|---|---|
| 1 | 09 enero | 14 enero | pendiente | pendiente |
| 2 | 14 enero | 19 enero | pendiente | pendiente |
| 3 | 19 enero | 25 enero | pendiente | pendiente |
| Prueba | 25 enero | 01 febrero | pendiente | pendiente |

Completar fechas reales de entrenamiento y tamaños desde results/cuts.csv.

## Modelos y selección
Métrica principal predefinida: F1 de clase positiva, equilibra precisión y recall de cierres rápidos; no considera directamente verdaderos negativos, por ello se reporta también balanced accuracy y accuracy. Dummy (clase mayoritaria) referencia sin aprendizaje de características. Logística C=0.1,1,10: eficiente e interpretable, limitada por relaciones lineales en log-odds. Bosque aleatorio: 80 árboles, profundidad 10/20, hojas mínimas 2/10; capta interacciones, mayor costo y riesgo de sobreajuste. Selección por F1 promedio de tres cortes, desempate por orden alfabético; prueba final solo para el ganador.

## Resultados
Pendientes de ejecución real. Incorporar tablas completas de results/validation.csv, ranking.csv, test.csv y confusion.csv. No ajustar modelos usando prueba final.

Matriz: filas reales, columnas predichas, orden 0,1. FP: promete cierre rápido pero no ocurre; FN: anticipa demora aunque se cierra rápido. TN y TP: predicciones correctas de demora y rapidez. Interpretar cifras y concluir después de ejecutar.

## Contribuciones
| Integrante | Aporte verificado | Commit |
|---|---|---|
| Pendiente | Datos y target | Pendiente |
| Pendiente | Validación temporal | Pendiente |
| Pendiente | Modelos | Pendiente |
| Pendiente | Evaluación e informe | Pendiente |

Registrar autores y hashes reales, y declarar asistencia de IA según reglas del curso.
