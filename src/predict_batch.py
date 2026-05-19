"""
Prediccion BATCH usando un modelo registrado en MLflow.

Lee un CSV o Excel con datos nuevos, predice el log(tiempo) esperado,
lo transforma a tiempo en horas y guarda el resultado.

Uso:
    python src/predict_batch.py \
        --input data/nuevos_componentes.csv \
        --output data/predicciones.csv \
        --model-uri "models:/aft_bombas_elasticnet/1"
"""
import argparse

import mlflow
import numpy as np
import pandas as pd


def main(args):
    # 1) Cargar modelo desde el Model Registry de MLflow
    mlflow.set_tracking_uri(args.tracking_uri)
    print(f"Cargando modelo: {args.model_uri}")
    modelo = mlflow.pyfunc.load_model(args.model_uri)

    # 2) Cargar datos de entrada
    if args.input.endswith(".xlsx"):
        df = pd.read_excel(args.input)
    else:
        df = pd.read_csv(args.input)

    # 3) Quitar columnas tiempo_horas / falla si vienen en el archivo
    cols_quitar = [c for c in ("tiempo_horas", "falla") if c in df.columns]
    X = df.drop(columns=cols_quitar)

    # 4) Predecir
    log_tiempo_pred = modelo.predict(X)
    tiempo_pred = np.exp(log_tiempo_pred)

    # 5) Guardar resultado
    resultado = df.copy()
    resultado["log_tiempo_pred"] = log_tiempo_pred
    resultado["tiempo_horas_pred"] = tiempo_pred
    resultado.to_csv(args.output, index=False)

    print(f"\nSe procesaron {len(resultado)} filas")
    print(f"Archivo de salida: {args.output}")
    print("\nPrimeras predicciones:")
    print(resultado[["tiempo_horas_pred"]].head(10).round(1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="data/predicciones.csv")
    parser.add_argument(
        "--model-uri",
        default="models:/aft_bombas_elasticnet/1",
        help="URI del modelo (ej: models:/<nombre>/<version>)",
    )
    parser.add_argument(
        "--tracking-uri", default="http://127.0.0.1:5000"
    )
    args = parser.parse_args()
    main(args)
