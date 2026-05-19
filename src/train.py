"""
Entrenamiento de un modelo AFT Elastic Net para predecir el tiempo
hasta la falla de bombas centrifugas industriales.

Reimplementacion en Python del modelo desarrollado originalmente en R
(Tarea 2 - Analisis de Tiempos de Falla).

Uso:
    python src/train.py --l1-ratio 0.5 --alpha 0.05
"""
import argparse
import os
import warnings

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


def cargar_datos(path_excel: str) -> pd.DataFrame:
    """Carga la base de bombas industriales."""
    df = pd.read_excel(path_excel)
    return df


def c_index(tiempo, evento, score_riesgo):
    """
    Calcula el C-index (concordancia de Harrell).
    score_riesgo: mayor valor = mayor riesgo = menor tiempo esperado.
    """
    n = len(tiempo)
    pares_concordantes = 0
    pares_validos = 0
    for i in range(n):
        for j in range(i + 1, n):
            # Necesitamos que al menos uno haya fallado y el otro tenga
            # un tiempo mayor o tambien haya fallado.
            if tiempo[i] < tiempo[j] and evento[i] == 1:
                pares_validos += 1
                if score_riesgo[i] > score_riesgo[j]:
                    pares_concordantes += 1
                elif score_riesgo[i] == score_riesgo[j]:
                    pares_concordantes += 0.5
            elif tiempo[j] < tiempo[i] and evento[j] == 1:
                pares_validos += 1
                if score_riesgo[j] > score_riesgo[i]:
                    pares_concordantes += 1
                elif score_riesgo[i] == score_riesgo[j]:
                    pares_concordantes += 0.5
    if pares_validos == 0:
        return 0.5
    return pares_concordantes / pares_validos


def main(args):
    # ------------------------------------------------------------------
    # 1) Cargar datos
    # ------------------------------------------------------------------
    df = cargar_datos(args.data_path)
    print(f"Base cargada: {df.shape[0]} filas, {df.shape[1]} columnas")

    # Variables: todas menos tiempo_horas y falla
    covariables = [c for c in df.columns if c not in ("tiempo_horas", "falla")]
    X = df[covariables].copy()
    y_tiempo = df["tiempo_horas"].values
    y_evento = df["falla"].values

    # Para un modelo AFT, la variable respuesta es log(tiempo).
    # Usamos solo las observaciones NO censuradas para entrenar
    # (esta es una aproximacion simple; el penAFT en R hace algo mas
    # sofisticado, pero esto es suficiente para fines de la tarea).
    log_y = np.log(y_tiempo)

    # ------------------------------------------------------------------
    # 2) Particion train / test (70 / 30) estratificada por falla
    # ------------------------------------------------------------------
    X_train, X_test, y_train, y_test, ev_train, ev_test, t_train, t_test = (
        train_test_split(
            X,
            log_y,
            y_evento,
            y_tiempo,
            test_size=0.3,
            stratify=y_evento,
            random_state=2026,
        )
    )

    # ------------------------------------------------------------------
    # 3) Definir pipeline: StandardScaler + ElasticNet
    # ------------------------------------------------------------------
    # ElasticNet en sklearn:
    #   - alpha: fuerza total de la regularizacion (similar a lambda en R)
    #   - l1_ratio: 1 = LASSO puro, 0 = Ridge puro, 0.5 = Elastic Net
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "modelo",
                ElasticNet(
                    alpha=args.alpha,
                    l1_ratio=args.l1_ratio,
                    max_iter=10000,
                    random_state=2026,
                ),
            ),
        ]
    )

    # ------------------------------------------------------------------
    # 4) Configurar MLflow
    # ------------------------------------------------------------------
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment_name)

    with mlflow.start_run(run_name=args.run_name) as run:
        # Loggear parametros
        mlflow.log_param("alpha", args.alpha)
        mlflow.log_param("l1_ratio", args.l1_ratio)
        mlflow.log_param("test_size", 0.3)
        mlflow.log_param("random_state", 2026)
        mlflow.log_param("n_covariables", len(covariables))
        mlflow.log_param("modelo", "AFT_ElasticNet")

        # Solo entrenamos con observaciones no censuradas
        mask_train = ev_train == 1
        pipeline.fit(X_train[mask_train], y_train[mask_train])

        # Predicciones (log-tiempo)
        pred_train = pipeline.predict(X_train)
        pred_test = pipeline.predict(X_test)

        # Metricas: RMSE en log-tiempo sobre las no censuradas
        mask_test = ev_test == 1
        rmse_train = np.sqrt(
            mean_squared_error(y_train[mask_train], pred_train[mask_train])
        )
        rmse_test = np.sqrt(
            mean_squared_error(y_test[mask_test], pred_test[mask_test])
        )

        # C-index: en AFT, score de riesgo = -predictor_lineal
        c_idx_test = c_index(t_test, ev_test, -pred_test)
        c_idx_train = c_index(t_train, ev_train, -pred_train)

        # Loggear metricas
        mlflow.log_metric("rmse_train", rmse_train)
        mlflow.log_metric("rmse_test", rmse_test)
        mlflow.log_metric("c_index_train", c_idx_train)
        mlflow.log_metric("c_index_test", c_idx_test)

        # Numero de coeficientes no nulos (relevante para LASSO/EN)
        coefs = pipeline.named_steps["modelo"].coef_
        n_no_cero = int(np.sum(np.abs(coefs) > 1e-8))
        mlflow.log_metric("n_coef_no_cero", n_no_cero)

        print(f"\n--- Resultados ---")
        print(f"  alpha          = {args.alpha}")
        print(f"  l1_ratio       = {args.l1_ratio}")
        print(f"  RMSE train     = {rmse_train:.4f}")
        print(f"  RMSE test      = {rmse_test:.4f}")
        print(f"  C-index train  = {c_idx_train:.4f}")
        print(f"  C-index test   = {c_idx_test:.4f}")
        print(f"  Coef != 0      = {n_no_cero} / {len(coefs)}")

        # Loggear dataset como artifact (opcional pero pedido en la tarea)
        df.to_csv("/tmp/dataset_bombas.csv", index=False)
        mlflow.log_artifact("/tmp/dataset_bombas.csv", artifact_path="dataset")

        # Loggear modelo con firma para poder servirlo
        from mlflow.models.signature import infer_signature

        signature = infer_signature(X_train, pred_train)
        input_example = X_train.head(2)

        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="modelo",
            signature=signature,
            input_example=input_example,
            registered_model_name=args.registered_model_name
            if args.register
            else None,
        )

        print(f"\nRun guardado con ID: {run.info.run_id}")
        if args.register:
            print(f"Modelo registrado como: {args.registered_model_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-path",
        default="data/base_bombas_industriales.xlsx",
        help="Ruta al archivo Excel con los datos",
    )
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--l1-ratio", type=float, default=0.5)
    parser.add_argument(
        "--tracking-uri",
        default="http://127.0.0.1:5000",
        help="URI del servidor MLflow",
    )
    parser.add_argument(
        "--experiment-name", default="bombas_industriales_aft"
    )
    parser.add_argument("--run-name", default=None)
    parser.add_argument(
        "--registered-model-name", default="aft_bombas_elasticnet"
    )
    parser.add_argument(
        "--register",
        action="store_true",
        help="Si se incluye, registra el modelo en el Model Registry",
    )
    args = parser.parse_args()
    main(args)
