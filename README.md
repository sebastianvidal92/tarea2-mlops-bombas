# Proyecto MLOps - Bombas Industriales (AFT Elastic Net)

Reimplementacion en Python del modelo de la Tarea 2 (Analisis de Tiempos de Falla)
con un flujo MLOps moderno: Git, ambiente virtual, Docker, MLflow tracking, model
registry, API REST y prediccion batch.

## Estructura

```
proyecto_mlops/
├── data/
│   └── base_bombas_industriales.xlsx
├── src/
│   ├── train.py            # Entrenamiento + tracking en MLflow
│   ├── predict_batch.py    # Prediccion batch desde un CSV
│   └── predict_online.py   # Cliente que consulta la API REST
├── Dockerfile
├── requirements.txt
├── .gitignore
└── README.md
```

## Uso rapido

```bash
# 1. Crear ambiente virtual
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Levantar MLflow (en otra terminal)
mlflow server --host 127.0.0.1 --port 5000

# 3. Entrenar
python src/train.py --alpha 0.05 --l1-ratio 0.5 --register

# 4. Servir el modelo
mlflow models serve -m "models:/aft_bombas_elasticnet/1" -p 5001 --no-conda

# 5. Predecir online
python src/predict_online.py

# 6. Predecir batch
python src/predict_batch.py --input data/nuevos_componentes.csv
```
