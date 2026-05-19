"""
Cliente de ejemplo para consultar la API REST del modelo servido por MLflow.

Asume que ya se levanto el servidor con:
    mlflow models serve -m "models:/aft_bombas_elasticnet/1" -p 5001 --no-conda

Uso:
    python src/predict_online.py
"""
import json

import numpy as np
import requests

# Ejemplo: el "nuevo componente" del informe (parte 5.2 de la Tarea 2)
nuevo_componente = {
    "sello_reforzado": 1,
    "mantencion_programada": 1,
    "temperatura_aceite_c": 72,
    "sobrecarga_frecuente": 0,
    "vibracion_mm": 4.8,
    "caudal_m3h": 118,
    "lubricante_reciente": 1,
    "antiguedad_anos": 3,
    "eje_desalineado": 0,
    "humedad_ambiente": 58,
    "arranques_diarios": 4,
    "operador_nuevo": 0,
    "particulas_abrasivas": 0,
}

# MLflow espera el payload en formato "dataframe_split" o "dataframe_records"
payload = {"dataframe_records": [nuevo_componente]}

url = "http://127.0.0.1:5001/invocations"
headers = {"Content-Type": "application/json"}

print("Enviando request a:", url)
print("Payload:", json.dumps(payload, indent=2))

resp = requests.post(url, headers=headers, data=json.dumps(payload))

print(f"\nStatus code: {resp.status_code}")
print(f"Respuesta cruda: {resp.text}")

if resp.status_code == 200:
    pred = resp.json()
    # MLflow devuelve {"predictions": [valor]}
    log_tiempo = pred["predictions"][0]
    tiempo_horas = float(np.exp(log_tiempo))
    print(f"\n--- Resultado ---")
    print(f"  log(tiempo) predicho : {log_tiempo:.4f}")
    print(f"  tiempo esperado      : {tiempo_horas:.1f} horas")
