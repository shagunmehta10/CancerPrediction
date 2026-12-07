"""Retrain the model and print its held-out metrics:  python train_model.py"""
import json
import ml

bundle = ml.train()
print(json.dumps(bundle["metrics"], indent=2))
print("Saved to", ml.MODEL_PATH)
