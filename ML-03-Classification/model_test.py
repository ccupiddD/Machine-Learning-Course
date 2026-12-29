import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model
from preprocess import CLASS_NAMES

def evaluate_model(test_gen, model_path="model/finetuned_mobilenetv2.keras", max_steps=30):
    model = load_model(model_path)
    steps = min(len(test_gen), max_steps) if max_steps else len(test_gen)

    loss, acc = model.evaluate(test_gen, steps=steps, verbose=1)
    print(f"[RESULT] Test Accuracy: {acc * 100:.2f}% | Test Loss: {loss:.4f}")

    preds = model.predict(test_gen, steps=steps, verbose=1)
    y_pred = (preds.ravel() >= 0.5).astype(int)

    samples_used = min(len(test_gen.classes), steps * test_gen.batch_size)
    y_true = np.asarray(test_gen.classes[:samples_used])

    report = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, labels=[0, 1], output_dict=True, zero_division=0
    )
    pd.DataFrame(report).transpose().to_csv("result_csv/classification_report.csv")

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title(f"Confusion Matrix (Acc: {acc * 100:.2f}%)")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig("result_plot/confusion_matrix.png", dpi=150)
    plt.close()

    print("[INFO] บันทึก classification_report.csv และ confusion_matrix.png เรียบร้อยแล้ว")