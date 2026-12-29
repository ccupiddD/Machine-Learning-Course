import os
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models, optimizers

def train_base_model(train_gen, val_gen, epochs=4, max_steps=60, max_val_steps=20):
    os.makedirs("model", exist_ok=True)
    os.makedirs("result_plot", exist_ok=True)
    os.makedirs("result_csv", exist_ok=True)

    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        alpha=0.5,
        input_shape=(128, 128, 3),
    )
    base_model.trainable = False

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.25),
        layers.Dense(64, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    steps_per_epoch = min(len(train_gen), max_steps) if max_steps else len(train_gen)
    validation_steps = min(len(val_gen), max_val_steps) if max_val_steps else len(val_gen)

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        validation_steps=validation_steps,
    )

    model.save("model/base_mobilenetv2.keras")
    pd.DataFrame(history.history).to_csv("result_csv/base_train_history.csv", index=False)

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Train Acc")
    plt.plot(history.history["val_accuracy"], label="Val Acc")
    plt.title("Base Model Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Val Loss")
    plt.title("Base Model Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig("result_plot/training_history.png", dpi=150)
    plt.close()

    return model, base_model