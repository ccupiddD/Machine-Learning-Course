import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras import optimizers

def fine_tune_model(model, base_model, train_gen, val_gen, epochs=3, max_steps=60, max_val_steps=20):
    base_model.trainable = True
    for layer in base_model.layers[:-15]:
        layer.trainable = False

    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-5),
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

    model.save("model/finetuned_mobilenetv2.keras")
    pd.DataFrame(history.history).to_csv("result_csv/finetune_history.csv", index=False)

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Train Acc")
    plt.plot(history.history["val_accuracy"], label="Val Acc")
    plt.title("Fine-tuned Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Val Loss")
    plt.title("Fine-tuned Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig("result_plot/finetune_history.png", dpi=150)
    plt.close()

    return model