from load_data import load_image_paths
from plot_data import plot_exploratory_data
from preprocess import prepare_data
from build_cnn import train_base_model
from fine_tune import fine_tune_model
from model_test import evaluate_model

if __name__ == "__main__":
    datasets = {
        "Mango": "data/mango",
        "PlantVillage": "data/plantvillage/PlantVillage",
    }
    load_image_paths(datasets)
    plot_exploratory_data()

    train_gen, val_gen, test_gen = prepare_data()
    model, base_model = train_base_model(train_gen, val_gen, epochs=4, max_steps=60, max_val_steps=20)
    fine_tune_model(model, base_model, train_gen, val_gen, epochs=3, max_steps=60, max_val_steps=20)
    evaluate_model(test_gen, max_steps=30)
    print("[SUCCESS] เสร็จสิ้นกระบวนการทั้งหมด!")