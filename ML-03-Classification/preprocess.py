import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_SIZE = (128, 128)
BATCH_SIZE = 64
CLASS_NAMES = [
    "Mango_Anthracnose",
    "PlantVillage_Tomato___Late_blight",
]

def prepare_data(csv_path="result_csv/dataset_summary.csv", max_per_class=None):
    df = pd.read_csv(csv_path)
    df = df[df["label"].isin(CLASS_NAMES)].copy()

    if max_per_class is not None:
        df = (
            df.groupby("label", group_keys=False)
            .apply(lambda g: g.sample(n=min(len(g), max_per_class), random_state=42))
            .reset_index(drop=True)
        )

    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=42
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=42
    )

    train_df.to_csv("result_csv/train_split.csv", index=False)
    val_df.to_csv("result_csv/val_split.csv", index=False)
    test_df.to_csv("result_csv/test_split.csv", index=False)

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        horizontal_flip=True,
        zoom_range=0.1,
    )
    eval_datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    common_kwargs = dict(
        x_col="filepath",
        y_col="label",
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        classes=CLASS_NAMES,
        class_mode="binary",
    )

    train_gen = train_datagen.flow_from_dataframe(train_df, shuffle=True, **common_kwargs)
    val_gen = eval_datagen.flow_from_dataframe(val_df, shuffle=False, **common_kwargs)
    test_gen = eval_datagen.flow_from_dataframe(test_df, shuffle=False, **common_kwargs)

    print(f"[INFO] แบ่งข้อมูลสำเร็จ: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
    return train_gen, val_gen, test_gen

if __name__ == "__main__":
    prepare_data()