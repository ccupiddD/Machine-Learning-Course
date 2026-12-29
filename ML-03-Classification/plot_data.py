import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

def plot_exploratory_data(csv_path="result_csv/dataset_summary.csv"):
    os.makedirs("result_plot", exist_ok=True)
    df = pd.read_csv(csv_path)

    # 1. กราฟแท่งแสดงจำนวนรูปภาพในแต่ละคลาส (Top 20)
    plt.figure(figsize=(12, 8))
    class_counts = df['label'].value_counts().head(20)
    sns.barplot(x=class_counts.values, y=class_counts.index, palette="viridis")
    plt.title("Top 20 Class Distribution (Mango & PlantVillage)")
    plt.xlabel("Number of Images")
    plt.ylabel("Disease Class")
    plt.tight_layout()
    plt.savefig("result_plot/class_distribution.png", dpi=150)
    plt.close()

    # 2. แสดงตัวอย่างรูปภาพ 9 ภาพแบบสุ่ม
    sample_df = df.sample(n=min(9, len(df)), random_state=42)
    plt.figure(figsize=(10, 10))
    for i, (_, row) in enumerate(sample_df.iterrows()):
        plt.subplot(3, 3, i + 1)
        img = Image.open(row['filepath'])
        plt.imshow(img)
        plt.title(row['label'], fontsize=9)
        plt.axis("off")
    plt.tight_layout()
    plt.savefig("result_plot/sample_images.png", dpi=150)
    plt.close()

    print("[INFO] บันทึกกราฟสำรวจข้อมูลไว้ที่ result_plot/ เรียบร้อยแล้ว")

if __name__ == "__main__":
    plot_exploratory_data()