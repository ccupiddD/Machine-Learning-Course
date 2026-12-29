import os
import pandas as pd

SELECTED_LABELS = {
    "Mango_Anthracnose",
    "PlantVillage_Tomato___Late_blight",
}

def _print_banner(title):
    line = "=" * 64
    print(f"\n{line}\n  {title}\n{line}")

def print_distribution(df, title="DATASET DISTRIBUTION"):
    _print_banner(title)
    if df.empty:
        print("  [EMPTY] No images found.")
        return

    total = len(df)
    print(f"  Total Images : {total}")
    print(f"  Total Classes: {df['label'].nunique()}\n")

    by_source = df.groupby("source").size().reset_index(name="count")
    by_source["share_%"] = (by_source["count"] / total * 100).round(2)
    print("  [By Source]")
    print(by_source.to_string(index=False))

    by_label = (
        df.groupby(["source", "label"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    by_label["share_%"] = (by_label["count"] / total * 100).round(2)
    print("\n  [By Class]")
    print(by_label.to_string(index=False))

def load_image_paths(base_dirs, output_csv="result_csv/dataset_summary.csv", selected_labels=SELECTED_LABELS):
    _print_banner("SECTION 1: LOAD DATA")
    os.makedirs("result_csv", exist_ok=True)
    data = []
    valid_ext = (".jpg", ".jpeg", ".png")

    for source_name, dir_path in base_dirs.items():
        if not os.path.exists(dir_path):
            print(f"  [WARNING] Missing folder: {dir_path} (skipping)")
            continue
        source_count = 0
        for root, _, files in os.walk(dir_path):
            for file in files:
                if file.lower().endswith(valid_ext):
                    file_path = os.path.join(root, file)
                    class_name = os.path.basename(root)
                    full_label = f"{source_name}_{class_name}"
                    if selected_labels and full_label not in selected_labels:
                        continue
                    data.append({
                        "filepath": file_path,
                        "source": source_name,
                        "raw_class": class_name,
                        "label": full_label,
                    })
                    source_count += 1
        print(f"  [LOADED] {source_name}: {source_count} matching images")

    df = pd.DataFrame(data)
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print_distribution(df, title="SECTION 1 SUMMARY: FILTERED DATASET")
    print(f"\n  [SAVED] {output_csv}")
    return df

if __name__ == "__main__":
    datasets = {
        "Mango": "data/mango",
        "PlantVillage": "data/plantvillage/PlantVillage",
    }
    load_image_paths(datasets)