from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import pandas as pd
import os

def tune_kmeans(X_pca, k_range=range(2, 9), results_dir="results"):
    os.makedirs(results_dir, exist_ok=True)
    tuning_results = []
    
    print("[INFO] กำลังค้นหาค่า K ที่เหมาะสม...")
    for k in k_range:
        kmeans = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
        labels = kmeans.fit_predict(X_pca)
        
        inertia = kmeans.inertia_
        sil_score = silhouette_score(X_pca, labels, sample_size=3000, random_state=42)
        
        tuning_results.append({
            "K": k,
            "Inertia": inertia,
            "Silhouette_Score": sil_score
        })
        print(f"   K={k} | Inertia: {inertia:.2f} | Silhouette Score: {sil_score:.4f}")
        
    df_tuning = pd.DataFrame(tuning_results)
    df_tuning.to_csv(os.path.join(results_dir, "tuning_metrics.csv"), index=False)
    return df_tuning

if __name__ == "__main__":
    from load_data import load_ecg_data
    from preprocess import preprocess_ecg
    X_raw, _ = load_ecg_data()
    _, X_pca, _ = preprocess_ecg(X_raw)
    tune_kmeans(X_pca)