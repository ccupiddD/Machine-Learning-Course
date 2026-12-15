from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score
)
import pandas as pd
import os

def evaluate_clustering(X_pca, y_true, cluster_labels, results_dir="results"):
    os.makedirs(results_dir, exist_ok=True)
    
    sil = silhouette_score(X_pca, cluster_labels)
    dbi = davies_bouldin_score(X_pca, cluster_labels)
    chi = calinski_harabasz_score(X_pca, cluster_labels)
    ari = adjusted_rand_score(y_true, cluster_labels)
    nmi = normalized_mutual_info_score(y_true, cluster_labels)
    
    metrics = {
        "Metric": [
            "Silhouette Score (ยิ่งใกล้ 1 ยิ่งดี)",
            "Davies-Bouldin Index (ยิ่งใกล้ 0 ยิ่งดี)",
            "Calinski-Harabasz Index (ยิ่งสูงยิ่งดี)",
            "Adjusted Rand Index (ARI)",
            "Normalized Mutual Information (NMI)"
        ],
        "Score": [round(sil, 4), round(dbi, 4), round(chi, 2), round(ari, 4), round(nmi, 4)]
    }
    
    df_metrics = pd.DataFrame(metrics)
    df_metrics.to_csv(os.path.join(results_dir, "evaluation_summary.csv"), index=False)
    
    class_names = {0: 'Normal (0)', 1: 'Abnormal (1)'}
    y_named = [class_names.get(val, str(val)) for val in y_true]
    
    crosstab = pd.crosstab(
        pd.Series(cluster_labels, name="Cluster"),
        pd.Series(y_named, name="Actual_ECG_Class")
    )
    crosstab.to_csv(os.path.join(results_dir, "cluster_distribution.csv"))
    
    print("\n--- ผลการประเมินการจัดกลุ่ม ---")
    print(df_metrics.to_string(index=False))
    print("\n--- การกระจายตัวของประเภทคลื่นหัวใจในแต่ละกลุ่ม ---")
    print(crosstab)
    
    return df_metrics, crosstab

if __name__ == "__main__":
    from load_data import load_ecg_data
    from preprocess import preprocess_ecg
    from k_mean import train_kmeans_model
    X_raw, y_true = load_ecg_data()
    _, X_pca, _ = preprocess_ecg(X_raw)
    _, labels, _ = train_kmeans_model(X_pca, n_clusters=2)
    evaluate_clustering(X_pca, y_true, labels)