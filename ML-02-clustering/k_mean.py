from sklearn.cluster import KMeans

def train_kmeans_model(X_pca, n_clusters=2):
    print(f"[INFO] กำลังฝึกสอนโมเดล K-Means ด้วยจำนวนกลุ่ม K = {n_clusters}...")
    model = KMeans(
        n_clusters=n_clusters,
        init='k-means++',
        max_iter=300,
        n_init=10,
        random_state=42
    )
    cluster_labels = model.fit_predict(X_pca)
    centroids = model.cluster_centers_
    
    print("[INFO] การจัดกลุ่มเสร็จสมบูรณ์")
    return model, cluster_labels, centroids

if __name__ == "__main__":
    from load_data import load_ecg_data
    from preprocess import preprocess_ecg
    X_raw, _ = load_ecg_data()
    _, X_pca, _ = preprocess_ecg(X_raw)
    _, labels, _ = train_kmeans_model(X_pca, n_clusters=2)
    print(f"ตัวอย่างผลการจัดกลุ่ม (20 ตัวแรก): {labels[:20]}")