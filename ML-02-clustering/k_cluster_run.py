from load_data import load_ecg_data
from preprocess import preprocess_ecg
from tune_kmean import tune_kmeans
from k_mean import train_kmeans_model
from evaluation import evaluate_clustering
from plot_result import plot_all_results

def main():
    print("=== เริ่มต้นกระบวนการจัดกลุ่มสัญญาณไฟฟ้าหัวใจ (ECG Clustering) ===")
    
    # 1. โหลดข้อมูล
    X_raw, y_true = load_ecg_data(data_dir=".", sample_size=10000)
    
    # 2. เตรียมข้อมูลและลดมิติ
    X_scaled, X_pca, X_2d = preprocess_ecg(X_raw, n_components=20)
    
    # 3. ค้นหาค่า K ที่เหมาะสม (ทดลอง K = 2 ถึง 8)
    df_tuning = tune_kmeans(X_pca, k_range=range(2, 9), results_dir="results")
    
    # 4. ฝึกสอนโมเดล K-Means (กำหนด K=2 ตามกลุ่มข้อมูล Normal / Abnormal)
    OPTIMAL_K = 2
    model, cluster_labels, centroids = train_kmeans_model(X_pca, n_clusters=OPTIMAL_K)
    
    # 5. ประเมินผล
    evaluate_clustering(X_pca, y_true, cluster_labels, results_dir="results")
    
    # 6. สร้างกราฟแสดงผล
    plot_all_results(df_tuning, X_raw, X_2d, cluster_labels, figures_dir="figures")
    
    print("=== เสร็จสิ้นกระบวนการทั้งหมด ===")

if __name__ == "__main__":
    main()