import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def preprocess_ecg(X, n_components=20):
    # แทนที่ค่า NaN หรือ Inf ด้วย 0
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    # ปรับสเกลข้อมูล
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # ลดมิติข้อมูลสำหรับฝึกสอนโมเดล
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    
    # ลดมิติเหลือ 2 มิติสำหรับวาดกราฟ Scatter Plot
    pca_2d = PCA(n_components=2, random_state=42)
    X_2d = pca_2d.fit_transform(X_scaled)
    
    explained_var = np.sum(pca.explained_variance_ratio_) * 100
    print(f"[INFO] เตรียมข้อมูลเสร็จสิ้น: ลดมิติเหลือ {n_components} features (อธิบายความแปรปรวนได้ {explained_var:.2f}%)")
    
    return X_scaled, X_pca, X_2d

# ส่วนนี้ทำให้สามารถสั่งรัน python preprocess.py ได้โดยตรง
if __name__ == "__main__":
    from load_data import load_ecg_data
    X_raw, _ = load_ecg_data()
    X_scaled, X_pca, X_2d = preprocess_ecg(X_raw, n_components=20)
    print(f"ขนาดข้อมูลหลังลดมิติ (X_pca): {X_pca.shape}")
    print(f"ขนาดข้อมูลสำหรับพล็อตกราฟ (X_2d): {X_2d.shape}")