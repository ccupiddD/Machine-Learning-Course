import pandas as pd
import os

def load_ecg_data(data_dir=".", sample_size=10000):
    normal_path = os.path.join(data_dir, "ptbdb_normal.csv")
    abnormal_path = os.path.join(data_dir, "ptbdb_abnormal.csv")
    
    if not os.path.exists(normal_path) or not os.path.exists(abnormal_path):
        raise FileNotFoundError("ไม่พบไฟล์ ptbdb_normal.csv หรือ ptbdb_abnormal.csv ในโฟลเดอร์หลัก")

    df_normal = pd.read_csv(normal_path, header=None)
    df_abnormal = pd.read_csv(abnormal_path, header=None)
    df = pd.concat([df_normal, df_abnormal], ignore_index=True)
    
    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
        
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].astype(int).values
    
    print(f"[INFO] โหลดข้อมูลสำเร็จ: จำนวน {X.shape[0]} ตัวอย่าง, ความยาวสัญญาณ {X.shape[1]} จุด")
    return X, y

# ส่วนนี้ทำให้สามารถสั่งรัน python load_data.py ได้โดยตรง
if __name__ == "__main__":
    X, y = load_ecg_data()
    print(f"ตัวอย่างข้อมูล X (5 แถวแรก):\n{X[:5, :5]}")
    print(f"ตัวอย่างป้ายกำกับ y (10 ตัวแรก): {y[:10]}")