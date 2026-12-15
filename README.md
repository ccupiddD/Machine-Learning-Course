# ECG Signal Clustering with K-Means

การบ้านชิ้นนี้เป็นการทดลองนำอัลกอริทึม **K-Means Clustering** (Unsupervised Learning) มาใช้จัดกลุ่มข้อมูลสัญญาณคลื่นไฟฟ้าหัวใจ (Electrocardiogram: ECG) เพื่อดูว่าโมเดลสามารถแยกแยะพฤติกรรมหรือรูปร่างของคลื่นสัญญาณที่แตกต่างกันได้เองหรือไม่ โดยไม่ใช้เฉลย (Labels) ในขั้นตอนการฝึกสอน

---

## ขั้นตอนการทำงาน (Workflow)

```mermaid
flowchart TD
    A([Start]) --> B[/โหลดข้อมูล ECG<br>ptbdb_normal.csv & ptbdb_abnormal.csv/]
    B --> C[เตรียมข้อมูล Preprocessing<br>• แทนที่ค่าว่าง NaN/Inf ด้วย 0<br>• ปรับสเกล StandardScaler<br>• ลดมิติจาก 187 เหลือ 20 Features ด้วย PCA]
    C --> D[หาค่า K ที่เหมาะสม<br>เช็ก Elbow Method & Silhouette Score]
    D --> E[รัน K-Means Clustering<br>สุ่มจุดเริ่มต้น K-Means++ และจัดกลุ่ม]
    E --> F{จุดศูนย์กลาง<br>นิ่งหรือยัง?}
    F -- ยังไม่นิ่ง --> E
    F -- นิ่งแล้ว --> G[ประเมินผล Evaluation<br>• Silhouette, Davies-Bouldin, Calinski-Harabasz<br>• เทียบกับคลาสจริง ARI & NMI]
    G --> H[สร้างกราฟและบันทึกผลลัพธ์<br>ลงโฟลเดอร์ figures/ และ results/]
    H --> I([End])
```

---

## อธิบายกระบวนการทำงานแต่ละส่วน

1. **ข้อมูลนำเข้า (Input Data) — `load_data.py`**
   ใช้ชุดข้อมูล PTB Diagnostic ECG Database (`ptbdb_normal.csv` และ `ptbdb_abnormal.csv`) โดย 1 แถวคือสัญญาณคลื่นหัวใจ 1 รอบการเต้น ความยาว 187 จุดเวลา แบ่งเป็นกลุ่มปกติ (`Normal`) และกลุ่มผิดปกติ (`Abnormal`)
2. **การเตรียมข้อมูล (Preprocessing) — `preprocess.py`**
   * เคลียร์ค่าผิดปกติ (`NaN` หรือ `Inf`) ให้เป็น `0`
   * ปรับสเกลข้อมูลด้วย `StandardScaler` เพื่อให้ทุกช่วงเวลาของคลื่นมีน้ำหนักเท่ากัน
   * ใช้ **PCA** ลดมิติข้อมูลจาก 187 จุด เหลือ 20 องค์ประกอบหลัก เพื่อตัดสัญญาณรบกวน (Noise) ออกและช่วยให้โมเดลคำนวณระยะห่างได้เร็วขึ้น
3. **การหาค่า K และกระบวนการเรียนรู้ — `tune_kmean.py` & `k_mean.py`**
   * ทดลองรัน K-Means ตั้งแต่ $K=2$ ถึง $K=8$ เพื่อดูแนวโน้มการลดลงของค่า Inertia (Elbow Method) ควบคู่กับค่า Silhouette Score
   * เลือกใช้ $K=2$ ตามกลุ่มข้อมูลหลัก และกำหนดจุดเริ่มต้นแบบ `k-means++` เพื่อลดโอกาสติด Local Optima จากนั้นคำนวณระยะห่างแบบยุคลิดและอัปเดตจุดศูนย์กลางซ้ำจนกลุ่มข้อมูลเสถียร
4. **การประเมินผล (Evaluation) — `evaluation.py`**
   * **วัดคุณภาพกลุ่มโดยไม่ใช้เฉลย:** ดูความแน่นแฟ้นภายในกลุ่มและระยะห่างระหว่างกลุ่มจาก *Silhouette Score*, *Davies-Bouldin Index* และ *Calinski-Harabasz Index*
   * **เทียบกับคลาสทางการแพทย์:** นำผลจัดกลุ่มมาเทียบกับป้ายกำกับจริงด้วย *Adjusted Rand Index (ARI)* และ *Normalized Mutual Information (NMI)*

---

## ผลการทดลองและกราฟที่ได้ (Results)

### 1. การหาจำนวนกลุ่มที่เหมาะสม (Elbow & Silhouette Score)
กราฟเปรียบเทียบค่า Inertia และ Silhouette Score ในแต่ละค่า $K$ เพื่อดูจุดที่โมเดลแบ่งกลุ่มได้สมดุลที่สุด

<p align="center">
  <img src="figures/tuning_plot.png" alt="Elbow and Silhouette Plot" width="80%">
</p>

### 2. การกระจายตัวของกลุ่มข้อมูลใน 2 มิติ (PCA 2D Projection)
ภาพจำลองการแบ่งกลุ่มสัญญาณเมื่อลดมิติลงเหลือ 2 แกนหลัก ทำให้เห็นขอบเขตและการเกาะกลุ่มของข้อมูลทั้ง 2 กลุ่ม

<p align="center">
  <img src="figures/pca_clusters.png" alt="PCA Clusters" width="75%">
</p>

### 3. รูปแบบคลื่นสัญญาณเฉลี่ยของแต่ละกลุ่ม (Average ECG Waveforms)
กราฟเปรียบเทียบหน้าตาของคลื่นไฟฟ้าหัวใจเฉลี่ย (เส้นทึบ) และช่วงการกระจายตัว (แถบสีฟ้า) ในแต่ละ Cluster ซึ่งช่วยให้เห็นความต่างของยอดคลื่น R-Peak และช่วงคลื่น T-Wave ได้ชัดเจน

<p align="center">
  <img src="figures/ecg_cluster_waveforms.png" alt="ECG Waveforms" width="80%">
</p>

---

## สรุปผลการทดลอง (Conclusion)

* **พฤติกรรมคลื่นที่แยกได้:** โมเดล K-Means สามารถแยกกลุ่มสัญญาณที่มีรูปทรงคลื่น (Waveform Morphology) ต่างกันได้ชัดเจนระดับหนึ่ง โดยกลุ่มหนึ่งจะมียอด R-Peak แหลมและสม่ำเสมอคล้ายคลื่นหัวใจปกติ ส่วนอีกกลุ่มจะมีความแปรปรวนของฐานคลื่นและจังหวะที่ต่างออกไป
* **ข้อสังเกตจากข้อมูล:** การลดมิติด้วย PCA เหลือ 20 Features ช่วยลดความซับซ้อนได้ดี แต่เนื่องจากข้อมูลคลื่นหัวใจจริงมีความทับซ้อนกันในบางช่วง การทำ Clustering แบบไม่มีเฉลยจึงเหมาะสำหรับใช้คัดกรองรูปแบบเบื้องต้นมากกว่าการวินิจฉัยแบบฟันธง
* **ไฟล์ผลลัพธ์เพิ่มเติม:** ค่าตัวเลขสรุปทั้งหมดและตารางเทียบสัดส่วนแต่ละ Cluster ถูกบันทึกไว้ในโฟลเดอร์ `results/` (`evaluation_summary.csv` และ `cluster_distribution.csv`)

---

## โครงสร้างไฟล์ในงานนี้

```text
ML-2-clustering/
├── ptbdb_normal.csv         # ข้อมูลคลื่นหัวใจปกติ
├── ptbdb_abnormal.csv       # ข้อมูลคลื่นหัวใจผิดปกติ
├── figures/                 # เก็บไฟล์กราฟผลลัพธ์ (.png)
├── results/                 # เก็บไฟล์ตารางประเมินผล (.csv)
├── load_data.py             # โหลดและรวมไฟล์ข้อมูล
├── preprocess.py            # เตรียมข้อมูลและลดมิติ PCA
├── tune_kmean.py            # ทดลองหาค่า K
├── k_mean.py                # สร้างและเทรนโมเดล K-Means
├── evaluation.py            # คำนวณค่าประเมินผล
├── plot_result.py           # พล็อตกราฟผลลัพธ์
├── k_cluster_run.py         # ไฟล์หลักสำหรับรันทุกขั้นตอน
├── requirements.txt         # รายการไลบรารีที่ใช้
└── README.md                # เอกสารสรุปการบ้าน
```

---

## วิธีติดตั้งและรันโค้ด (How to Run)

1. วางไฟล์ `ptbdb_normal.csv` และ `ptbdb_abnormal.csv` ไว้ในโฟลเดอร์หลักของงาน
2. ติดตั้งไลบรารีที่จำเป็น:
   ```bash
   pip install -r requirements.txt
   ```
3. รันไฟล์หลักเพื่อประมวลผลทั้งหมดรวดเดียว:
   ```bash
   python k_cluster_run.py
   ```
   *(หรือสามารถรันแยกทีละไฟล์ เช่น `python load_data.py`, `python preprocess.py` เพื่อเช็กผลลัพธ์ทีละขั้นตอนได้เช่นกัน)*
