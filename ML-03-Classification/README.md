# 🌿 Plant & Mango Leaf Disease Classification

โปรเจกต์ Machine Learning / Deep Learning สำหรับจำแนกและตรวจจับโรคพืชจากภาพถ่ายใบไม้ โดยผสานชุดข้อมูลจาก **2 แหล่งข้อมูลบน Kaggle** เพื่อสร้างโมเดล **Transfer Learning (MobileNetV2)** ที่สามารถทำงานได้อย่างรวดเร็วและแม่นยำ

---

## 📌 แหล่งที่มาของข้อมูล (Datasets)

1. **[Mango Leaf Disease Dataset](https://www.kaggle.com/datasets/warcoder/mango-leaf-disease-dataset)**  
   รวบรวมภาพใบมะม่วงที่เป็นโรคและใบปกติ (เช่น Anthracnose, Bacterial Canker, Cutting Weevil, Die Back, Gall Midge, Healthy, Powdery Mildew, Sooty Mould)
2. **[PlantVillage Dataset (`plantdisease`)](https://www.kaggle.com/datasets/emmarex/plantdisease)**  
   ชุดข้อมูลโรคพืชมาตรฐานที่ครอบคลุมพืชหลากหลายชนิด เช่น มะเขือเทศ (Tomato), มันฝรั่ง (Potato), และพริกหยวก (Pepper bell)

---

## 📁 โครงสร้างไฟล์ในโปรเจกต์

| ไฟล์ / โฟลเดอร์ | หน้าที่การทำงาน |
| :--- | :--- |
| `load_data.py` | สแกนและรวมพาธรูปภาพจากทั้ง 2 Dataset แล้วส่งออกเป็นไฟล์ตาราง `result_csv/dataset_summary.csv` |
| `plot_data.py` | วิเคราะห์ข้อมูลเบื้องต้น (EDA) สร้างกราฟการกระจายคลาสและตัวอย่างรูปภาพ |
| `preprocess.py` | แบ่งข้อมูลเป็น **Train (70%) / Val (15%) / Test (15%)** และทำ Data Augmentation |
| `build_cnn.py` | สร้างและเทรนโมเดล **MobileNetV2** รอบแรก (Feature Extraction) |
| `fine_tune.py` | ปลดล็อกเลเยอร์ชั้นบนสุด 30 เลเยอร์ เพื่อปรับจูน (Fine-tuning) เพิ่มความแม่นยำ |
| `model_test.py` | ประเมินผลลัพธ์บนชุดข้อมูลทดสอบ (Test Set) และบันทึก Confusion Matrix / Classification Report |
| `run_proj.py` | สคริปต์หลักสำหรับสั่งรันทุกขั้นตอนต่อเนื่องกันในคำสั่งเดียว |
| `model/` | โฟลเดอร์สำหรับเก็บไฟล์โมเดลที่เทรนเสร็จแล้ว (`.keras`) |
| `result_csv/` | โฟลเดอร์เก็บไฟล์ตารางสรุปผลและประวัติการเทรน (`.csv`) |
| `result_plot/` | โฟลเดอร์เก็บกราฟและรูปภาพผลลัพธ์ทั้งหมด (`.png`) |

---

## 🚀 วิธีการติดตั้งและใช้งาน

1. **ติดตั้งไลบรารีที่จำเป็น:**
   ```bash
   pip install -r requirements.txt
   ```
2. **จัดวางไฟล์ข้อมูล:**
   ดาวน์โหลดและแตกไฟล์จาก Kaggle ทั้ง 2 ลิงก์ นำมาวางในโฟลเดอร์:
   * `data/mango/` (สำหรับ Mango Leaf Disease)
   * `data/plantvillage/PlantVillage/` (สำหรับ PlantVillage)
3. **สั่งรันโปรเจกต์ทั้งหมด:**
   ```bash
   python run_proj.py
   ```

> **โหมดทดลองแบบเร็ว:** สคริปต์จะฝึกด้วย 1 batch (20 ภาพ) และตรวจสอบ validation 1 batch (20 ภาพ) ต่อ epoch เพื่อให้ทดลองรันได้เร็วขึ้น แต่ผลความแม่นยำจะยังไม่น่าเชื่อถือสำหรับการใช้งานจริง หากต้องการฝึกเต็มชุด ให้เพิ่ม `steps_per_epoch` และ `validation_steps` ใน `build_cnn.py` และ `fine_tune.py` หรือลบพารามิเตอร์ทั้งสองออกเพื่อให้ Keras ใช้ข้อมูลครบทุก batch

---

## 📊 ผลลัพธ์และการแสดงผล (Results & Visualizations)

### 1. การกระจายข้อมูลและตัวอย่างรูปภาพ (EDA)
กราฟด้านล่างแสดงจำนวนรูปภาพในแต่ละคลาส (20 อันดับแรก) และตัวอย่างภาพถ่ายใบพืชที่ใช้ในการฝึกสอนโมเดล

![Class Distribution](result_plot/class_distribution.png)

![Sample Images](result_plot/sample_images.png)

---

### 2. กราฟการฝึกสอนโมเดล (Training History)
เปรียบเทียบค่า **Accuracy** และ **Loss** ระหว่างชุดข้อมูล Train และ Validation ในรอบ Feature Extraction

![Training History](result_plot/training_history.png)

---

### 3. กราฟหลังการปรับจูนโมเดล (Fine-Tuning History)
ผลลัพธ์หลังจากปลดล็อกเลเยอร์ 30 ชั้นสุดท้ายของ MobileNetV2 และเทรนต่อด้วย Learning Rate ขนาดเล็ก (`1e-5`)

![Fine-tune History](result_plot/finetune_history.png)

---

### 4. การประเมินผลบนชุดข้อมูลทดสอบ (Confusion Matrix)
ตารางเปรียบเทียบค่าที่โมเดลทำนายได้ (Predicted Label) กับค่าความจริง (True Label) บน Test Set

![Confusion Matrix](result_plot/confusion_matrix.png)

---

## 📝 สรุปผลการทดลอง (Summary)
* **ไฟล์รายงานเชิงตัวเลข:** สามารถดูค่า Precision, Recall และ F1-Score แยกตามแต่ละโรคได้จากไฟล์ `result_csv/classification_report.csv`
* **โมเดลที่พร้อมนำไปใช้งาน:** บันทึกไว้ที่ `model/finetuned_mobilenetv2.keras` ซึ่งสามารถนำไปต่อยอดพัฒนาเป็น Web App หรือ Mobile App สำหรับเกษตรกรถ่ายรูปใบพืชเพื่อวินิจฉัยโรคเบื้องต้นได้ทันที