# AI Medical v2.0 — Hệ thống Hỗ trợ Sàng lọc & Giải thích Chẩn đoán X-Quang Ngực Đa Kiến Trúc (KHKT 2025)

> **Khuyến cáo y khoa:** Hệ thống AI Medical chỉ đóng vai trò công cụ hỗ trợ sàng lọc, định vị tổn thương và trực quan hóa bằng chứng XAI cho bác sĩ chuyên khoa Chẩn đoán hình ảnh; **không thay thế quyết định y khoa của bác sĩ**.

---

## 1. Mục tiêu & Điểm mới khoa học (Scientific Novelty)

Dự án tập trung giải quyết 4 bài toán thực tế khi đưa AI chẩn đoán X-quang ngực về **tuyến y tế cơ sở chi phí thấp (laptop GPU 4GB VRAM)**:

1. **Hợp nhất lai Transformer + CNN có hiệu chỉnh xác suất (Calibrated Per-Class WBF):**
   - Kết hợp 3 mô hình đa dạng kiến trúc huấn luyện ở `1024×1024` trên VinDr-CXR (9 lớp bệnh lý):
     - `RT-DETR-L` (Transformer end-to-end không NMS — mạnh ở tổn thương lan tỏa/lớn).
     - `YOLOv8m` & `YOLO11m` (CNN đa tỉ lệ — nhạy với tổn thương nhỏ/cục bộ như `Nodule/Mass`, `Pneumothorax`).
   - Áp dụng **Temperature Scaling Calibration** riêng cho từng mô hình trên tập Calibration tách biệt để đưa phân phối xác suất của RT-DETR và YOLO về cùng thang đo, sau đó trộn bằng **Per-Class Weighted Boxes Fusion (WBF)** với trọng số theo AP từng lớp và lọc dương tính giả dựa trên điểm đồng thuận (`1/3`, `2/3`, `3/3`).
2. **XAI Đa tầng & Giải phẫu học chuẩn X-quang + Đo chỉ số Tim-Ngực tự động (CTR):**
   - **Dual-Architecture XAI (On-Demand, 0 backward):** Multi-Scale EigenCAM trên tầng P3/P4/P5 kết hợp Spatial Gating theo từng tổn thương (class-specific) và Bản đồ đồng thuận đa kiến trúc.
   - **TorchXRayVision ChestX-Det PSPNet (14 cấu trúc giải phẫu):** Phân vùng Phổi Trái, Phổi Phải, Tim, Trung thất theo đúng quy ước X-quang (*Radiological Convention*: nửa trái màn hình = Phổi Phải bệnh nhân) và **tự động tính Chỉ số Tim-Ngực (CTR)** đối chiếu ngưỡng `CTR > 0.50`.
   - Kiểm chứng định lượng XAI bằng **Pointing Game Accuracy** và **Energy-Based Pointing Game (EBPG)** so với Ground-Truth Box.
3. **Tối ưu thực chiến cho phần cứng giới hạn (NVIDIA RTX A1000 Laptop 4GB VRAM):**
   - Chiến lược **RAM-Resident + Sequential GPU FP16 Swap** kết hợp hàng đợi đơn luồng (`queue.Queue`) và sinh XAI theo yêu cầu (on-demand), giúp chạy đầy đủ 3 mô hình `1024×1024` + PSPNet + XAI an toàn dưới ngưỡng **3.2 GB VRAM**.
4. **Quy trình lâm sàng khép kín & Human-in-the-Loop:**
   - **Unified Medical Preprocessing & Input QC:** Hỗ trợ DICOM nén (`pylibjpeg`), xử lý đúng `VOI LUT + MONOCHROME1`, CLAHE thống nhất, un-letterbox chính xác về ảnh gốc và đo kích thước thật (`mm` theo `PixelSpacing`).
   - **Interactive Medical Viewer (100% Offline):** Zoom/Pan, Window/Level, Invert âm bản, thước đo `mm`, bật/tắt layer từng mô hình & heatmap XAI.
   - **Multimodal Triage (3 cấp độ):** Kết hợp tổn thương hình ảnh + CTR + Symptom Chips + tuổi bệnh nhân; **So sánh diễn tiến theo thời gian (Longitudinal)**; phản hồi bác sĩ và xuất gói **Active Learning chuẩn YOLO (.zip)**.

---

## 2. Kiến trúc hệ thống

```text
KHKT_2025-main/
├── app.py                     # Entry point Flask (tắt reloader chống nạp trùng VRAM)
├── config.yaml                # Cấu hình trung tâm: phần cứng 4GB, QC, 9 lớp bệnh, Symptom Chips
├── models.py                  # ORM SQLAlchemy: User, Patient, Visit, DiagnosisResult, Finding, DoctorFeedback
├── core/
│   ├── preprocess.py          # Đọc DICOM/PNG/JPG, VOI LUT + MONOCHROME1, CLAHE, un-letterbox, Input QC
│   ├── inference.py           # Engine RTX A1000 4GB (FP16 Sequential Swap + Async GPU Queue)
│   ├── ensemble.py            # Temperature Scaling + Per-Class WBF + Uncertainty + No-Finding Filter
│   ├── anatomy.py             # TorchXRayVision PSPNet Lung/Heart Segmentation + CTR + Định vị Trái/Phải
│   ├── xai.py                 # Dual-Architecture Multi-Scale XAI + Consensus Map + Pointing Game
│   ├── clinical.py            # Multimodal Triage 3 mức, Giải thích tiếng Việt, Longitudinal Comparison
│   ├── pipeline.py            # Điều phối toàn bộ quy trình phân tích & On-Demand XAI
│   └── demo_cases.py          # Chế độ Demo Hội trường 1-Click Offline (6 ca VinDr-CXR thật)
├── routes/                    # auth.py, diagnosis.py, patients.py, settings.py, analytics.py
├── scripts/                   # download_val_subset.py, evaluate.py, evaluate_xai.py, benchmark_hardware.py
├── tests/                     # Bộ kiểm thử tự động pytest (15 test cases)
├── model/                     # best1.pt (RT-DETR-L), best2.pt (YOLOv8m), best3.pt (YOLO11m), registry.yaml
├── static/js/medical_viewer.js # Trình xem phim X-quang HTML5 Canvas Offline
└── templates/                 # base.html, dashboard.html, patients_list.html, patient_detail.html, analytics.html, print_record.html...
```

---

## 3. Hướng dẫn cài đặt & khởi chạy (Windows + RTX A1000 4GB)

### Cách chạy nhanh (đã cài sẵn `.venv`)
Chạy trực tiếp file `run_app.bat` hoặc trong PowerShell:
```powershell
.\.venv\Scripts\python.exe app.py
```
Truy cập tại: `http://127.0.0.1:5001`

### Cài đặt mới từ đầu
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\pip.exe install -r requirements.txt
```

### Chạy kiểm thử & thực nghiệm khoa học
```powershell
# 1. Chạy toàn bộ unit & integration tests
.\.venv\Scripts\pytest.exe -v

# 2. Tải tập kiểm chứng phân tầng VinDr-CXR + 6 ca Demo Offline
.\.venv\Scripts\python.exe scripts/download_val_subset.py

# 3. Đánh giá Ablation Study & Hiệu chỉnh Calibration + Per-Class WBF
.\.venv\Scripts\python.exe scripts/evaluate.py

# 4. Kiểm chứng định lượng XAI (Pointing Game & EBPG)
.\.venv\Scripts\python.exe scripts/evaluate_xai.py

# 5. Benchmark thực tế trên RTX A1000 4GB (CPU vs FP32 vs FP16)
.\.venv\Scripts\python.exe scripts/benchmark_hardware.py
```

---

## 4. Kết quả thực nghiệm (Đo trực tiếp trên RTX A1000 Laptop 4GB)

### 4.1. Ablation Study & Hiệu chỉnh xác suất (Held-Out Test Split VinDr-CXR — 100 ảnh Cal / 100 ảnh Test)
- **Temperature Scaling Calibration:**
  - `RT-DETR-L`: `T = 0.50` — giảm ECE 10× từ `0.0885` → **`0.0088`**
  - `YOLOv8m`: `T = 1.50` — giảm ECE từ `0.1141` → **`0.0809`**
  - `YOLO11m`: `T = 1.65` — giảm ECE từ `0.1258` → **`0.0662`**

| Phương pháp | mAP@50 | mAP@50-95 | Precision | Recall | F1-Score | Normal FPR ↓ |
|---|---:|---:|---:|---:|---:|---:|
| RT-DETR-L (Transformer) | 49.73% | 24.65% | 27.47% | 57.90% | 37.26% | 45.0% |
| YOLOv8m (CNN) | 42.65% | 20.83% | 62.03% | 24.46% | 35.08% | 50.0% |
| YOLO11m (CNN) | 40.01% | 18.92% | 64.50% | 21.46% | 32.21% | 50.0% |
| NMS Ensemble | 48.28% | 24.13% | 86.52% | 12.81% | 22.32% | 25.0% |
| Standard WBF (chưa hiệu chỉnh) | 42.33% | 20.71% | 65.16% | 16.81% | 26.72% | 40.0% |
| **Calibrated Per-Class WBF (Đề xuất)** | **49.81%** | **25.37%** | **62.89%** | **33.28%** | **43.53%** | **40.0%** |

### 4.2. Kiểm chứng định lượng XAI (35 ca tổn thương VinDr-CXR)
| Phương pháp XAI | Pointing Game Accuracy | Energy-Based PG (EBPG) | Heatmap-Box IoU |
|---|---:|---:|---:|
| Raw Multi-Scale EigenCAM (class-agnostic, 0 backward) | 20.0% | 12.4% | 10.3% |
| **Detection Grad-CAM** (Gradient thật, 0 box prior) | **80.0%** | **31.9%** | 3.1% |
| **Detection HiResCAM** (Gradient phân giải cao, 0 box prior) | **80.0%** | **75.6%** | 4.4% |
| **Dual-Architecture Hybrid XAI** | **88.6%** | **33.1%** | **44.7%** |

### 4.3. Benchmark phần cứng thực tế (NVIDIA RTX A1000 Laptop 4GB VRAM, `imgsz=1024`)
| Cấu hình chạy | Độ trễ (ms/ảnh) | Tốc độ (FPS) | Peak VRAM (MB) | Trong mức 4GB |
|---|---:|---:|---:|:---:|
| CPU (FP32) — Ensemble 3 mô hình | 4,992.7 ms | 0.20 | 0.0 MB | ✓ |
| RTX A1000 (FP32) — Ensemble 3 mô hình | 360.2 ms | 2.78 | 541.9 MB | ✓ |
| **RTX A1000 (FP16 Swap) — Ensemble 3 mô hình** | **263.2 ms** | **3.80** | **300.8 MB** | **✓ (19.0× vs CPU)** |
| RTX A1000 (FP16) — Chế độ Nhanh (YOLOv8m) | 130.9 ms | 7.64 | 260.8 MB | ✓ |
| On-Demand Dual-Architecture EigenCAM (3 mô hình) | 1,226.3 ms | — | 365.5 MB | ✓ |
| **On-Demand Detection Grad-CAM / HiResCAM (Gradient thật)** | **2,973.6 ms** | — | **1,446.9 MB** | **✓** |
| Lung & Heart Segmentation (PSPNet 512) + CTR | 447.8 ms | — | 703.9 MB | ✓ |

*(Xem đầy đủ biểu đồ Ablation, Per-Class AP, Confusion Matrix trong trang `/analytics` hoặc `data/evaluation/`.)*

---

## 5. Kịch bản Demo KHKT tại hội trường (3–5 phút, hoạt động 100% Offline)
1. **Cắm sạc laptop** (đảm bảo RTX A1000 chạy đủ xung nhịp), mở `run_app.bat` và đăng nhập.
2. Trên **Dashboard**, bấm 1-Click vào **"Ca khẩn cấp — Tràn khí màng phổi"**:
   - Quan sát thanh tiến độ GPU chạy lần lượt RT-DETR-L → YOLOv8m → YOLO11m → PSPNet (~1–2 giây).
   - Hệ thống tự động gắn nhãn **Mức 3 — KHẨN CẤP** (kết hợp triệu chứng đau ngực + khó thở).
3. Bấm **"Mở Medical Viewer & XAI"**:
   - Demo **Zoom/Pan**, chỉnh **Window/Level**, bật **Âm bản**, bật/tắt layer **RT-DETR-L vs YOLOv8m vs YOLO11m** để thấy điểm đồng thuận.
   - Bấm **"Sinh XAI đa tầng (GPU)"** → hiển thị Heatmap tập trung đúng vùng tràn khí và bấm **"XAI riêng"** từng tổn thương.
   - Bấm phản hồi bác sĩ (**Đúng / Báo giả / Khoanh vùng bỏ sót**).
4. Bấm 1-Click vào **"Ca tim mạch — Bóng tim to"**: cho giám khảo thấy **thước đo Chỉ số Tim-Ngực (CTR)** vẽ trực tiếp từ Lung+Heart Segmentation.
5. Mở trang **"Hiệu năng AI & KHKT"** (`/analytics`): trình bày bảng **Ablation Study**, **Calibration ECE**, **Kiểm chứng XAI**, **Benchmark RTX A1000 4GB** và bấm **"Xuất Dataset Active Learning (.zip)"**.
6. Mở **Phiếu in A4** (`In A4`) với đầy đủ hình ảnh, bảng vị trí giải phẫu chuẩn Trái/Phải, chỉ số CTR và khuyến cáo giới hạn y khoa.

