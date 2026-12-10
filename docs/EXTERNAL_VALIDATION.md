# BÁO CÁO ĐỐI CHUẨN ĐỘC LẬP (EXTERNAL VALIDATION) & KIỂM CHỨNG GIẢI PHẪU / HIỆU CHỈNH

Tài liệu này tổng hợp toàn bộ kết quả thực nghiệm **đo trực tiếp từ mã nguồn trên `RTX A1000` 4GB VRAM** từ 3 báo cáo JSON gốc:
- `data/evaluation/external_validation_report.json` (Đối chuẩn ngoài 100% không trùng tập train VinDr-CXR)
- `data/evaluation/anatomy_report.json` (Định lượng phân vùng giải phẫu PSPNet & CTR)
- `data/evaluation/evaluation_report.json` (Hiệu chỉnh xác suất OOS, Ablation 6 bước không nhiễu & kiểm định thống kê trên tập phát triển đã gộp GT đa bác sĩ và cô lập 6 ca Demo)

---

## 1. Đối chuẩn Độc lập Trên Montgomery County CXR Set (0% VinDr-CXR Overlap)

Bộ dữ liệu **Montgomery County Chest X-ray Set** (Thư viện Y khoa Quốc gia Hoa Kỳ — NLM/NIH) gồm **`138` ảnh X-quang ngực PA** (80 bình thường, 58 bất thường/lao phổi) kèm mặt nạ phổi trái/phải vẽ tay bởi chuyên gia, hoàn toàn độc lập với VinDr-CXR (`0%` trùng lặp).

### 1.1. Sàng lọc Bất thường Cấp Ảnh (Image-Level Screening — Không Huấn luyện Lại)
Đánh giá bằng điểm cấp ảnh không cắt ngưỡng `max(calibrated_prob)` theo quy trình chuẩn:

| Mô hình / Phương pháp | Image AUROC (95% CI) | AUPRC | Ghi chú |
|---|---:|---:|---|
| `RT-DETR-L` (Transformer) | `0.9516` `[0.9094, 0.9857]` | `0.9099` | Mạnh ở ngữ cảnh toàn phổi |
| `YOLOv8m` (CNN) | `0.9366` `[0.8890, 0.9774]` | `0.8756` | |
| `YOLO11m` (CNN) | `0.9302` `[0.8809, 0.9701]` | `0.8620` | |
| **Ensemble Đề xuất (`Calibrated Per-Class WBF`)** | **`0.9487`** `[0.9059, 0.9832]` | **`0.9024`** | Điểm vận hành: **Sensitivity = `94.83%` (`55/58`)**, **Specificity = `88.75%` (`71/80`)**, Normal FPR = `11.25%`, PPV = `85.94%`, **NPV = `95.95%`** |

### 1.2. Phân vùng Giải phẫu Phổi `PSPNet` (Aspect-Preserving Letterbox 512×512) & CTR Trên Montgomery
Toàn bộ `138/138` ảnh Montgomery có tỉ lệ không vuông (`non_square_image_ratio = 1.0`), được chuẩn hóa bằng **aspect-preserving square letterbox 512×512** + unpad chính xác:

| Chỉ số phân vùng (`MontgomerySet`, `n = 138`) | Mean ± SD | 95% CI |
|---|---:|---:|
| **Right Lung Dice** | **`0.9017 ± 0.0297`** | `[0.8964, 0.9066]` |
| **Right Lung IoU** | **`0.8222 ± 0.0471`** | `[0.8139, 0.8301]` |
| **Left Lung Dice** | `0.8256 ± 0.0363` | `[0.8193, 0.8319]` |
| **Left Lung IoU** | `0.7046 ± 0.0520` | `[0.6956, 0.7138]` |
| **Combined Lung Dice** | **`0.8658 ± 0.0236`** | `[0.8619, 0.8698]` |
| **Combined Lung IoU** | **`0.7641 ± 0.0364`** | `[0.7581, 0.7702]` |

- **Độ ổn định đo CTR (`anatomy_report.json`):** Hợp lệ trên **`137 / 138` ảnh (`99.28%`)**, trung bình `CTR = 0.4240 ± 0.0524` (trung vị `0.4210`), tỷ lệ vượt ngưỡng PA (`> 0.50`) là `8.76%`.
- **Đối chứng Letterbox vs Stretch trực tiếp (`anatomy_report.json`):** Combined Lung Dice `0.8663` vs `0.8706` (`Δ = -0.0043`), chênh lệch không đáng kể về Dice trong khi letterbox bảo toàn hình học lồng ngực và bóng tim cho phép đo CTR chính xác trên phim chữ nhật.

### 1.3. Trạng thái Đối chuẩn Ngoài Bổ sung (`NIH ChestX-ray14 BBox_List_2017`)
- Đã tải sẵn và đối chiếu metadata (`984` dòng bbox trong `BBox_List_2017.csv`), ánh xạ tường minh 5 lớp tương đương lâm sàng (`1: Cardiomegaly`, `3: Lung Opacity`, `4: Nodule/Mass`, `5: Pleural effusion`, `7: Pneumothorax`) và loại trừ 4 lớp VinDr không có trong NIH BBox (`0, 2, 6, 8`). Gói ảnh `.png` NIH dung lượng lớn sẵn sàng chạy ngay qua `scripts/evaluate_external.py --nih-image-dir <path>` khi nạp đĩa ngoài.

---

## 2. Kiểm chứng Tính Nhất quán Giải phẫu CTR vs Nhãn Cardiomegaly (VinDr Dev Subset, `n = 194`)

*(Cô lập hoàn toàn 6 ca Demo; gộp GT đa bác sĩ đưa số cặp hộp trùng lặp từ **`491` → `0` cặp**; `192/194` ảnh đo được CTR hợp lệ = **`98.97%`**)*

| Nhóm nhãn `Cardiomegaly` (GT gộp) | Số ảnh | CTR Mean ± SD | Kiểm định Mann–Whitney U | Image AUROC từ CTR thuần |
|---|---:|---:|---:|---:|
| **Dương tính (`Cardiomegaly`)** | `71` | **`0.5153 ± 0.0422`** | **$p = 1.821 \times 10^{-15}$** | **`0.8404`** (95% CI `[0.7823, 0.8913]`) |
| **Âm tính** | `121` | **`0.4558 ± 0.0530`** | | |

- Tại ngưỡng thống nhất `PA = 0.50` (`config.yaml`): Accuracy = `76.04%`, Sensitivity = `59.15%` (`42/71`), Specificity = `85.95%` (`104/121`), PPV = `71.19%`, NPV = `78.20%`, Cohen's $\kappa = 0.4674$. Điều này chứng minh thước đo CTR từ `PSPNet` có ý nghĩa phân tách thống kê rất mạnh ($p < 10^{-14}$) và bổ trợ trực tiếp cho detector khi hộp `Cardiomegaly` dưới ngưỡng.

---

## 3. Hiệu chỉnh Xác suất Out-of-Sample & Ablation 6 Bước Không Nhiễu

*(Tập phát triển nội bộ `data/val_subset`: loại 6 ca Demo còn `194` ảnh, gộp GT đa bác sĩ `491 -> 0` overlap, chia tách phân tầng `97` Cal / `97` Held-Out Test, `19` ảnh Normal trong Test. **Lưu ý khoa học:** Vì `zero_train_leakage_verified = false` trên `val_subset`, đây là kết quả chẩn đoán nội bộ đã khử trùng GT & demo; đối chuẩn chính thức 0% leakage sử dụng MontgomerySet ở Mục 1 và VinDr PhysioNet Test 3.000 ảnh qua `scripts/prepare_splits.py`.)*

### 3.1. Temperature Scaling Liên tục (`minimize_scalar`, Out-of-Sample trên Held-Out Test)

| Mô hình | Nhiệt độ $T$ tối ưu | Test OOS ECE (Trước → Sau) | Test OOS Brier (Trước → Sau) | Test OOS NLL (Trước → Sau) | Số mẫu Test |
|---|---:|---:|---:|---:|---:|
| `RT-DETR-L` | **`0.4096`** *(không kẹt biên 0.50)* | `0.0611` → **`0.0054`** (-91.2%) | `0.0152` → **`0.0093`** | `0.0872` → **`0.0364`** | `27,631` |
| `YOLOv8m` | **`1.1104`** | `0.0652` → **`0.0550`** | `0.1084` → **`0.1067`** | `0.3564` → **`0.3468`** | `1,726` |
| `YOLO11m` | **`1.2286`** | `0.0635` → **`0.0402`** | `0.1017` → **`0.0992`** | `0.3496` → **`0.3322`** | `1,845` |

### 3.2. Ablation Raw vs CLAHE (Held-Out Test, `IoU = 0.50`)

| Mô hình | Raw `mAP@50` | CLAHE `mAP@50` | Raw Image AUROC | CLAHE Image AUROC | Kết luận |
|---|---:|---:|---:|---:|---|
| `RT-DETR-L` | `0.4420` | **`0.5052`** (+0.0632) | `0.7402` | **`0.7611`** | CLAHE thắng |
| `YOLOv8m` | `0.5096` | **`0.5211`** (+0.0115) | `0.7045` | **`0.7375`** | CLAHE thắng |
| `YOLO11m` | `0.4404` | **`0.5163`** (+0.0759) | `0.7483` | **`0.7760`** | CLAHE thắng |

### 3.3. Ma trận Ablation 6 Bước Cô lập Biến (`IoU = 0.50`, ngưỡng chuẩn `0.25`) & Kiểm định Thống kê

| Phương pháp | mAP@50 | mAP@50:95 | Precision | Recall | F1-Score `[95% CI]` | Mean FROC | Image AUROC `[95% CI]` | OOS ECE | $p_{\text{Holm}}$ (F1 vs Proposed) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `RT-DETR-L` (Raw) | `0.5052` | `0.2657` | `0.2223` | **`0.7451`** | `0.3424` `[0.3113, 0.3831]` | `0.4301` | `0.7611` `[0.6019, 0.8924]` | `0.0611` | `0.0025` |
| `YOLOv8m` (Raw) | `0.5211` | `0.2399` | `0.6318` | `0.3956` | `0.4866` `[0.4281, 0.5502]` | `0.4286` | `0.7375` `[0.5911, 0.8664]` | `0.0652` | `0.0025` |
| `YOLO11m` (Raw) | `0.5163` | `0.2312` | `0.6286` | `0.3204` | `0.4244` `[0.3648, 0.4872]` | `0.4019` | `0.7760` `[0.6319, 0.8964]` | `0.0635` | `0.0025` |
| `RT-DETR-L (+Cal)` | `0.5052` | `0.2657` | `0.4071` | `0.5850` | `0.4801` `[0.4410, 0.5183]` | `0.4301` | `0.7611` `[0.6019, 0.8924]` | **`0.0054`** | — |
| `YOLOv8m (+Cal)` | `0.5211` | `0.2399` | `0.6130` | `0.4345` | `0.5085` `[0.4477, 0.5674]` | `0.4286` | `0.7375` `[0.5911, 0.8664]` | `0.0550` | — |
| `YOLO11m (+Cal)` | `0.5163` | `0.2312` | `0.6198` | `0.3641` | `0.4587` `[0.3983, 0.5216]` | `0.4019` | `0.7760` `[0.6319, 0.8964]` | `0.0402` | — |
| `NMS Ensemble (+Cal)` | `0.5817` | `0.2848` | **`0.7812`** | `0.3034` | `0.4371` `[0.3854, 0.4929]` | `0.5087` | `0.7436` `[0.5816, 0.8866]` | `0.0383` | `0.0025` |
| `Standard WBF (+Cal)` | `0.5722` | `0.2837` | `0.6940` | `0.3908` | `0.5000` `[0.4374, 0.5611]` | `0.4932` | `0.7422` `[0.5769, 0.8840]` | `0.0338` | `0.0025` |
| `Per-Class WBF (+Cal, no cons)` | **`0.6278`** | **`0.3077`** | `0.6614` | `0.5121` | **`0.5773`** `[0.5183, 0.6297]` | `0.5155` | **`0.7848`** `[0.6464, 0.9015]` | `0.0330` | — |
| **`Calibrated Per-Class WBF` (Đề xuất)** | **`0.6261`** | **`0.3059`** | `0.6543` | `0.5146` | **`0.5761`** `[0.5189, 0.6271]` | **`0.5165`** | **`0.7848`** `[0.6464, 0.9015]` | **`0.0330`** | *Baseline* |

- **Điểm FROC của Mô hình Đề xuất:** `0.2573` @ `0.25 FP/img`, `0.4126` @ `0.5`, `0.5437` @ `1.0`, `0.6383` @ `2.0`, `0.7306` @ `4.0` (Mean FROC = **`0.5165`**).
- **Chế độ vận hành lâm sàng (`per_class_thresholds` 0.20–0.30):** `mAP@50 = 0.6261`, `Precision = 0.6733`, `Recall = 0.4951`, `F1 = 0.5706`.
- **Phân tích nhạy `IoU = 0.45`:** `mAP@50 = 0.6261`, `Precision = 0.6698`, `Recall = 0.5267`, `F1 = 0.5897`.
- **Đỉnh bộ nhớ GPU khi đánh giá:** `peak_vram_mb = 303.0 MB` allocated, **`peak_vram_reserved_mb = 364.0 MB`** (rất an toàn dưới mức 4,096 MB của RTX A1000).

