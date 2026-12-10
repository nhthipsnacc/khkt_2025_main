# NHẬT KÝ NGHIÊN CỨU KHOA HỌC & KỸ THUẬT (RESEARCH LOG)

*(Lập và lưu giữ theo **Điều 14** và **Điều 18 khoản 3 điểm đ** Quy chế Cuộc thi KHKT cấp quốc gia — Thông tư **84/2026/TT-BGDĐT**; yêu cầu GVHD xác nhận định kỳ **ít nhất 01 lần/tháng**)*

---

## 1. Thông tin Hành chính & Phạm vi Lưu trữ Dữ liệu Gốc

| Mục thông tin | Nội dung |
|---|---|
| **Tên dự án** | AI Medical v2.0 — Hệ thống Hỗ trợ Sàng lọc & Giải thích Chẩn đoán X-Quang Ngực Đa Kiến Trúc Tối Ưu Cho Phần Cứng 4GB VRAM |
| **Lĩnh vực / Loại hình** | #8. Công nghệ thông tin — Dự án Kỹ thuật |
| **Học sinh thực hiện** | `[ĐIỀN HỌ TÊN HỌC SINH 1 — LỚP]` *(và `[ĐIỀN HỌ TÊN HỌC SINH 2 — LỚP]` nếu dự án tập thể)* |
| **Giáo viên hướng dẫn (GVHD)** | `[ĐIỀN HỌ TÊN GVHD — ĐƠN VỊ]` |
| **Cơ sở giáo dục** | `[ĐIỀN TÊN TRƯỜNG]` |
| **Ngày bắt đầu / Ngày kết thúc nghiên cứu** | `[ĐIỀN NGÀY BẮT ĐẦU]` → `[ĐIỀN NGÀY KẾT THÚC ≤ NGÀY KHAI MẠC − 45 NGÀY]` |
| **Kho lưu trữ dữ liệu gốc (Điều 14.2)** | Kho mã nguồn Git (`KHKT_2025-main`), trọng số `model/best1..3.pt`, prediction cache `data/evaluation/cache/*.json.gz`, báo cáo JSON `data/evaluation/*.json`, dữ liệu đối chuẩn ngoài `data/external/montgomery/` & `data/external/nih_meta/`, và toàn bộ kết quả `pytest`. |

---

## 2. Nhật ký Quá trình Thực hiện Theo Giai đoạn (v1.0 → v2.0 → v2.1 Audit & Khắc phục)

| Giai đoạn / Vòng lặp | Mốc thời gian | Nội dung công việc & Phương pháp thực hiện | Kết quả đạt được / Vấn đề phát hiện trung thực | Vai trò thành viên |
|---|---|---|---|---|
| **Vòng 1 (v1.0): Khảo sát bài toán & Nguyên mẫu đơn mô hình** | `[ĐIỀN THÁNG/NĂM — THÁNG 1–2]` | Khảo sát bài toán sàng lọc X-quang ngực tuyến cơ sở; tìm hiểu chuẩn DICOM (`VOI LUT`, `MONOCHROME1`), bộ dữ liệu VinDr-CXR (9 lớp bệnh lý cốt lõi) và kiến trúc dò tìm tổn thương `YOLOv8m` / `YOLO11m` / `RT-DETR-L` tại độ phân giải `1024×1024`. | Hoàn thành khung ứng dụng web Flask đầu tiên và 3 bộ trọng số cơ sở `best1.pt` (`RT-DETR-L`, 32.82M params), `best2.pt` (`YOLOv8m`, 25.86M params), `best3.pt` (`YOLO11m`, 20.06M params). **Vấn đề phát hiện:** Nạp đồng thời 3 mô hình + phân vùng giải phẫu vượt quá giới hạn 4GB VRAM của laptop `RTX A1000`; đầu ra xác suất giữa Transformer (`RT-DETR`) và CNN (`YOLO`) lệch thang đo. | `[ĐIỀN TÊN HS]` |
| **Vòng 2 (v2.0): Hợp nhất đa kiến trúc, 4GB VRAM Swap, PSPNet CTR & Giao diện Offline** | `[ĐIỀN THÁNG/NĂM — THÁNG 3–4]` | Triển khai chiến lược **RAM-Resident + Sequential GPU FP16 Swap** (`core/inference.py`), hợp nhất **Temperature Scaling + Per-Class WBF** (`core/ensemble.py`), tích hợp `TorchXRayVision ChestX-Det PSPNet` tính chỉ số tim–ngực (CTR) và quy ước Trái/Phải X-quang (`core/anatomy.py`), xây dựng trình xem phim HTML5 Canvas offline (`medical_viewer.js`), Active Learning ZIP export và bộ 18 kiểm thử `pytest` nền. | Hệ thống chạy được end-to-end trên `RTX A1000` 4GB VRAM với chế độ Demo Hội trường 1-Click Offline; vượt qua 18/18 test nền. Tuy nhiên, quá trình tự kiểm toán khoa học & an toàn thông tin chuyên sâu trước khi chốt hồ sơ phát hiện nhiều lỗ hổng nghiêm trọng cần khắc phục triệt để ở Vòng 3 (v2.1). | `[ĐIỀN TÊN HS]` |
| **Vòng 3A (v2.1 — Audit & Phase 0–1): Kiểm toán độc lập & Chuẩn hóa Dữ liệu Sạch** | `[ĐIỀN NGÀY — THÁNG 5]` | Tiến hành rà soát toàn diện mã nguồn và dữ liệu (chế độ đọc-chỉ), phát hiện: (1) `502/1,967` cặp hộp GT đa bác sĩ trùng lặp (`IoU >= 0.50`) trong `data/val_subset`, (2) 6/6 ca `demo_cases` trùng MD5 với `val_subset`, (3) `best1..3.pt` cũ huấn luyện với `fliplr=0.5`, (4) `evaluate.py` chia tập chẵn/lẻ `[::2]`/`[1::2]` và kẹt `T=0.50` tại biên lưới. Xây dựng `scripts/prepare_splits.py` (gộp GT đa bác sĩ + vòng bắc cầu khử trôi tâm + `StratifiedGroupKFold` theo `PatientID` + hỗ trợ PhysioNet Test 3.000 ảnh), `scripts/train_clean.py` (`fliplr=0.0`), `scripts/evaluate_external.py`, và tải bộ dữ liệu ngoài **MontgomerySet** (138 ảnh PA + manual masks) & **NIH ChestX-ray14 metadata**. | Xác minh `prepare_splits.py` đưa số cặp hộp GT trùng lặp về **0 cặp** (`assert_zero_overlap` pass 100%) và phát hiện cô lập toàn bộ 6 `demo_ids`; xác minh `train_clean.py --dry-run-config` khóa cứng `fliplr=0.0`, `flipud=0.0`, `copy_paste=0.0`; tải hoàn tất bộ đối chuẩn độc lập MontgomerySet. | `[ĐIỀN TÊN HS]` |
| **Vòng 3B (v2.1 — Phase 2): Hiệu chỉnh Calibration, Sửa lỗi Ensemble & Kiểm định Thống kê** | `[ĐIỀN NGÀY — THÁNG 5]` | Tách biệt `ranking_score` và `calibrated_prob` trong `core/ensemble.py` (khắc phục lỗi điểm bất động `0.50` của hàm Temperature Scaling); sửa lỗi logic `and` tại nhánh `consensus_cnt == 1`; bổ sung `eval_mode=True` không kẹp sàn `0.08`; viết lại `scripts/evaluate.py` với **Prediction Caching** (`raw_conf_thr=0.01`), `minimize_scalar(bounds=(0.12, 5.0))`, Out-of-Sample ECE (15 bins)/Brier/NLL, Ablation 6 bước không nhiễu + Raw vs CLAHE, FROC, Image AUROC/AUPRC, Stratified Bootstrap `B=2000`, DeLong, Paired Bootstrap, McNemar + Holm-Bonferroni; khóa cứng `tta_hflip=false`. | Hoàn tất chạy thực nghiệm trên `RTX A1000` 4GB VRAM và xuất báo cáo `data/evaluation/evaluation_report.json` *(số liệu chính xác ghi nhận tại `docs/EXTERNAL_VALIDATION.md` và `README.md`)*. | `[ĐIỀN TÊN HS]` |
| **Vòng 3C (v2.1 — Phase 3): XAI Trung thực & Định lượng Giải phẫu PSPNet/CTR** | `[ĐIỀN NGÀY — THÁNG 5]` | Gỡ thiên lệch Box Prior Bias khỏi đánh giá XAI (tách `raw_model_saliency` làm chuẩn chấm điểm chính); sửa `compute_xai_metrics` so khớp đúng lớp GT thay vì union mọi lớp; triển khai XAI per-instance riêng cho từng tổn thương cùng lớp và hỗ trợ `rtdetr_l` an toàn trong giới hạn 4GB VRAM; bổ sung kiểm định **Insertion AUC, Deletion AUC và Weight-Randomization Sanity Check**; sửa `core/anatomy.py` chuyển từ resize méo `(512,512)` sang **aspect-preserving letterbox + unpad** và chạy đối chuẩn trên 138 ảnh **MontgomerySet**. | Xuất `data/evaluation/xai_report.json`, `data/evaluation/anatomy_report.json` và `data/evaluation/external_montgomery_report.json` với bằng chứng định lượng đầy đủ và trung thực. | `[ĐIỀN TÊN HS]` |
| **Vòng 3D (v2.1 — Phase 4–5): Logic Lâm sàng, DB Migration, Offline & Bảo mật Y tế** | `[ĐIỀN NGÀY — THÁNG 6]` | Thống nhất ngưỡng CTR (PA `0.50` / AP `0.55`) qua `config.yaml`; chuẩn hóa Longitudinal IoU về `[0,1]` + ngưỡng ghép tối thiểu `MIN_MATCH_SCORE`; thực hiện SQLite Table-Rebuild migration cho `UniqueConstraint(doctor_id, unique_id)`; xóa URL ảnh Unsplash ngoài & bổ sung `scripts/prefetch_assets.py`; đưa XAI sang hàng đợi async & hiển thị `perModelXai`; xóa trích dẫn giả `"TS. BS. Nguyễn Văn A"`; sửa Active Learning export dùng ảnh non-CLAHE & clamp `[0,1]`; triển khai xóa thẻ PHI DICOM + đường ống **DICOM WW/WL 12/16-bit thực**; di dời ảnh sang `storage/` sau `/media/` có xác thực `doctor_id`; bật `Flask-WTF` CSRF + POST-only state-changing routes; bỏ `localStorage auth_token` & diệt DOM XSS; vá OTP reset (`secrets`, 5 phút, 5 lần sai không xóa user, thông báo trung tính); vá IDOR `job_id`/`finding_id` & kiểm tra file upload trước khi commit DB. | Khắc phục 100% lỗ hổng bảo mật & logic đã kiểm toán; 0 URL ngoài trong `templates/`; 0 thẻ PHI trên DICOM lưu đĩa; nâng cấp `scripts/benchmark_hardware.py` đo cả `allocated`, `reserved`, `pynvml`, `no_swap` (inference-only) và E2E latency. | `[ĐIỀN TÊN HS]` |
| **Vòng 3E (v2.1 — Phase 6): Kiểm thử Tự động & Hoàn thiện Hồ sơ KHKT 84/2026** | `[ĐIỀN NGÀY — THÁNG 6]` | Mở rộng bộ kiểm thử tự động `pytest` bao phủ toàn bộ 5 pha kỹ thuật (dữ liệu, calibration, ensemble, XAI, giải phẫu, migration, bảo mật, PHI DICOM, CSRF/IDOR/XSS); biên soạn trọn bộ hồ sơ khoa học & pháp lý trong `docs/` theo Thông tư 84/2026/TT-BGDĐT; kiểm chứng đối chiếu 100% số liệu giữa `data/evaluation/*.json`, `docs/*.md` và `README.md`. | Toàn bộ bộ kiểm thử `pytest` (`>= 45` test cases) đạt 100% PASS; `docs/SUMMARY_300W.md` đạt chuẩn ≤ 300 chữ; sẵn sàng trình Hội đồng thẩm định và khóa mốc ≥ 45 ngày trước khai mạc. | `[ĐIỀN TÊN HS]` |

---

## 3. Bảng Xác nhận Định kỳ của Giáo viên Hướng dẫn Nghiên cứu (Bắt buộc ≥ 01 lần/tháng — Điều 14.1)

| Kỳ xác nhận | Tháng / Năm | Tóm tắt tiến độ & kiểm tra tính trung thực dữ liệu gốc | Nhận xét & Định hướng của GVHD | Chữ ký xác nhận của GVHD |
|---|---|---|---|---|
| **Tháng 1** | `[ĐIỀN MM/YYYY]` | Kiểm tra đề cương, tài liệu khảo sát và cấu trúc nguyên mẫu v1.0. | `[GVHD GHI NHẬN XÉT]` | `[KÝ TÊN — NGÀY .../...]` |
| **Tháng 2** | `[ĐIỀN MM/YYYY]` | Kiểm tra thực nghiệm huấn luyện/thu thập trọng số và thiết kế hệ thống v2.0. | `[GVHD GHI NHẬN XÉT]` | `[KÝ TÊN — NGÀY .../...]` |
| **Tháng 3** | `[ĐIỀN MM/YYYY]` | Kiểm tra tiến độ tích hợp 4GB VRAM Swap, PSPNet CTR, giao diện offline và 18 test nền. | `[GVHD GHI NHẬN XÉT]` | `[KÝ TÊN — NGÀY .../...]` |
| **Tháng 4** | `[ĐIỀN MM/YYYY]` | Kiểm tra biên bản tự kiểm toán v2.1, dữ liệu gốc MontgomerySet & thiết kế gộp GT 0-overlap. | `[GVHD GHI NHẬN XÉT]` | `[KÝ TÊN — NGÀY .../...]` |
| **Tháng 5** | `[ĐIỀN MM/YYYY]` | Đối chiếu dữ liệu gốc `data/evaluation/*.json`, kiểm định thống kê, XAI Faithfulness & bảo mật PHI. | `[GVHD GHI NHẬN XÉT]` | `[KÝ TÊN — NGÀY .../...]` |
| **Tháng 6** | `[ĐIỀN MM/YYYY]` | Xác nhận hoàn tất nghiên cứu trước mốc ≥ 45 ngày (Điều 4.2), kiểm tra bộ `pytest` và hồ sơ Điều 18. | `[GVHD GHI NHẬN XÉT]` | `[KÝ TÊN — NGÀY .../...]` |

---

## 4. Danh mục Tệp Minh chứng Dữ liệu Gốc Lưu trữ Kèm theo (Điều 14.2 & 14.3)
1. **Mã nguồn & lịch sử thay đổi:** Toàn bộ kho `KHKT_2025-main` (có thể xuất `git log` đối chứng quá trình chỉnh sửa).
2. **Dữ liệu dự đoán gốc (Prediction Cache):** `data/evaluation/cache/*.json.gz` (dự đoán thô tại `raw_conf_thr=0.01` cho từng mô hình đơn, cho phép tái lập mọi phép tính Bootstrap/DeLong/McNemar/Ablation trong vài giây).
3. **Báo cáo thực nghiệm JSON:** `data/evaluation/evaluation_report.json`, `xai_report.json`, `anatomy_report.json`, `external_montgomery_report.json`, `hardware_benchmark.json`.
4. **Dữ liệu đối chuẩn ngoài:** `data/external/montgomery/MontgomerySet/` (138 ảnh PA + mặt nạ phổi thủ công NLM/NIH) và `data/external/nih_meta/`.
5. **Kết quả kiểm thử tự động:** Toàn bộ thư mục `tests/` (`>= 45` test cases) xác minh cả thuật toán lẫn an toàn thông tin.

