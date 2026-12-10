# BÁO CÁO TÓM TẮT DỰ ÁN DỰ THI KHKT (≤ 300 CHỮ)

*(Tuân thủ **Điều 3 khoản 1 điểm b** và **Điều 3 khoản 3** Thông tư **84/2026/TT-BGDĐT** — Lĩnh vực **#8 Công nghệ thông tin**, **Dự án Kỹ thuật**)*

---

<!-- BEGIN_SUMMARY_300W -->
Tại tuyến y tế cơ sở, sàng lọc phim X-quang ngực thường thiếu bác sĩ chẩn đoán hình ảnh và máy chủ GPU mạnh. Các hệ thống AI đa mô hình độ phân giải cao thường đắt đỏ, phụ thuộc kết nối mạng và tiềm ẩn nguy cơ lộ dữ liệu bệnh nhân (PHI).

Dự án Kỹ thuật **AI Medical v2.0** thiết kế, chế tạo nguyên mẫu phần mềm hỗ trợ sàng lọc và giải thích X-quang ngực hoạt động hoàn toàn ngoại tuyến trên laptop GPU 4GB VRAM (`RTX A1000`). Hệ thống giải quyết bốn bài toán kỹ thuật: (1) hợp nhất lai Transformer (`RT-DETR-L`) và CNN (`YOLOv8m`, `YOLO11m`) ở `1024×1024` bằng Temperature Scaling liên tục và Per-Class WBF, tách điểm xếp hạng khỏi xác suất hiệu chỉnh; (2) nạp tuần tự FP16 giữ đỉnh VRAM dưới 4GB; (3) phân vùng tim–phổi (`PSPNet` bảo toàn tỉ lệ) đo tự động chỉ số tim–ngực (CTR) kèm XAI trung thực theo từng tổn thương, gỡ thiên lệch khung ưu tiên và kiểm định Insertion/Deletion AUC, Sanity Check; (4) bảo vệ dữ liệu y tế theo Luật 91/2025/QH15 với xóa thẻ PHI DICOM tự động, cửa sổ ảnh 12/16-bit thực, phân quyền lưu trữ theo bác sĩ và chống CSRF/XSS/IDOR.

Nguyên mẫu được kiểm chứng trên dữ liệu chuẩn mở (VinDr-CXR đã gộp nhãn đa bác sĩ không chồng lấn, đối chuẩn ngoài 138 ảnh MontgomerySet) và bộ kiểm thử tự động `pytest`. Hệ thống chỉ hỗ trợ sàng lọc sơ bộ, không thay thế bác sĩ; quy tắc phân tầng triệu chứng ở mức heuristic và chưa thử nghiệm lâm sàng trên người.
<!-- END_SUMMARY_300W -->

---
*(Ghi chú kỹ thuật Stage A: Khối văn bản giữa `BEGIN_SUMMARY_300W` và `END_SUMMARY_300W` sẽ được bổ sung số liệu định lượng chính xác từ `data/evaluation/*.json` ở Stage B và tái kiểm đếm đảm bảo ≤ 300 chữ.)*
