# Đánh giá thành viên nhóm — Nhận dạng Captcha bằng CRNN

**Tên đề tài:** Nhận dạng captcha 5 ký tự bằng mạng CRNN + CTC (PyTorch)
**Ngày đánh giá:** .../.../......

## Thông tin nhóm

| Mã sinh viên | Sinh viên thực hiện |
|--------------|---------------------|
| 20231042     | Trịnh Phan Chính    |
| 20231261     | Võ Bảo Châu         |
| 20231155     | Ngô Hoàng Chiến     |
| 20231150     | Bùi Hoài Nam        |

## Bảng đánh giá

(Nhóm tự điền cột Hoàn thành (%), Xếp loại và rà soát lại phân công trước khi nộp.)

| # | Công việc | MSSV phụ trách | Sinh viên thực hiện | Mô tả | Hoàn thành (%) | Xếp loại | Ghi chú |
|---|-----------|----------------|---------------------|-------|----------------|----------|---------|
| 1 | Thu thập và chuẩn bị dữ liệu | 20231042 | Trịnh Phan Chính | 5000 ảnh train + 500 ảnh test, nhãn lấy từ tên file | | | |
| 2 | Tiền xử lý ảnh | 20231261 | Võ Bảo Châu | Xám hóa, binarize ngưỡng 200, resize 160×60, chuẩn hóa /255, augmentation | | | |
| 3 | Tổ chức dữ liệu train/val/test | 20231155 | Ngô Hoàng Chiến | Chia val tự động 10% trong train (`val_split`, seed 42), giữ test riêng biệt | | | |
| 4 | Thiết kế mô hình CRNN + CTC | 20231150 | Bùi Hoài Nam | Backbone CNN kiểu VGG, BiLSTM 2 lớp, CTC loss (27 lớp, blank=26), greedy decode | | | |
| 5 | Huấn luyện mô hình (Colab GPU) | 20231042 | Trịnh Phan Chính | CRNN 200 epoch, AdamW, ReduceLROnPlateau, lưu `best_model.pt` + biểu đồ | | | |
| 6 | Đánh giá mô hình | 20231261 | Võ Bảo Châu | `evaluate.py`: char accuracy, exact match; đối chiếu từng ảnh train/test | | | |
| 7 | Xây dựng ứng dụng Desktop (Qt) | 20231155 | Ngô Hoàng Chiến | `gui_qt.py` PyQt6, 2 tab Nhận dạng / Huấn luyện, hỗ trợ model CRNN | | | |
| 8 | Viết báo cáo / luận văn | 20231150 | Bùi Hoài Nam | Viết chương 2, bảng kết quả thực nghiệm, file Word báo cáo | | | |

Thang xếp loại tham khảo: A (≥ 90%), B (70–89%), C (50–69%), D (< 50%).

## Nhận xét của giảng viên

(Giảng viên điền)

## Ký xác nhận

| | Họ và tên | Chữ ký |
|---|-----------|--------|
| Sinh viên 1 | Trịnh Phan Chính | |
| Sinh viên 2 | Võ Bảo Châu | |
| Sinh viên 3 | Ngô Hoàng Chiến | |
| Sinh viên 4 | Bùi Hoài Nam | |
