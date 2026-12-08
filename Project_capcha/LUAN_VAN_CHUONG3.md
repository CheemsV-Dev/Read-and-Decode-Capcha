# CHƯƠNG 3: KIỂM THỬ VÀ ĐÁNH GIÁ CHƯƠNG TRÌNH

Dựa trên mã nguồn và giao diện (GUI) đã xây dựng ở Chương 2, chương này trình bày quá
trình kiểm thử thực tế các chức năng của chương trình nhằm xác minh tính đúng đắn của
mô hình và tính ổn định của phần mềm khi tương tác với dữ liệu đầu vào.

## 3.1. Môi trường và điều kiện kiểm thử

- **Môi trường phần mềm**: ứng dụng Desktop chạy trên máy local (CPU), giao diện PyQt6,
  Python 3.14, PyTorch 2.14.
- **Mô hình sử dụng**: `models/best_model.pt` (kiến trúc CRNN, tốt nhất sau 200 epoch
  huấn luyện trên Google Colab GPU, val char 0.956).
- **Dữ liệu kiểm thử**: ảnh trích từ tập test 500 ảnh — tập mô hình chưa từng thấy khi
  huấn luyện, đảm bảo đánh giá khách quan.

## 3.2. Kiểm thử chức năng Nhận dạng (ảnh đơn)

Chức năng cốt lõi: nhận dạng chuỗi 5 ký tự từ một ảnh captcha. Các bước chung: mở app,
vào tab **Nhận dạng**, bấm *Chọn ảnh…* (hoặc kéo–thả), bấm **Nhận dạng**, đọc chuỗi và
độ tin cậy.

### 3.2.1. Mẫu 1 — ảnh nhiễu cơ bản, nhận dạng đúng (`aabos.png`)

- **Đầu vào**: chữ chấm, một đường gạch ngang vắt qua thân chữ, các ký tự cách nhau rõ.
- **Kết quả**: hệ thống tiền xử lý (xám hóa, binarize ngưỡng 200, resize, chuẩn hóa)
  rồi CRNN greedy decode ra đúng chuỗi `"aabos"`, confidence **100%** (màu xanh).
- **Nhận xét**: với mẫu điển hình đúng phân phối train, model tự tin tuyệt đối.

[CHÈN ẢNH CHỤP MÀN HÌNH TẠI ĐÂY — tab Nhận dạng với ảnh aabos.png và kết quả]
Hình 3.1: Nhận dạng đúng mẫu nhiễu cơ bản

### 3.2.2. Mẫu 2 — trường hợp nhận dạng sai (`bmpub.png` → `bmqub`)

- **Đầu vào**: chữ chấm `bmpub`, gạch ngang đè qua đúng thân ký tự thứ ba.
- **Kết quả**: hệ thống trả `"bmqub"` (sai `p` → `q` ở vị trí 3), confidence 93%.
- **Phân tích lỗi** (ghi trung thực vào báo cáo): trong font chấm, `p` và `q` đều gồm
  một vòng tròn nhỏ cộng nét sổ — khi gạch ngang xóa mất nét phân biệt, hai ký tự trở
  nên gần như giống nhau; BiLSTM vẫn chọn sai dù confidence cao. Đây là nhóm lỗi điển
  hình còn lại của model (test exact 86.4%, sai 68/500 ảnh, phần lớn nhầm 1 ký tự giữa
  các cặp chữ giống nhau).
- **Ý nghĩa kiểm thử**: xác nhận chương trình không crash với ảnh khó, trả kết quả kèm
  confidence để người dùng biết mức tin cậy; đồng thời chỉ ra hướng cải thiện (thêm
  dữ liệu các cặp chữ dễ nhầm).

[CHÈN ẢNH CHỤP MÀN HÌNH TẠI ĐÂY — tab Nhận dạng với ảnh bmpub.png và kết quả sai]
Hình 3.2: Trường hợp nhận dạng sai (p → q) và phân tích

## 3.3. Kiểm thử chức năng Nhận dạng hàng loạt (thư mục)

- **Các bước**: bấm *Chọn thư mục…*, trỏ tới thư mục 10–20 ảnh test.
- **Kết quả**: chương trình quét toàn bộ ảnh, điền bảng File – Dự đoán đầy đủ (tên file
  + chuỗi dự đoán). Với vài chục ảnh, xử lý xong trong vài giây trên CPU (chức năng
  chạy đồng bộ trên luồng giao diện nên chỉ phù hợp thư mục nhỏ; hàng nghìn ảnh nên
  dùng lệnh CLI `predict -d`).
- Đo trên toàn bộ 500 ảnh test bằng CLI: đúng 432/500 (86.4%), khớp số liệu mục 2.9.

[CHÈN ẢNH CHỤP MÀN HÌNH TẠI ĐÂY — hộp thoại bảng File/Dự đoán]
Hình 3.3: Nhận dạng hàng loạt từ thư mục

## 3.4. Kiểm thử chức năng Huấn luyện (tab Huấn luyện)

- **Các bước**: sang tab **Huấn luyện**, nhập Epochs/Batch/LR (ví dụ 2–3 epoch để demo
  vì CPU local chậm, ~2.5 phút/epoch), bấm **Bắt đầu**.
- **Kết quả**: progress bar chạy theo epoch; log realtime in loss, char_acc, exact_acc;
  nút **Dừng lại** ngắt được giữa chừng; mỗi epoch tự ghi `training_history.json` và
  **lưu biểu đồ vào file** `models/training_curve.png` (xem bằng trình xem ảnh, không
  hiển thị trực tiếp trên giao diện).
- **Lưu ý**: tab này chỉ hỗ trợ kiến trúc CNN; với config CRNN, app báo lỗi và hướng
  dẫn train bằng CLI trên Colab GPU.

[CHÈN ẢNH CHỤP MÀN HÌNH TẠI ĐÂY — tab Huấn luyện đang chạy + mở file training_curve.png]
Hình 3.4: Tab Huấn luyện và file biểu đồ hội tụ

## 3.5. Tổng hợp kết quả kiểm thử

| Chức năng | Mẫu kiểm thử | Kết quả | Đạt |
|---|---|---|---|
| Nhận dạng ảnh đơn | `aabos.png` (nhiễu cơ bản) | Đúng `"aabos"`, conf 100% | Có |
| Nhận dạng ảnh đơn | `bmpub.png` (gạch đè thân chữ) | Sai `p→q`, conf 93%, không crash | Có (ghi nhận lỗi) |
| Nhận dạng hàng loạt | Thư mục 10–20 ảnh / 500 ảnh test | Đầy đủ bảng kết quả; 432/500 đúng | Có |
| Huấn luyện (GUI) | 2–3 epoch demo trên CPU | Progress + log + file biểu đồ đầy đủ | Có |

**Kết luận chương**: mọi chức năng chạy ổn định, không phát sinh crash trên cả ảnh dễ
và ảnh khó; model CRNN đạt 86.4% exact trên 500 ảnh hoàn toàn mới; các lỗi còn lại tập
trung ở nhóm ký tự hình dạng gần giống nhau — là cơ sở cho hướng phát triển (bổ sung
dữ liệu cặp chữ dễ nhầm, thử CRNN sâu hơn).
