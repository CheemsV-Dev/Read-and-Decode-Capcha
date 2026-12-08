# Giải Mã CAPTCHA (CAPTCHA Recognition)

Dự án nhận dạng và giải mã CAPTCHA 5 ký tự bằng Deep Learning (PyTorch: CNN & CRNN), kèm giao diện desktop Qt (`PyQt`/`PySide`) và dữ liệu huấn luyện.

## Cấu trúc thư mục

- `Project_capcha/`: Mã nguồn chính, mô hình (`v1`, `v2`, `crnn`), script huấn luyện/đánh giá, cấu hình YAML và giao diện Qt (`ui/main_window.ui`). Xem chi tiết hướng dẫn cài đặt và chạy tại [`Project_capcha/README.md`](Project_capcha/README.md).
- `capcha_test/`: Bộ ảnh kiểm thử CAPTCHA.

## Công nghệ sử dụng

- Python, PyTorch
- OpenCV / Pillow (tiền xử lý ảnh)
- Qt Designer (`PyQt`) cho giao diện desktop
