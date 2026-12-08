# Captcha Recognition (CNN)

Nhận dạng và giải mã captcha 5 ký tự bằng mô hình CNN (PyTorch).
Nhãn của ảnh captcha nằm ở **tên file** (ví dụ `a5B3C.png` -> chuỗi `a5B3C`).

## Cấu trúc thư mục

```
Project_capcha/
├── config.yaml                  # Cấu hình toàn bộ dự án
├── requirements.txt
├── main.py                      # CLI entry point (train/predict/evaluate/split/gui)
├── ui/
│   └── main_window.ui           # Giao diện Qt Designer (mở/chỉnh bằng Qt Designer)
├── data/
│   ├── raw/                     # [ĐẶT ẢNH CAPTCHA CỦA BẠN VÀO ĐÂY]
│   │   └── <label>.png
│   ├── train/                   # được tạo bởi `split`
│   ├── val/                     # được tạo bởi `split`
│   └── test/                    # được tạo bởi `split`
├── models/                      # lưu checkpoint mô hình
├── scripts/
│   ├── split_data.py            # chia raw/ -> train/val/test
│   └── generate_synthetic_data.py  # sinh captcha giả để thử pipeline
└── src/
    ├── config.py                # đọc + validate config.yaml
    ├── preprocessing.py         # tiền xử lý (resize, grayscale, binarize)
    ├── dataset.py               # Dataset đọc ảnh theo nhãn = tên file
    ├── model.py                 # kiến trúc CNN
    ├── train.py                 # huấn luyện + lưu checkpoint
    ├── predict.py               # suy luận đơn ảnh / thư mục
    ├── evaluate.py              # đánh giá char/exact accuracy
    ├── gui_qt.py                # ứng dụng desktop Qt (nạp main_window.ui)
    └── utils.py                 # helper encode/decode ký tự
```

## Cài đặt

```bash
pip install -r requirements.txt
```

## Chuẩn bị dữ liệu

1. Đặt ảnh captcha có nhãn ở tên file vào `data/raw/`.
2. Chỉnh `config.yaml` cho khớp bộ ký tự (`model.alphabet`) và kích thước ảnh.
3. Chia dữ liệu:

```bash
python main.py split
```

## Huấn luyện

```bash
python main.py train
```

- `--epochs`, `--batch-size`, `--lr` để tinh chỉnh.
- `--resume`: train tiếp từ `models/best_model.pt`.
- `--overfit`: học thuộc toàn bộ `train_dir` (tắt dropout + augmentation,
  chọn checkpoint theo exact trên train) — mục tiêu đoán đúng 100% tập train.
  Nên chạy trên Colab GPU.
- Model tốt nhất theo validation accuracy được lưu vào `models/best_model.pt`.
- Sau mỗi epoch, lịch sử train được lưu vào `models/training_history.json`
  và biểu đồ đường cong loss/accuracy vào `models/training_curve.png`
  (train bằng GUI cũng tự vẽ biểu đồ).
- `model.arch: v2` (CNN 5-head, mặc định) hoặc `crnn` (CNN + BiLSTM + CTC).
  CRNN train bằng CLI; tab Huấn luyện của GUI chỉ hỗ trợ CNN.
- `preprocessing.remove_line: true` để xóa đường gạch ngang trước khi
  binarize (bật rồi phải train lại từ đầu mới có tác dụng).

## Dự đoán

```bash
python main.py predict -i path/to/captcha.png          # 1 ảnh
python main.py predict -d data/test                     # cả thư mục
```

## Ứng dụng Desktop (Qt)

```bash
python main.py gui
```

Ứng dụng có 2 tab:
- **Nhận dạng**: kéo thả ảnh captcha vào khung (hoặc nút "Chọn ảnh"), nhấn **Nhận dạng** để xem kết quả + độ tin cậy. Nút "Chọn thư mục" dự đoán hàng loạt.
- **Huấn luyện**: chỉnh epochs/batch/LR, bấm **Bắt đầu huấn luyện** → xem tiến trình qua progress bar và log realtime. Có nút **Dừng lại** để ngắt. (Tab này chỉ hỗ trợ CNN; CRNN train bằng CLI.)

## Đánh giá

```bash
python main.py evaluate -d data/test
```

## Sinh captcha giả (chạy thử pipeline khi chưa có dữ liệu thật)

```bash
python scripts/generate_synthetic_data.py -n 200 -o data/raw
python main.py split
python main.py train
```