# Bảng so sánh đa mô hình × đa bộ dữ liệu × đa tiêu chí

## 1. Hai bộ dữ liệu

| | Dataset 1 (thật) | Dataset 2 (synthetic) |
|---|---|---|
| Nguồn | capcha_test (chữ chấm + gạch ngang cố định) | `scripts/generate_synthetic_data.py` (font Arial + gạch chéo ngẫu nhiên + blur) |
| Train / Test | 5000 / 500 | 2999 / 500 |
| Nhãn | tên file, a–z, dài 5 | tên file, a–z, dài 5 |

## 2. Độ chính xác (đã đo — dataset 1)

| Model | Epochs | Train char / exact | Val char / exact | Test char / exact |
|---|---|---|---|---|
| CNN v2 (thường) | ~750 | 73.7% / 22.1% | 0.554 / ~0.06 | 55.4% / 4.6% |
| CNN v2 (`--overfit`) | 300 | 100% / 100% | 1.0 / 1.0 (trên train) | 84.5% / 49.8% |
| CRNN + CTC | 200 | 98.9% / 98.0% | 0.956 / ~0.89 | **94.6% / 86.4%** |

## 3. Tiêu chí hiệu quả (đã đo — local CPU, 200 ảnh test)

| Model | Tham số | Dung lượng file | Tốc độ infer |
|---|---|---|---|
| CNN v2 overfit | 4.52M | ~17.3 MB | 171 ảnh/giây |
| CRNN | 4.74M (+5%) | ~18.1 MB | 113 ảnh/giây |

Luận điểm: CRNN thắng lớn với chi phí chỉ +5% tham số — thắng nhờ kiến trúc
(ngữ cảnh BiLSTM + CTC), không phải nhờ model to hơn.

## 4. Độ chính xác trên dataset 2 (chờ chạy Colab — cùng ngân sách 200 epoch)

| Model | Epochs | Train char / exact | Val char / exact | Test char / exact |
|---|---|---|---|---|
| CNN v2 | 200 | ... | ... | ... |
| CRNN + CTC | 200 | ... | ... | ... |

## 4b. Khái quát hóa chéo (đã đo — model train trên dataset 1, test trên dataset 2)

| Model (train dataset 1) | Test dataset 2 char / exact |
|---|---|
| CNN v2 overfit | 10.4% / 0% |
| CRNN | 14.2% / 0% |

Nhận xét: cả hai model đều sụp hoàn toàn trên font chữ mới (Arial nét liền thay vì
chữ chấm) — chứng tỏ model đã khớp sâu vào phong cách font của dataset 1, không khái
quát hóa qua font khác. Đây chính là lý do phải train riêng trên dataset 2 (mục 5).

Điền số sau khi chạy xong 2 lệnh Colab ở mục 5, rồi so sánh chéo:
khả năng khái quát hóa = test(dataset 2) của model train trên dataset 1 và ngược lại
(tùy chọn, nếu còn quota Colab).

## 5. Lệnh Colab (mai chạy)

```bash
# Upload toàn bộ project + 2 file config mới lên Colab trước
# 1. Train CRNN trên dataset 2 (~15 phút GPU)
!python main.py --config config_syn_crnn.yaml train
# Tải về: models_synthetic_crnn/best_model.pt + training_curve.png + training_history.json

# 2. Train CNN-v2 trên dataset 2 (~15 phút GPU)
!python main.py --config config_syn_v2.yaml train
# Tải về: models_synthetic_v2/best_model.pt + training_curve.png + training_history.json
```

Đánh giá trên máy local sau khi tải file về:

```bash
python main.py evaluate -d data/synthetic/test --model models_synthetic_crnn/best_model.pt
python main.py evaluate -d data/synthetic/test --model models_synthetic_v2/best_model.pt
```
