`# CHƯƠNG 2: XÂY DỰNG CHƯƠNG TRÌNH

## 2.1. Phát biểu bài toán

### 2.1.1. Đầu vào – đầu ra

Bài toán nhận dạng captcha chữ được phát biểu cụ thể như sau:

- **Đầu vào**: Một ảnh captcha màu, có kích thước 160 × 60 pixel. Ảnh chứa đúng 5 ký
  tự chữ thường (từ a đến z, tổng cộng 26 ký tự) được viết liền nhau trên một dòng.
- **Đầu ra**: Chuỗi 5 ký tự tương ứng có trong ảnh. Ví dụ: ảnh `aaauq.png` cho ra
  chuỗi dự đoán là `"aaauq"`.

Đặc điểm nhãn: Nhãn của ảnh được trích xuất trực tiếp từ tên file (sau khi loại bỏ
phần mở rộng `.png`). Ví dụ: file `aabos.png` có nhãn tự động là `"aabos"`. Phương
pháp này cho phép gán nhãn tự động mà không tốn chi phí nhân công, tạo điều kiện thuận
lợi cho việc mở rộng quy mô tập dữ liệu.

### 2.1.2. Đặc điểm dữ liệu và khó khăn

Bộ dữ liệu bao gồm 5000 ảnh huấn luyện (train) và 500 ảnh kiểm thử (test). Tập test
được giữ hoàn toàn độc lập và mô hình không được tiếp xúc trong quá trình huấn luyện.
Khảo sát dữ liệu cho thấy ba thách thức chính:

1. **Chữ dạng chấm (dotted font)**: Mỗi ký tự không được vẽ bằng nét liền mà cấu thành
   từ một tập hợp các chấm rời rạc, làm đứt gãy tính liên tục của biên ký tự.
2. **Đường gạch ngang (strike-through)**: Một đường kẻ mảnh chạy ngang qua giữa ảnh và
   cắt qua thân các ký tự, đóng vai trò là nhiễu có cấu trúc. Vị trí của đường gạch
   thay đổi linh hoạt theo từng ảnh (thường dao động ở hàng pixel 28–48 trên tổng chiều
   cao 60 pixel), do đó không thể loại bỏ bằng phương pháp cắt dải ngang cố định.
3. **Độ tương phản thấp**: Nền ảnh có màu xám sáng (giá trị pixel ~210–250), trong khi
   chữ có màu xám tối hơn (~90–200).

### 2.1.3. Mô hình hóa bài toán

Do đặc điểm 5 ký tự xếp liền nhau theo chiều ngang và thường xuyên bị đường gạch ngang
cắt dở, đề tài lựa chọn mô hình hóa bài toán dưới dạng **gán nhãn chuỗi (sequence
labeling)**. Cụ thể, ảnh được xem như một dãy các đặc trưng theo chiều ngang; hệ thống
sử dụng mạng nơ-ron hồi quy để đọc toàn bộ dãy, kết hợp ngữ cảnh từ hai phía, và cuối
cùng căn chỉnh với nhãn thực tế bằng hàm mất mát CTC (Connectionist Temporal
Classification). Mô hình đáp ứng trọn vẹn cách tiếp cận này là CRNN, được trình bày
chi tiết tại mục 2.2.

## 2.2. Mô hình CRNN + CTC

### 2.2.1. Định danh mô hình

Mô hình được sử dụng là **CRNN (Convolutional Recurrent Neural Network)** dựa trên
kiến trúc của Shi và cộng sự (2016). Đây là mạng lai ba tầng chuyên dụng cho bài toán
nhận dạng chuỗi ký tự trong ảnh (OCR, biển số xe, chữ viết tay). Cấu trúc bao gồm:

1. **Phần tích chập (kiểu VGG)**: Trích xuất đặc trưng bằng các khối CNN xếp chồng
   (Conv–BN–ReLU–Pool) với số kênh tăng dần 32 → 64 → 128 → 256 có kèm pooling, bổ
   sung khối 512 kênh không pooling để bảo toàn độ phân giải vị trí.
2. **Phần hồi quy (BiLSTM)**: Hai lớp LSTM hai chiều (Bidirectional LSTM) đọc dãy đặc
   trưng theo cả hai hướng.
3. **Lớp phiên mã (CTC)**: Căn chỉnh dãy dự đoán với nhãn thực tế.

Phần CNN đóng vai trò như "mắt" để quan sát, nhưng tổng thể kiến trúc CRNN thực thi
bài toán gán nhãn chuỗi (sequence labeling), khác biệt hoàn toàn với các mô hình phân
loại (classifier) thuần túy hay mô hình phát hiện đối tượng (detector) như YOLO. Mô
hình được cài đặt tại `src/model_crnn.py` và kích hoạt thông qua tham số `model.arch:
crnn` trong file `config.yaml`.

### 2.2.2. Ý tưởng tổng thể

Mô hình CRNN mô phỏng trực tiếp quá trình con người đọc văn bản:

- **Mắt (CNN)**: Quét ảnh từ trái sang phải để tạo thành một dãy các đặc trưng.
- **Trí nhớ (BiLSTM)**: Kết hợp ngữ cảnh trước và sau để suy luận từng ký tự.
- **Luật căn chỉnh (CTC)**: Tự động học vị trí của mỗi ký tự trong dãy mà không yêu cầu
  gán nhãn vị trí thủ công.

### 2.2.3. Khối CNN và khung chuỗi (Sequence Framing)

Mạng CNN trích xuất đặc trưng, sau đó đi qua lớp `AdaptiveAvgPool2d((1, 10))` để gộp
theo chiều cao, tạo tensor kích thước (B, 512, 10). Tensor này được chuyển thành chuỗi
gồm 10 bước thời gian, mỗi bước là một vector 512 chiều:

```
Ảnh 1 × 60 × 160  →  Đặc trưng 512 × 3 × 10  →  Chuỗi (B, T=10, 512)
```

Mỗi bước thời gian đại diện cho một dải dọc rộng ~16 pixel trên ảnh gốc — đủ hẹp để
phân tách các ký tự, nhưng đủ rộng để chứa các chấm tạo nên chữ và đoạn gạch ngang đi
qua. Ý nghĩa các thành phần:

- **Conv2d 3×3**: Trích xuất đặc trưng cục bộ (chấm, nét, góc); tầng càng sâu, mức độ
  trừu tượng càng cao.
- **BatchNorm2d**: Ổn định phân bố giá trị kích hoạt, giúp mạng hội tụ nhanh hơn.
- **ReLU**: Hàm kích hoạt phi tuyến, tránh hiện tượng triệt tiêu gradient.
- **MaxPool2d(2)**: Giảm một nửa kích thước không gian, tăng tính bất biến với các
  phép dịch chuyển nhỏ.

### 2.2.4. Mạng hồi quy hai chiều BiLSTM

Chuỗi 10 vector được đưa qua LSTM 2 lớp, 2 chiều (mỗi chiều 256 đơn vị ẩn, ghép lại
thành 512 chiều), rồi qua lớp Linear ánh xạ ra 27 lớp (26 ký tự và 1 ký tự blank của
CTC), áp `log_softmax`. Đầu ra có dạng (T=10, B, 27).

Lý do dùng mạng hai chiều: các ký tự bị gạch cắt dở thường chỉ nhận dạng được nhờ ngữ
cảnh lân cận — chiều thuận mang thông tin các ký tự bên trái, chiều ngược mang thông
tin bên phải. Ví dụ: chữ `x` bị gạch đè mờ một nửa vẫn đoán đúng nhờ ngữ cảnh các ký
tự xung quanh.

### 2.2.5. Hàm mất mát CTC và ký tự blank

Khó khăn lớn nhất là nhãn chỉ có 5 ký tự nhưng hệ thống không biết mỗi ký tự nằm ở
bước thời gian nào trong 10 bước. CTC giải quyết bằng cách cộng dồn xác suất trên mọi
cách căn chỉnh khả thi, thay vì ép một căn chỉnh cố định. Hai quy ước cốt lõi:

1. **Ký tự blank** (chỉ số 26): bước thời gian không chứa ký tự nào thì dự đoán blank.
   Ví dụ dãy 10 bước `a a - b - - c c - -` được mã hóa thành chuỗi `"abc"`.
2. **Luật gộp (collapse)**: gộp các dự đoán lặp liên tiếp rồi bỏ blank. Ví dụ dãy
   `a a - a - b b - - -` gộp thành `a-a-b`, bỏ blank còn `"aab"`. Nhờ blank, CTC phân
   biệt `"aa"` (hai chữ a thật: `a a - a`) với `"a"` (một chữ a kéo dài: `a a a a`).

Khi huấn luyện, `CTCLoss` nhận `log_probs` (10, B, 27), nhãn nối [B×5],
`input_lengths = 10` và `target_lengths = 5`. Khi suy luận, dùng **greedy decode**: lấy
`argmax` mỗi bước, áp luật gộp, cắt/pad về đúng 5 ký tự, cho tensor (B, 5) dùng chung
cho đánh giá, dự đoán và GUI.

## 2.3. Tiền xử lý ảnh

Quy trình tại `src/preprocessing.py` (cấu hình trong `config.yaml`) gồm:

1. **Xám hóa**: chuyển ảnh màu sang ảnh xám (`grayscale: true`).
2. **Nhị phân hóa**: ngưỡng cố định 200 (pixel ≥ 200 → trắng, ngược lại → đen). Nền
   chiếm ~99% pixel nên Otsu chọn sai ngưỡng (~250); ngưỡng cố định tách tốt chữ xám
   (90–200) khỏi nền (210–250).
3. **Resize và chuẩn hóa**: về 160 × 60 bằng INTER_AREA, chia 255 về [0, 1], thêm chiều
   kênh cho phù hợp đầu vào CNN.

Mã nguồn có tùy chọn `remove_line` khử gạch ngang bằng hình thái học, nhưng pipeline
chính dùng ảnh gốc vì thực nghiệm cho thấy CRNN chịu nhiễu gạch tốt mà không cần khử.

## 2.4. Huấn luyện

Cấu hình tại `src/train.py`:

- **Siêu tham số**: batch size 32; optimizer AdamW (learning rate 0.001, weight decay
  0.0001, amsgrad); scheduler `ReduceLROnPlateau` (patience=3, factor=0.5) giảm một nửa
  learning rate khi char accuracy validation đứng yên 3 epoch.
- **Hàm mất mát**: `CTCLoss` (`blank=26`, `zero_infinity=True`).
- **Chia dữ liệu**: ngẫu nhiên 90% train / 10% validation (`val_split: 0.1`, `seed: 42`
  cố định để nhất quán giữa các lần chạy); tập test 500 ảnh hoàn toàn tách biệt.
- **Checkpoint**: trọng số tốt nhất lưu tại `models/best_model.pt`, kèm `arch`, bảng
  ký tự, `label_len` và cấu hình tiền xử lý; khi nạp, CLI/GUI tự khôi phục kiến trúc mà
  không cần khai báo lại.
- **Lịch sử và biểu đồ**: mỗi epoch ghi loss, char_acc, exact_acc vào
  `models/training_history.json` và vẽ lại `models/training_curve.png` qua module
  `src/curve.py` (dùng chung cho CLI và GUI); cờ `--resume` cho phép train tiếp và nối
  tiếp lịch sử cũ.

## 2.5. Độ đo đánh giá

- **Char accuracy**: tỷ lệ ký tự đoán đúng trên tổng số ký tự — dùng để chọn checkpoint
  và điều chỉnh learning rate.
- **Exact match accuracy**: tỷ lệ ảnh đoán đúng cả 5 ký tự — tiêu chí khắt khe nhất,
  phản ánh đúng mục tiêu "giải được mã captcha".
- Quan hệ gần đúng: `exact ≈ char^5` (char 0.95 → exact ~0.77); muốn exact cao thì char
  phải vượt 0.9. Đánh giá cuối bằng `python main.py evaluate` trên 500 ảnh test.

## 2.6. Cấu trúc mã nguồn chương trình

### 2.6.1. Cấu trúc thư mục

```
Project_capcha/
├── main.py                  # CLI: train / predict / evaluate / split / gui
├── config.yaml              # Mọi cấu hình (arch: crnn, tiền xử lý, train...)
├── requirements.txt
├── ui/main_window.ui        # Giao diện Qt Designer
├── scripts/
│   ├── split_data.py            # Chia raw/ -> train/val/test
│   └── generate_synthetic_data.py  # Sinh captcha giả thử pipeline
├── models/                  # Checkpoint CRNN + lịch sử + biểu đồ
└── src/
    ├── config.py            # Đọc, validate config.yaml
    ├── dataset.py           # Nhãn từ tên file -> tensor [5]
    ├── preprocessing.py     # Xám, binarize, resize, chuẩn hóa
    ├── model_crnn.py        # CRNN (CNN + BiLSTM + CTC) + greedy decode
    ├── curve.py             # Lịch sử JSON + biểu đồ PNG
    ├── train.py             # Vòng lặp train CTC, validation, checkpoint
    ├── predict.py           # Nạp model (tự nhận arch) + dự đoán
    ├── evaluate.py          # Đánh giá char/exact trên tập test
    ├── gui_qt.py            # App desktop PyQt6 (2 tab)
    └── utils.py             # Encode/decode ký tự, tính accuracy
```

(Ghi chú: repo còn lưu một số file CNN đời cũ như `src/model.py` phục vụ đối chứng;
chúng nằm ngoài phạm vi mô hình chính của đề tài.)

### 2.6.2. Chức năng từng module

| Module | Chức năng chính |
|---|---|
| `main.py` | CLI dùng `argparse`: `train` (`--epochs`, `--batch-size`, `--lr`, `--resume`), `predict` (`-i`, `-d`), `evaluate` (`-d`), `split`, `gui`; không tham số thì mở GUI. |
| `config.yaml` | Cấu hình trung tâm: đường dẫn dữ liệu, 160×60, grayscale, ngưỡng 200, `alphabet a–z`, `label_len 5`, `arch: crnn`, optimizer, batch, lr, epochs, `val_split`, nơi lưu checkpoint. |
| `src/config.py` | Tải YAML, validate (alphabet không trùng, label_len dương), tạo thư mục. |
| `src/dataset.py` | `CaptchaDataset`: duyệt ảnh, lấy nhãn từ tên file, bỏ ảnh nhãn sai độ dài/ký tự lạ, encode nhãn thành tensor 0–25. |
| `src/preprocessing.py` | `preprocess_image`: xám → binarize → resize → /255. |
| `src/model_crnn.py` | Kiến trúc CRNN; `predict()` greedy decode về (B, 5); `build_crnn(cfg)` khởi tạo theo config. |
| `src/curve.py` | `append_history`/`load_history` (JSON) + `plot_history` (3 đường loss/char/exact, 2 trục). |
| `src/train.py` | Vòng lặp train với `CTCLoss`; `evaluate_loader()` trả (char_acc, exact_acc); `save_checkpoint()` kèm `arch`. |
| `src/predict.py` | `load_model()` tự khôi phục `arch` từ checkpoint; dự đoán 1 ảnh/cả thư mục; hỗ trợ TTA (dịch ±1px). |
| `src/evaluate.py` | Đánh giá và in char/exact ra console. |
| `src/gui_qt.py` | `CaptchaWindow`: tab Nhận dạng (confidence = trung bình xác suất các ký tự sau khi bỏ blank/lặp) và tab Huấn luyện (chỉ hỗ trợ CNN; với CRNN hiển thị hướng dẫn dùng CLI). |

### 2.6.3. Luồng hoạt động

**Huấn luyện** (CLI trên Colab GPU): đọc `config.yaml` → `load_config()` →
`CaptchaDataset` → `preprocess_image()` → chia train/val 90/10 → DataLoader →
CRNN + CTCLoss + AdamW + ReduceLROnPlateau; mỗi epoch forward → loss → backward →
step, đánh giá bằng `evaluate_loader()` (greedy decode), lưu checkpoint nếu tốt hơn,
ghi JSON và vẽ lại biểu đồ.

**Dự đoán**: ảnh → `preprocess_image()` → tensor [1,1,60,160] → `CRNN.predict()`
(greedy CTC decode) → chuỗi 5 ký tự + confidence trên GUI.

## 2.7. Không gian trạng thái và giải thích ý nghĩa

- **Không gian đầu vào**: mỗi ảnh là một điểm trong không gian 60 × 160 pixel × 256
  mức xám. CNN xử lý hiệu quả nhờ tính cục bộ và chia sẻ tham số của phép tích chập
  trên cấu trúc "chữ tối – nền sáng".
- **Không gian đặc trưng – thời gian**: CNN nén ảnh thành chuỗi 10 vector 512 chiều
  (10 trạng thái thời gian); BiLSTM bổ sung ngữ cảnh hai phía cho mỗi trạng thái trước
  khi quyết định, giúp nhận ra cả ký tự bị gạch làm biến dạng.
- **Không gian nhãn**: tổng `26^5 = 11.881.376` chuỗi khả thi. CRNN mở rộng mỗi bước
  thời gian thành 27 lớp (thêm blank) rồi dùng luật gộp CTC thu về đúng 5 ký tự, tự học
  vị trí mà không cần nhãn vị trí.
- **Trạng thái chương trình**: gồm `config.yaml`, trọng số (`best_model.pt`),
  lịch sử train (JSON + PNG) và ảnh đang xử lý trên GUI.

## 2.8. Giao diện chương trình (GUI)

App desktop PyQt6 (theme tối, form từ `ui/main_window.ui`), lớp `CaptchaWindow` gồm 2
tab:

- **Tab Nhận dạng**: kéo–thả ảnh (hoặc *Chọn ảnh…*), nút **Nhận dạng** trả chuỗi 5 ký
  tự + confidence (trung bình xác suất các ký tự sau khi bỏ blank/lặp; xanh > 60%,
  vàng nếu thấp). Nút **Chọn thư mục…** dự đoán hàng loạt dạng bảng File – Dự đoán.
- **Tab Huấn luyện**: nhập Epochs/Batch/LR, **Bắt đầu/Dừng** (chạy `QThread` không treo
  giao diện), progress bar, log realtime (loss, char_acc, exact_acc). Biểu đồ huấn
  luyện được lưu/cập nhật vào file `models/training_curve.png` sau mỗi epoch. Tab này
  chỉ hỗ trợ CNN; với CRNN, app hiển thị thông báo hướng dẫn train bằng CLI.

## 2.9. Kết quả thực nghiệm

Môi trường: Python 3.14, PyTorch 2.14, OpenCV, PyQt6; train trên Colab GPU, đánh giá
trên CPU local. Dữ liệu: 5000 ảnh train (tách 500 val, seed 42), 500 ảnh test tách biệt.
Kết quả CRNN sau 200 epoch:

| Tập dữ liệu | Số ảnh | Char accuracy | Exact match |
|---|---|---|---|
| Train | 5000 | 98.87% | 98.0% (4900 ảnh) |
| Validation | 500 | 95.6% | ~89% |
| Test | 500 | 94.56% | 86.4% (432 ảnh) |

Nhận xét:

1. **Hội tụ nhanh**: val char vượt 0.9 chỉ sau ~6 epoch, tốt nhất 0.956 ở epoch 21 —
   nhờ ngữ cảnh BiLSTM và căn chỉnh mềm của CTC.
2. **Khái quát hóa tốt**: chênh train–test nhỏ (98.9% so với 94.6% char), chứng tỏ mô
   hình đã học cách đọc chữ nhiễu thay vì học thuộc.
3. **Ngữ cảnh bù lỗi**: theo giả thiết độc lập, exact kỳ vọng `0.9456^5 ≈ 0.756`,
   nhưng thực tế đạt 0.864 — lỗi các vị trí không độc lập mà được CTC và BiLSTM bù trừ
   cho nhau, đúng triết lý thiết kế của mô hình.
