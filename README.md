# XiangqiRecorder

Hệ thống tự động nhận diện quân cờ tướng từ thư mục ảnh, file video, webcam hoặc luồng IP Camera (RTSP/HTTP MJPEG) và xuất biên bản ván đấu chuẩn **ký hiệu cờ tướng Việt Nam** kèm công cụ quy đổi, đối chiếu **UCI**.

---

## Tính năng chính

- **Đa nền tảng & đa backend nhận diện (`recognition/`)**:
  - **PC / Server**: YOLO Ultralytics (`.pt`) và mạng tích chập bất biến xoay RIC-CNN PyTorch (`.pth`) kết hợp bộ đề xuất vùng `HoughCircles` hoặc `Ellipse`.
  - **Raspberry Pi 5 + Hailo-8L**: YOLO chạy trực tiếp trên NPU Hailo-8L (`.hef` qua `hailo_platform`) và RIC-CNN lượng tử hóa INT8 trên CPU ARM bằng ONNX Runtime (`.onnx`, không cần cài PyTorch).
  - Hỗ trợ chọn tường minh qua `--backend` lẫn tự nhận diện theo đuôi file (`.hef`, `.onnx`).
- **Tự động canh khung bàn cờ bằng 4 quân Xe (`--auto-init` / `xiangqi-auto-record`)**:
  - Quét khung hình độ phân giải cao bằng Sliding Window (`640×640`), khử trùng lặp IoU + gộp tâm, kiểm tra hình học tứ giác lồi của đúng 2 Xe Đỏ + 2 Xe Đen, tự động suy luận vùng ROI (hỗ trợ 3 chế độ `square-crop`, `letterbox`, `tight`), 4 góc bàn cờ, góc xoay camera (`0`, `90_cw`, `90_ccw`) và phía phe Đỏ (`red_at_bottom`).
- **Xử lý IP Camera độ trễ thấp (`pipeline/stream.py`)**:
  - `LatestFrameGrabber` chạy luồng nền xả buffer tránh hiện tượng trễ/nhảy cóc khung hình.
  - `BoardMotionGate` chỉ giám sát chuyển động bên trong tứ giác bàn cờ (đặc trưng LAB kháng bóng đổ), loại bỏ nhiễu từ tay/người đi lại bên ngoài khung bàn cờ và chỉ gọi AI khi bàn cờ vừa đứng yên.
- **Lõi suy luận nước đi & tự sửa lỗi (`board/`)**:
  - Chiếu Homography về lưới `9×10` (`800×900`), cơ chế ổn định khung hình, 4 cơ chế `auto_fix` bật/tắt độc lập (`fix_init_board`, `fix_missing_pieces`, `fix_wrong_label_move`, `fix_multi_move_recovery`) và chuyển đổi 2 chiều giữa biên bản tiếng Việt ↔ UCI.
- **Bộ công cụ đầy đủ (`preprocessing/`, `tools/`)**:
  - Hiệu chuẩn 4 góc trực quan lưu kèm `image_size` (tự động scale khi đổi độ phân giải), giả lập IP Camera MJPEG (`xiangqi-mock-cam`), đánh giá biên bản UCI (`xiangqi-eval`), kiểm thử hàng loạt theo YAML (`xiangqi-benchmark`), trích xuất cảnh tĩnh, cắt/nắn ảnh, tăng cường dữ liệu tổng hợp và đồng bộ nhãn.

---

## Cấu trúc thư mục dự án

```text
XiangqiRecorder/
├── pyproject.toml                       # Khai báo gói, optional dependencies & 7 lệnh CLI
├── README.md                            # Tài liệu tổng quan & bắt đầu nhanh
├── docs/                                # Tài liệu kỹ thuật chi tiết
│   ├── architecture.md                  # Kiến trúc hệ thống & cơ chế hoạt động
│   ├── user_guide.md                    # Hướng dẫn sử dụng CLI, cấu hình & xử lý sự cố
│   └── XiangqiRecorder_Full_Doc.md      # Bản gộp duy nhất phục vụ xuất PDF/Word
├── configs/                             # Cấu hình hệ thống, kịch bản & tọa độ góc
│   ├── default.yaml                     # Cấu hình mặc định (PC)
│   ├── pi5_hailo.yaml                   # Cấu hình mẫu cho Raspberry Pi 5 + Hailo-8L
│   ├── classes.txt                      # Danh sách 16 lớp YOLO (0..15)
│   ├── dataset.yaml                     # Cấu hình tập dữ liệu huấn luyện YOLO
│   ├── scenarios.example.yaml           # File mẫu kịch bản kiểm thử hàng loạt
│   ├── scenarios_*_rpi5.yaml            # Các bộ kịch bản benchmark trên Raspberry Pi 5
│   └── corners/                         # Các file JSON tọa độ 4 góc bàn cờ
├── src/xiangqi_recorder/                # Mã nguồn chính (chuẩn src-layout)
│   ├── __init__.py                      # Phiên bản gói (__version__ = "0.1.0")
│   ├── cli.py                           # CLI xiangqi-record & xiangqi-auto-record
│   ├── config.py                        # Đọc/ghi YAML & load_corners/save_corners (auto-scale)
│   ├── constants.py                     # Hằng số bàn cờ, tên lớp YOLO/RIC-CNN, auto_fix mặc định
│   ├── recognition/                     # Lõi nhận diện quân cờ
│   │   ├── base.py                      # Detection(NamedTuple) & PieceDetector(Protocol)
│   │   ├── __init__.py                  # Factory create_detector & chuẩn hóa backend
│   │   ├── yolo.py                      # YoloPieceDetector (Ultralytics .pt)
│   │   ├── yolo_hailo.py                # HailoYoloPieceDetector (HailoRT .hef)
│   │   ├── ric_cnn.py                   # RotInvConvNet & RicCnnPieceDetector (PyTorch .pth)
│   │   ├── ric_cnn_onnx.py              # RicCnnOnnxPieceDetector (ONNX Runtime INT8 .onnx)
│   │   └── proposals.py                 # HoughCircleProposal & EllipseProposal
│   ├── board/                           # Lõi hình học, luật, suy luận nước đi & ký hiệu
│   │   ├── geometry.py                  # order_points, Homography 800×900, map lưới 9×10
│   │   ├── rules.py                     # Bàn cờ khởi đầu 32 quân & kiểm tra hình học nước đi
│   │   ├── move_detector.py             # detect_moves_between_boards & logic auto_fix
│   │   ├── recorder.py                  # MoveRecorder (ổn định khung hình & xuất biên bản)
│   │   └── notation.py                  # Ký hiệu cờ tướng Việt Nam ↔ UCI & diff_uci_moves
│   ├── pipeline/                        # Luồng thực thi chính
│   │   ├── auto_init.py                 # Auto-Calibration 4 quân Xe, Sliding Window & ROI
│   │   ├── stream.py                    # LatestFrameGrabber & BoardMotionGate
│   │   ├── runner.py                    # run_recording_pipeline & run_auto_recording_pipeline
│   │   ├── live_runner.py               # Tiến trình độc lập xiangqi-live-test
│   │   └── visualizer.py                # HUD, cửa sổ chọn 4 góc, debug view & mask preview
│   ├── preprocessing/                   # Tiền xử lý & tạo dữ liệu huấn luyện
│   │   ├── static_scenes.py             # Trích xuất khung hình tĩnh (LAB kháng bóng đổ)
│   │   ├── crop.py                      # Cắt ảnh hàng loạt theo tỷ lệ cố định
│   │   ├── warp.py                      # Nắn phối cảnh bàn cờ về khung vuông
│   │   └── augmentation.py              # Tổng hợp dữ liệu YOLO nhân tạo
│   └── tools/                           # Công cụ dòng lệnh bổ trợ
│       ├── calibrate_board.py           # xiangqi-calibrate (hiệu chuẩn 4 góc & điểm neo)
│       ├── evaluate_log.py              # xiangqi-eval (so sánh biên bản với UCI chuẩn)
│       ├── mock_camera.py               # xiangqi-mock-cam (máy chủ IP Camera MJPEG Flask)
│       ├── run_scenarios.py             # xiangqi-benchmark (chạy kịch bản tự động hàng loạt)
│       ├── label_sync.py                # Tự động kế thừa nhãn LabelMe JSON
│       └── label_crop_adjust.py         # Quy đổi nhãn YOLO sau khi cắt vuông trung tâm
├── models/                              # Trọng số mô hình (.pt, .hef, .pth, .onnx)
│   ├── yolo/                            # yolo_best_v3.pt, yolo11m_chess_v1.3.hef, ...
│   └── ric_cnn/                         # best_model.pth, ric_cnn_int8.onnx
├── data/                                # Video gốc, tập ảnh thực nghiệm & UCI baseline
├── outputs/                             # Biên bản .txt và báo cáo benchmark đầu ra
└── tests/                               # Bộ kiểm thử pytest (121 test: 119 unit + 2 integration)
    ├── conftest.py                      # Fixture bàn cờ, Homography đơn vị & helper
    ├── unit/                            # 13 file unit test độc lập phần cứng
    └── integration/                     # 2 file integration test replay & UCI baseline
```

---

## Cài đặt môi trường

Yêu cầu hệ thống chung: **Python >= 3.11**.

### 1. Trên PC (Windows / Linux)

Tạo môi trường ảo và cài đặt gói ở chế độ phát triển kèm các nhóm phụ thuộc trong `pyproject.toml`:

```bash
# Tạo & kích hoạt môi trường ảo (Linux/macOS)
python3 -m venv .venv
source .venv/bin/activate

# Hoặc trên Windows PowerShell
python -m venv .venv
.venv\Scripts\Activate.ps1

# Cài đặt đầy đủ toàn bộ backend (YOLO, PyTorch RIC-CNN, ONNX, Flask Mock Camera) + công cụ dev/test
pip install -e ".[all,dev]"
```

Nếu chỉ cần từng nhóm tính năng riêng lẻ, bạn có thể cài chọn lọc theo `[project.optional-dependencies]` trong `pyproject.toml`:

| Nhóm extra | Thư viện đi kèm | Mục đích |
| :--- | :--- | :--- |
| *(mặc định)* | `numpy>=1.24`, `opencv-python>=4.8`, `pillow>=10.0`, `pyyaml>=6.0` | Lõi xử lý bàn cờ, pipeline, tiền xử lý |
| `yolo` | `ultralytics>=8.0` | Chạy YOLO `.pt` trên CPU/GPU |
| `cnn` | `torch>=2.0`, `torchvision>=0.15` | Chạy RIC-CNN `.pth` |
| `pi5` | `onnxruntime>=1.16` | Chạy RIC-CNN INT8 `.onnx` |
| `camera` | `flask>=3.0` | Chạy máy chủ camera giả lập `xiangqi-mock-cam` |
| `dev` | `pytest>=8.0`, `pytest-cov>=5.0`, `ruff>=0.6` | Kiểm thử và kiểm tra mã nguồn |
| `all` | Tổng hợp `yolo`, `cnn`, `pi5`, `camera` | Cài đủ toàn bộ trên PC |

### 2. Trên Raspberry Pi 5 + Hailo-8L

Trên Raspberry Pi OS (64-bit), thư viện `hailo_platform` (HailoRT) được phân phối qua gói hệ thống `python3-hailort` (không có trên PyPI). Vì vậy, môi trường ảo **bắt buộc** phải tạo kèm cờ `--system-site-packages` để Python trong venv nhìn thấy `hailo_platform`:

```bash
# 1. Đảm bảo đã cài driver & HailoRT từ kho gói Raspberry Pi OS
sudo apt update
sudo apt install -y hailo-all python3-hailort

# 2. Tạo môi trường ảo kế thừa gói hệ thống (BẮT BUỘC có --system-site-packages)
python3 -m venv --system-site-packages ~/venv_xiangqi
source ~/venv_xiangqi/bin/activate

# 3. Cài XiangqiRecorder cùng ONNX Runtime (nhẹ, không kéo theo PyTorch/Ultralytics)
cd ~/XiangqiRecorder
pip install -e ".[pi5]"

# 4. Kiểm tra nhanh HailoRT và ONNX Runtime
python -c "import hailo_platform, onnxruntime; print('HailoRT & ONNX Runtime OK')"
```

> **Lưu ý về trọng số mô hình**: File `.gitignore` bỏ qua các file trọng số `.pt`, `.pth`, `.onnx`. Hãy sao chép các file model tương ứng vào `models/yolo/` (ví dụ `models/yolo/yolo11m_chess_v1.3.hef`) và `models/ric_cnn/` (ví dụ `models/ric_cnn/ric_cnn_int8.onnx`) trước khi chạy.

---

## Bắt đầu nhanh (Quick Start)

### 1. Chạy trên PC với file góc có sẵn (`xiangqi-record`)

```bash
# Ghi biên bản từ thư mục ảnh hoặc video (mặc định đọc configs/default.yaml)
xiangqi-record --backend yolo \
  --source data/experiments/dataset_van_co_90_60_cropted \
  --corners configs/corners/board_corners_90_60_cropted.json \
  --orientation 90_cw --red-at-top \
  --log outputs/logs/bien_ban.txt
```

### 2. Tự động canh khung từ IP Camera bằng 4 quân Xe (`xiangqi-auto-record`)

```bash
# Bước 1 (tùy chọn): Bật IP Camera giả lập từ video có sẵn tại http://127.0.0.1:5000/video_feed
xiangqi-mock-cam --video data/raw_videos/90_60.mkv --port 5000

# Bước 2: Tự động canh khung 4 quân Xe + chạy MotionGate độ trễ thấp
xiangqi-auto-record --backend yolo \
  --source http://127.0.0.1:5000/video_feed \
  --log outputs/logs/live_game.txt
```

### 3. Chạy trên Raspberry Pi 5 + Hailo-8L

```bash
# YOLO Hailo-8L với file cấu hình mẫu (tự động canh khung + chạy headless --no-gui)
xiangqi-auto-record --config configs/pi5_hailo.yaml \
  --source http://<IP_CAMERA>:5000/video_feed \
  --log outputs/logs/pi5_hailo.txt --no-gui

# Hoặc chạy RIC-CNN ONNX INT8 (tự động chọn models/ric_cnn/ric_cnn_int8.onnx)
xiangqi-record --backend ric-cnn-onnx-hough \
  --source data/experiments/dataset_0_45_adjusted/images \
  --corners configs/corners/board_corners_0_45_adjusted_images.json \
  --orientation 0 --no-gui
```

### 4. Đánh giá biên bản và chạy kiểm thử

```bash
# So sánh file biên bản vừa ghi với chuỗi UCI chuẩn
xiangqi-eval --uci data/raw_videos/base_line_log/90_60_uci_log.txt \
  --log outputs/logs/bien_ban.txt

# Chạy toàn bộ 121 bài kiểm thử (unit + integration)
pytest -v
```

---

## Mục lục tài liệu chi tiết

| Tài liệu | Nội dung chính |
| :--- | :--- |
| [Kiến trúc & Cơ chế hoạt động (`docs/architecture.md`)](docs/architecture.md) | Sơ đồ luồng dữ liệu Mermaid, thiết kế 6 backend nhận diện, thuật toán Auto-Calibration 4 quân Xe, luồng IP Camera độ trễ thấp, Homography `9×10`, `MoveRecorder`, 4 cơ chế `auto_fix`, chuyển đổi VN ↔ UCI và tự động scale tọa độ góc theo độ phân giải. |
| [Hướng dẫn sử dụng chi tiết (`docs/user_guide.md`)](docs/user_guide.md) | Bảng tra cứu đầy đủ 7 lệnh CLI trong `pyproject.toml`, phím tắt GUI, hướng dẫn `default.yaml` / `pi5_hailo.yaml`, cách viết `scenarios*.yaml` cho `xiangqi-benchmark`, công cụ tiền xử lý & gán nhãn, và xử lý sự cố thường gặp. |
| [Bản tài liệu gộp đầy đủ (`docs/XiangqiRecorder_Full_Doc.md`)](docs/XiangqiRecorder_Full_Doc.md) | Phiên bản gộp duy nhất toàn bộ tài liệu (Tổng quan + Kiến trúc + Hướng dẫn sử dụng), sẵn sàng xuất sang PDF hoặc Word bằng Pandoc / PyCharm. |
