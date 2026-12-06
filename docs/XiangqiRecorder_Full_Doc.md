---
title: "XiangqiRecorder — Tài liệu kỹ thuật & Hướng dẫn sử dụng"
subtitle: "Hệ thống tự động nhận diện quân cờ tướng và ghi biên bản ván đấu (PC & Raspberry Pi 5 / Hailo-8L)"
lang: vi
---

# Mục lục tổng hợp

- [Phần I. Tổng quan và Bắt đầu nhanh](#phần-i-tổng-quan-và-bắt-đầu-nhanh)
  - [1. Tính năng chính](#1-tính-năng-chính)
  - [2. Cấu trúc thư mục dự án](#2-cấu-trúc-thư-mục-dự-án)
  - [3. Cài đặt môi trường (PC và Raspberry Pi 5 / Hailo-8L)](#3-cài-đặt-môi-trường-pc-và-raspberry-pi-5-hailo-8l)
  - [4. Bắt đầu nhanh (Quick Start)](#4-bắt-đầu-nhanh-quick-start)
- [Phần II. Kiến trúc và Cơ chế hoạt động](#phần-ii-kiến-trúc-và-cơ-chế-hoạt-động)
  - [1. Kiến trúc tổng thể và Luồng dữ liệu](#1-kiến-trúc-tổng-thể-và-luồng-dữ-liệu)
  - [2. Khối Nhận diện quân cờ (`recognition/`)](#2-khối-nhận-diện-quân-cờ-recognition)
  - [3. Tự động canh khung bàn cờ (`pipeline/auto_init.py`)](#3-tự-động-canh-khung-bàn-cờ-pipelineauto_initpy)
  - [4. Luồng IP Camera độ trễ thấp (`pipeline/stream.py`)](#4-luồng-ip-camera-độ-trễ-thấp-pipelinestreampy)
  - [5. Lõi bàn cờ và Suy luận nước đi (`board/`)](#5-lõi-bàn-cờ-và-suy-luận-nước-đi-board)
  - [6. Quản lý tọa độ 4 góc bàn cờ theo độ phân giải (`config.py`)](#6-quản-lý-tọa-độ-4-góc-bàn-cờ-theo-độ-phân-giải-configpy)
- [Phần III. Hướng dẫn sử dụng chi tiết](#phần-iii-hướng-dẫn-sử-dụng-chi-tiết)
  - [1. Danh mục 7 lệnh CLI trong `pyproject.toml`](#1-danh-mục-7-lệnh-cli-trong-pyprojecttoml)
  - [2. Tra cứu chi tiết từng lệnh CLI và ví dụ thực tế](#2-tra-cứu-chi-tiết-từng-lệnh-cli-và-ví-dụ-thực-tế)
  - [3. Hướng dẫn cấu hình YAML và kịch bản benchmark](#3-hướng-dẫn-cấu-hình-yaml-và-kịch-bản-benchmark)
  - [4. Công cụ tiền xử lý (`preprocessing/`) và Hỗ trợ nhãn (`tools/`)](#4-công-cụ-tiền-xử-lý-preprocessing-và-hỗ-trợ-nhãn-tools)
  - [5. Xử lý sự cố thường gặp (Troubleshooting) và Kiểm thử `pytest`](#5-xử-lý-sự-cố-thường-gặp-troubleshooting-và-kiểm-thử-pytest)

> **Gợi ý xuất PDF / Word bằng Pandoc**:
> ```bash
> pandoc docs/XiangqiRecorder_Full_Doc.md -o XiangqiRecorder_Doc.docx --toc
> # Hoặc xuất PDF (cần XeLaTeX hỗ trợ tiếng Việt):
> pandoc docs/XiangqiRecorder_Full_Doc.md -o XiangqiRecorder_Doc.pdf --pdf-engine=xelatex --toc
> ```

---

# Phần I. Tổng quan và Bắt đầu nhanh

**XiangqiRecorder** (`v0.1.0`) là hệ thống tự động nhận diện quân cờ tướng từ thư mục ảnh, file video, webcam hoặc luồng IP Camera (RTSP/HTTP MJPEG) và xuất biên bản ván đấu chuẩn **ký hiệu cờ tướng Việt Nam** kèm công cụ quy đổi, đối chiếu **UCI**.

## 1. Tính năng chính

- **Đa nền tảng & đa backend nhận diện (`recognition/`)**:
  - **PC / Server**: YOLO Ultralytics (`.pt`) và mạng tích chập bất biến xoay RIC-CNN PyTorch (`.pth`) kết hợp bộ đề xuất vùng `HoughCircles` hoặc `Ellipse`.
  - **Raspberry Pi 5 + Hailo-8L**: YOLO chạy trực tiếp trên NPU Hailo-8L (`.hef` qua `hailo_platform`) và RIC-CNN lượng tử hóa INT8 trên CPU ARM bằng ONNX Runtime (`.onnx`, không cần cài PyTorch).
  - Hỗ trợ chọn tường minh qua `--backend` lẫn tự nhận diện theo đuôi file (`.hef`, `.onnx`).
- **Tự động canh khung bàn cờ bằng 4 quân Xe (`--auto-init` / `xiangqi-auto-record`)**:
  - Quét khung hình độ phân giải cao bằng Sliding Window (`640×640`), khử trùng lặp IoU + gộp tâm, kiểm tra hình học tứ giác lồi của đúng 2 Xe Đỏ + 2 Xe Đen, tự động suy luận vùng ROI (`square-crop`, `letterbox`, `tight`), 4 góc bàn cờ, góc xoay camera (`0`, `90_cw`, `90_ccw`) và phía phe Đỏ (`red_at_bottom`).
- **Xử lý IP Camera độ trễ thấp (`pipeline/stream.py`)**:
  - `LatestFrameGrabber` chạy luồng nền xả buffer tránh hiện tượng trễ/nhảy cóc khung hình.
  - `BoardMotionGate` chỉ giám sát chuyển động bên trong tứ giác bàn cờ (đặc trưng LAB kháng bóng đổ), loại bỏ nhiễu từ tay/người đi lại bên ngoài khung bàn cờ và chỉ gọi AI khi bàn cờ vừa đứng yên.
- **Lõi suy luận nước đi & tự sửa lỗi (`board/`)**:
  - Chiếu Homography về lưới `9×10` (`800×900`), cơ chế ổn định khung hình, 4 cơ chế `auto_fix` bật/tắt độc lập (`fix_init_board`, `fix_missing_pieces`, `fix_wrong_label_move`, `fix_multi_move_recovery`) và chuyển đổi 2 chiều giữa biên bản tiếng Việt ↔ UCI.
- **Bộ công cụ đầy đủ (`preprocessing/`, `tools/`)**:
  - Hiệu chuẩn 4 góc trực quan lưu kèm `image_size` (tự động scale khi đổi độ phân giải), giả lập IP Camera MJPEG (`xiangqi-mock-cam`), đánh giá biên bản UCI (`xiangqi-eval`), kiểm thử hàng loạt theo YAML (`xiangqi-benchmark`), trích xuất cảnh tĩnh, cắt/nắn ảnh, tăng cường dữ liệu tổng hợp và đồng bộ nhãn.

## 2. Cấu trúc thư mục dự án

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
├── data/                                # Video gốc, tập ảnh thực nghiệm & UCI baseline
├── outputs/                             # Biên bản .txt và báo cáo benchmark đầu ra
└── tests/                               # Bộ kiểm thử pytest (121 test: 119 unit + 2 integration)
```

## 3. Cài đặt môi trường (PC và Raspberry Pi 5 / Hailo-8L)

Yêu cầu hệ thống chung: **Python >= 3.11**.

### 3.1. Trên PC (Windows / Linux)

```bash
# Tạo & kích hoạt môi trường ảo (Linux/macOS)
python3 -m venv .venv
source .venv/bin/activate

# Hoặc trên Windows PowerShell
python -m venv .venv
.venv\Scripts\Activate.ps1

# Cài đặt đầy đủ toàn bộ backend (YOLO, PyTorch RIC-CNN, ONNX, Flask Mock Camera) + dev/test
pip install -e ".[all,dev]"
```

| Nhóm extra | Thư viện đi kèm | Mục đích |
| :--- | :--- | :--- |
| *(mặc định)* | `numpy>=1.24`, `opencv-python>=4.8`, `pillow>=10.0`, `pyyaml>=6.0` | Lõi xử lý bàn cờ, pipeline, tiền xử lý |
| `yolo` | `ultralytics>=8.0` | Chạy YOLO `.pt` trên CPU/GPU |
| `cnn` | `torch>=2.0`, `torchvision>=0.15` | Chạy RIC-CNN `.pth` |
| `pi5` | `onnxruntime>=1.16` | Chạy RIC-CNN INT8 `.onnx` |
| `camera` | `flask>=3.0` | Chạy máy chủ camera giả lập `xiangqi-mock-cam` |
| `dev` | `pytest>=8.0`, `pytest-cov>=5.0`, `ruff>=0.6` | Kiểm thử và kiểm tra mã nguồn |
| `all` | Tổng hợp `yolo`, `cnn`, `pi5`, `camera` | Cài đủ toàn bộ trên PC |

### 3.2. Trên Raspberry Pi 5 + Hailo-8L

Thư viện `hailo_platform` (HailoRT) được phân phối qua gói hệ thống `python3-hailort` (không có trên PyPI), nên môi trường ảo **bắt buộc** phải dùng cờ `--system-site-packages`:

```bash
# 1. Cài driver & HailoRT từ kho gói Raspberry Pi OS
sudo apt update
sudo apt install -y hailo-all python3-hailort

# 2. Tạo môi trường ảo kế thừa gói hệ thống (BẮT BUỘC có --system-site-packages)
python3 -m venv --system-site-packages ~/venv_xiangqi
source ~/venv_xiangqi/bin/activate

# 3. Cài XiangqiRecorder cùng ONNX Runtime (không cần PyTorch/Ultralytics)
cd ~/XiangqiRecorder
pip install -e ".[pi5]"

# 4. Kiểm tra HailoRT và ONNX Runtime
python -c "import hailo_platform, onnxruntime; print('HailoRT & ONNX Runtime OK')"
```

## 4. Bắt đầu nhanh (Quick Start)

```bash
# 1. PC: Ghi biên bản từ tập ảnh với file góc có sẵn
xiangqi-record --backend yolo \
  --source data/experiments/dataset_van_co_90_60_cropted \
  --corners configs/corners/board_corners_90_60_cropted.json \
  --orientation 90_cw --red-at-top \
  --log outputs/logs/bien_ban.txt

# 2. PC: Tự động canh khung 4 quân Xe từ IP Camera giả lập
xiangqi-mock-cam --video data/raw_videos/90_60.mkv --port 5000
xiangqi-auto-record --backend yolo --source http://127.0.0.1:5000/video_feed

# 3. Raspberry Pi 5 + Hailo-8L (headless --no-gui)
xiangqi-auto-record --config configs/pi5_hailo.yaml \
  --source http://<IP_CAMERA>:5000/video_feed --no-gui

# 4. Đánh giá biên bản và chạy kiểm thử
xiangqi-eval --uci data/raw_videos/base_line_log/90_60_uci_log.txt \
  --log outputs/logs/bien_ban.txt
pytest -v
```

---

# Phần II. Kiến trúc và Cơ chế hoạt động

## 1. Kiến trúc tổng thể và Luồng dữ liệu

Hệ thống tách biệt rõ 4 tầng trách nhiệm: **Đọc luồng & Chuẩn hóa ROI** (`pipeline/`), **Nhận diện quân cờ** (`recognition/`), **Hình học bàn cờ & Suy luận nước đi** (`board/`), và **Đánh giá / Đóng gói kết quả** (`tools/`).

```mermaid
flowchart TD
    SRC["Nguồn đầu vào (Thư mục ảnh / Video / Webcam / IP Camera RTSP-HTTP)"] --> MODE{"Chế độ khởi tạo"}

    MODE -->|"--corners (Thủ công)"| CORNERS["load_corners() (config.py)<br/>Tự động scale theo image_size"]
    MODE -->|"--auto-init (Tự động 4 Xe)"| AUTOINIT["run_auto_calibration_loop() (auto_init.py)<br/>Sliding Window 640×640 + Kiểm tra 4 Xe"]

    AUTOINIT -->|"Khóa ROI, roi_padding, roi_corners,<br/>orientation, red_at_bottom"| ROI["apply_roi_transform()<br/>Cắt ROI + đệm viền 1:1"]
    CORNERS --> STREAM_CHK{"Nguồn trực tiếp /<br/>--use-grabber?"}
    ROI --> STREAM_CHK

    STREAM_CHK -->|"Có"| GRAB["LatestFrameGrabber (stream.py)<br/>Luồng nền xả buffer, giữ 1 frame mới nhất"]
    STREAM_CHK -->|"Không"| SEQ["Đọc tuần tự từng khung hình"]

    GRAB --> GATE_CHK{"Bật BoardMotionGate?"}
    SEQ --> GATE_CHK

    GATE_CHK -->|"Có (Mặc định cho live)"| GATE["BoardMotionGate (stream.py)<br/>Warp nội bàn cờ 180×200 + LAB kháng bóng đổ"]
    GATE -->|"IDLE / MOVING / SETTLING"| UI_ONLY["Cập nhật GUI/Overlay (Bỏ qua AI)"]
    GATE -->|"INIT / DETECT / Heartbeat"| DET

    GATE_CHK -->|"Không (--no-motion-gate)"| DET["PieceDetector.detect(frame) (recognition/)<br/>YOLO / YOLO-Hailo / RIC-CNN / RIC-CNN-ONNX"]

    DET --> GEO["map_detections_to_grid() (geometry.py)<br/>Homography 800×900 → Ma trận lưới 9×10"]
    GEO --> REC["MoveRecorder.update() (recorder.py)<br/>Ổn định khung hình + detect_moves_between_boards() + 4 auto_fix"]
    REC --> LOG["Biên bản tiếng Việt (.txt)<br/>(Kèm [GHI BÙ], [SỬA NHÃN])"]
    LOG --> EVAL["log_to_uci() & diff_uci_moves() (notation.py / evaluate_log.py)<br/>Đánh giá độ chính xác UCI"]
```

### Trình tự tương tác trên luồng IP Camera (`xiangqi-auto-record`)

```mermaid
sequenceDiagram
    participant Cam as IP Camera / Mock Cam
    participant Grab as LatestFrameGrabber
    participant Init as auto_init.py
    participant Gate as BoardMotionGate
    participant Det as PieceDetector
    participant Rec as MoveRecorder

    Cam->>Grab: Đẩy khung hình liên tục (RTSP/MJPEG)
    Note over Grab: Luồng nền liên tục ghi đè khung cũ,<br/>tránh tích tụ buffer TCP/FFmpeg

    loop Cho đến khi đủ 2 Xe Đỏ + 2 Xe Đen hợp lệ
        Grab->>Init: read() lấy khung hình mới nhất
        Init->>Det: detect(tile) trên từng ô 640×640
        Det-->>Init: Danh sách Detection cục bộ
        Init->>Init: Quy đổi tọa độ + deduplicate + kiểm tra tứ giác lồi
    end
    Note over Init: Khóa cố định ROI, roi_corners,<br/>orientation, red_at_bottom

    loop Vòng lặp ghi biên bản
        Grab->>Gate: Khung hình sau apply_roi_transform()
        Gate->>Gate: Warp nội bàn cờ (180×200) → đặc trưng LAB
        alt Đang có tay/quân di chuyển hoặc đứng yên không đổi
            Gate-->>Grab: should_detect = False (Giữ UI mượt, không gọi AI)
        else Bàn cờ vừa đứng yên đủ static_duration_sec và thay đổi thế cờ
            Gate->>Det: should_detect = True → detect(roi_frame)
            Det-->>Rec: Ma trận 10×9 (sau Homography)
            Rec->>Rec: Xác nhận đủ confirm_detections lượt khớp nhau
            Rec->>Rec: Suy luận nước đi + auto_fix + ghi biên bản .txt
        end
    end
```

## 2. Khối Nhận diện quân cờ (`recognition/`)

### 2.1. Giao diện chung `PieceDetector` và `Detection`

- **`Detection(NamedTuple)`** (`recognition/base.py`): 6 trường `(cls_name, x1, y1, x2, y2, conf)`, tương thích trực tiếp với `DetectionTuple`.
- **`PieceDetector(Protocol)`**: thuộc tính `name -> str`, phương thức `detect(frame: np.ndarray) -> list[Detection]`, và phương thức tùy chọn `close() -> None` được gọi tự động trong khối `finally` của `runner.py` và `live_runner.py` để giải phóng phần cứng (đặc biệt là Hailo PCIe `VDevice`).

### 2.2. Bảng 6 backend được hỗ trợ trong `recognition/__init__.py`

| Backend (CLI / YAML) | Lớp thực thi | Model mặc định | Bộ đề xuất vùng | Runtime |
| :--- | :--- | :--- | :--- | :--- |
| `yolo` | `YoloPieceDetector` (`yolo.py`) | `models/yolo/yolo_best_v3.pt` | End-to-end | `ultralytics` |
| `yolo-hailo` / `yolo_hailo` | `HailoYoloPieceDetector` (`yolo_hailo.py`) | `models/yolo/yolo11m_chess_v1.3.hef` | End-to-end (NPU Hailo-8L) | `hailo_platform` |
| `ric-cnn-hough` / `ric_cnn_hough` | `RicCnnPieceDetector` (`ric_cnn.py`) | `models/ric_cnn/best_model.pth` | `HoughCircleProposal` | `torch`, `torchvision` |
| `ric-cnn-ellipse` / `ric_cnn_ellipse` | `RicCnnPieceDetector` (`ric_cnn.py`) | `models/ric_cnn/best_model.pth` | `EllipseProposal` | `torch`, `torchvision` |
| `ric-cnn-onnx-hough` / `ric_cnn_onnx_hough` | `RicCnnOnnxPieceDetector` (`ric_cnn_onnx.py`) | `models/ric_cnn/ric_cnn_int8.onnx` | `HoughCircleProposal` | `onnxruntime` |
| `ric-cnn-onnx-ellipse` / `ric_cnn_onnx_ellipse` | `RicCnnOnnxPieceDetector` (`ric_cnn_onnx.py`) | `models/ric_cnn/ric_cnn_int8.onnx` | `EllipseProposal` | `onnxruntime` |

Factory `create_detector(config)` vừa hỗ trợ tên tường minh (tự dùng model mặc định `.hef`/`.onnx` nếu người dùng không ghi đè `--model`), vừa tự nhận diện theo đuôi file `.hef` / `.onnx` khi dùng tên backend cũ.

### 2.3. Cơ chế chi tiết từng backend

- **YOLO Ultralytics (`yolo.py`)**: lazy-import `ultralytics.YOLO`, suy luận tại `imgsz=640`, lọc bỏ `IGNORE_CLASSES = {"None", "intersection"}`.
- **YOLO Hailo-8L (`yolo_hailo.py`)**:
  - Giữ mở phiên PCIe xuyên suốt bằng `contextlib.ExitStack` (`HEF` → `VDevice` → `ConfigureParams(PCIe)` → `InferVStreams(UINT8, FLOAT32)` → `network_group.activate()`), chạy sẵn 1 frame warm-up và bảo vệ bằng `threading.Lock`.
  - Tiền xử lý: `BGR → RGB`, `letterbox` chuẩn Ultralytics về `(INPUT_H, INPUT_W)` (`640×640`, màu đệm `(114, 114, 114)`), tạo tensor `uint8` liên tục `(1, H, W, 3)`.
  - Hậu xử lý (`parse_hailo_nms_output`): giải mã `HAILO_NMS_BY_CLASS` (hỗ trợ cả danh sách mảng `(N, 5)` lẫn tensor `(num_classes, 5, max_dets)`), quy đổi ngược un-letterbox từ `[ymin, xmin, ymax, xmax]` về ảnh gốc, ánh xạ bảng **16 lớp chuẩn** (`YOLO_CLASS_NAMES`, khớp `configs/classes.txt`, tự bỏ lớp `7: None` và `15: intersection`), sau đó chạy **Class-Agnostic NMS** (`class_agnostic_nms`, mặc định `iou_threshold=0.45`) để khử trùng lặp chéo lớp.
- **RIC-CNN hai giai đoạn (`proposals.py`, `ric_cnn.py`, `ric_cnn_onnx.py`)**:
  - *Bước đề xuất vùng*: `HoughCircleProposal` (`cv2.HoughCircles`) phù hợp ảnh top-down; `EllipseProposal` (`GaussianBlur` + `adaptiveThreshold` + mặt nạ `board_polygon` giãn nở `91×91` + `cv2.fitEllipse` lọc tỷ lệ trục/diện tích + khử trùng theo `min_dist`) phù hợp góc camera nghiêng.
  - *Bước phân loại 14 lớp (`RIC_LABEL_TO_STANDARD`)*: cắt ảnh vuông `crop_box_size` (`56×56`) quanh tâm ứng viên. Bản PyTorch chạy `RotInvConvNet` (`32×32`, ImageNet mean/std); bản ONNX INT8 chạy hoàn toàn bằng `onnxruntime` + `numpy` + `cv2` (`intra_op_num_threads=4`, `inter_op_num_threads=1`, `ORT_ENABLE_ALL`, `CPUExecutionProvider`), không cần PyTorch.

## 3. Tự động canh khung bàn cờ (`pipeline/auto_init.py`)

```mermaid
flowchart LR
    F["Khung hình gốc (VD: 1920×1080)"] --> SW["generate_sliding_windows()<br/>Ô 640×640, overlap=25%"]
    SW --> DET["Chạy detector.detect(tile)<br/>Quy đổi tọa độ về khung gốc"]
    DET --> DEDUP["deduplicate_detections()<br/>IoU NMS (0.45) + Gộp tâm (0.50)<br/>Phạt -0.10 conf box chạm biên ô"]
    DEDUP --> VAL["validate_and_extract_board()<br/>Đúng 2 Xe Đỏ + 2 Xe Đen?"]
    VAL -->|"Không đạt"| RETRY["In lý do + drain_stream_buffer()<br/>Chờ retry_interval rồi thử frame mới"]
    RETRY --> F
    VAL -->|"Hợp lệ"| INF["Suy luận orientation, red_at_bottom,<br/>ROI + roi_padding + roi_corners"]
```

- **Trượt cửa sổ & khử trùng lặp**: `generate_sliding_windows` chia ảnh theo ô `640×640` với `overlap=0.25` (luôn ép ô cuối chạm biên phải/dưới). `deduplicate_detections` chạy Class-aware IoU NMS (`0.45`) kết hợp gộp tâm (`merge_dist_ratio=0.50`) và trừ `0.10` độ ưu tiên cho box chạm biên nội bộ ô trượt (`edge_margin=2.0 px`).
- **5 điều kiện hợp lệ trong `validate_and_extract_board`**:
  1. Đúng `2` `Red-Chariot` và `2` `Black-Chariot` (không thiếu, không dư).
  2. Sắp xếp song ánh 4 tâm neo thành `[TL(0), TR(1), BR(2), BL(3)]` qua `order_points` + `_match_ordered_indices`.
  3. Tứ giác lồi nghiêm ngặt (`_is_strictly_convex_quad`, tích có hướng liên tiếp cùng dấu và `|cross| > 1e-3`).
  4. Diện tích Shoelace `_polygon_area >= min_area_px` (mặc định `10000.0 px²`).
  5. Hai quân Xe cùng màu nằm trên **cùng một cạnh** (không nằm chéo góc `{0, 2}` hoặc `{1, 3}`).
- **Suy luận chiều bàn cờ (`infer_board_orientation`)** từ chỉ số cặp Xe Đỏ trên `[TL(0), TR(1), BR(2), BL(3)]`:

| `red_indices` | Cạnh chứa Xe Đỏ | `orientation` | `red_at_bottom` |
| :--- | :--- | :---: | :---: |
| `{2, 3}` | Cạnh dưới (`BR`, `BL`) | `"0"` | `True` |
| `{0, 1}` | Cạnh trên (`TL`, `TR`) | `"0"` | `False` |
| `{1, 2}` | Cạnh phải (`TR`, `BR`) | `"90_cw"` | `True` |
| `{0, 3}` | Cạnh trái (`TL`, `BL`) | `"90_ccw"` | `True` |

- **3 chế độ cắt/chuẩn hóa ROI (`compute_board_roi` + `apply_roi_transform`)**:
  - `square-crop` *(mặc định)*: mở rộng thành hình vuông 1:1 từ ảnh gốc (lề tối thiểu `max(40 px, 7% span)`), chỉ đệm viền xám `(114, 114, 114)` phần dư khi chạm biên khung hình.
  - `letterbox`: cắt sát quanh 4 Xe + lề rồi đệm viền xám `(114, 114, 114)` đều hai bên thành hình vuông 1:1.
  - `tight`: cắt chữ nhật ôm sát không đệm viền.
  - Quy đổi 4 góc sang hệ tọa độ ROI: `x_roi = x_frame - roi_x1 + pad_left`, `y_roi = y_frame - roi_y1 + pad_top`.

## 4. Luồng IP Camera độ trễ thấp (`pipeline/stream.py`)

- **`LatestFrameGrabber`**: đọc nền liên tục trên thread daemon để xả hàng đợi FFmpeg/OpenCV, chỉ giữ duy nhất khung hình mới nhất và đếm số khung đã xả (`dropped_frames`).
- **`BoardMotionGate`**: tạo ma trận thu nhỏ `build_board_thumb_homography(H, 180, 200, margin_cells=0.55)` để **chỉ giám sát bên trong tứ giác bàn cờ**, loại bỏ hoàn toàn chuyển động ngoài bàn cờ (tay gõ nhịp, người qua lại). Tính bản đồ LAB kháng bóng đổ (`extract_shadow_invariant_map`) và chuyển qua 5 trạng thái `INIT → MOVING → SETTLING → DETECT → IDLE` (chỉ gọi AI khi bàn cờ đứng yên đủ `static_duration_sec=0.50s` và khác thế cờ trước `>= 0.25%`, xác nhận `confirm_detections=2` lượt và có nhịp quét an toàn `heartbeat_interval_sec=3.0s`).

## 5. Lõi bàn cờ và Suy luận nước đi (`board/`)

- **Homography & lưới `9×10` (`geometry.py`)**: ánh xạ 4 góc `[TL, TR, BR, BL]` về bàn cờ phẳng `800×900 px` (`GRID_CELL_SIZE = 100.0 px`, `9` cột `0..8`, `10` hàng `0..9`) cho 3 hướng `"0"`, `"90_cw"`, `"90_ccw"`. `map_detections_to_grid` chiếu điểm neo `(anchor_x, anchor_y)`, làm tròn tới giao điểm gần nhất trong bán kính `max_dist_threshold = 50.0 px` và giữ quân có `conf` cao hơn nếu trùng ô.
- **Luật hình học (`rules.py`)**: `get_standard_initial_board` dựng 32 quân chuẩn; `is_plausible_move` kiểm tra bước đi hình học (`dr, dc`) theo loại quân (chủ ý không kiểm tra cản chân/cung/sông/chiếu tướng để chịu nhiễu nhận diện sót tạm thời).
- **Ổn định khung hình (`MoveRecorder` — `recorder.py`)**: yêu cầu `stable_required` khung liên tiếp giống hệt nhau (`1` cho thư mục ảnh, `confirm_detections=2` khi bật MotionGate, `stable_frames_required=12` khi chạy video liên tục) trước khi khóa bàn cờ ban đầu (`>= 2` quân) hoặc chốt nước đi.
- **Thuật toán `detect_moves_between_boards` (`move_detector.py`) & 4 cơ chế `auto_fix`**:
  - Lập danh sách ô rời đi `from_cells` và ô đích `to_cells`.
  - **Pass 1**: khớp nhãn chính xác + `is_plausible_move` với đúng **1 ứng viên duy nhất**.
  - **Pass 2** *(khi `fix_wrong_label_move=True`)*: khớp cùng phe + `is_plausible_move` theo nhãn gốc, tin nhãn cũ và gắn thẻ `[SỬA NHÃN: ...]`.
  - Sắp xếp ưu tiên phe `expected_side`, mô phỏng tuần tự nhiều nước (gắn `[GHI BÙ]` cho nước khôi phục trước).

| Cờ `auto_fix` | Mặc định | Tác dụng chính |
| :--- | :---: | :--- |
| `fix_init_board` | `True` | Bù quân thiếu & sửa nhãn sai tại đúng 32 ô khởi đầu khi khóa bàn cờ ban đầu. |
| `fix_missing_pieces` | `True` | Vẫn chốt nước đi dù còn quân đứng yên bị nhận diện sót, và vá tăng dần `committed_board` để giữ nguyên quân sót. |
| `fix_wrong_label_move` | `True` | Bỏ qua nhấp nháy nhãn cùng phe tại chỗ, bật Pass 2 khôi phục nước đi sai nhãn và bảo toàn nhãn gốc. |
| `fix_multi_move_recovery` | `True` | Cho phép ghi bù nhiều nước đi liên tiếp trong cùng một bước cập nhật ổn định khi bị lỡ khung hình trung gian. |

- **Ký hiệu cờ tướng Việt Nam ↔ UCI (`notation.py`)**:
  - UCI: `a0–i9` (`col 0..8 → a..i`, `row 0..9 → 9..0`).
  - Tiếng Việt: ký tự quân `T, S, V, M, X, P, B`; cột `1–9` đếm từ phải sang trái theo góc nhìn người đi; phân biệt tiền/hậu `t`/`s` khi 2 quân cùng loại đứng trên cùng cột; hành động `.` (bình — ghi cột đích), `+`/`-` (tiến/thoái — quân đi thẳng `X, P, T, B` ghi số bước; quân đi chéo/Mã `M, V, S` ghi cột đích).
  - `log_to_uci` và `diff_uci_moves` (`difflib.SequenceMatcher`) tính `accuracy = matched_count / total * 100%` và liệt kê từng lỗi `[SAI]`, `[THIẾU]`, `[DƯ]`.

## 6. Quản lý tọa độ 4 góc bàn cờ theo độ phân giải (`config.py`)

- `save_corners` lưu định dạng JSON mới gồm `{"corners": [...], "image_size": [width, height]}`.
- `load_corners(path, target_image_size=(w, h))` đọc được cả định dạng mới lẫn định dạng mảng cũ `[[x1, y1], ...]`:
  - Có `image_size` khác độ phân giải hiện tại → **tự động scale tọa độ** theo `(target_w / saved_w, target_h / saved_h)`.
  - Định dạng cũ không có `image_size` nhưng có đỉnh vượt ngoài `[0, target_w] × [0, target_h]` → phát `UserWarning` và nhắc chạy lại `xiangqi-calibrate --reselect`.

---

# Phần III. Hướng dẫn sử dụng chi tiết

## 1. Danh mục 7 lệnh CLI trong `pyproject.toml`

| Lệnh CLI | Entrypoint | Chức năng chính |
| :--- | :--- | :--- |
| `xiangqi-record` | `xiangqi_recorder.cli:record_cmd` | Chạy nhận diện quân cờ và ghi biên bản (`--corners` hoặc `--auto-init`). |
| `xiangqi-auto-record` | `xiangqi_recorder.cli:auto_record_cmd` | Alias của `xiangqi-record` với `--auto-init` tự động bật sẵn. |
| `xiangqi-live-test` | `xiangqi_recorder.pipeline.live_runner:main` | Tiến trình thử nghiệm độc lập IP Camera độ trễ thấp (`LatestFrameGrabber` + `BoardMotionGate`). |
| `xiangqi-calibrate` | `xiangqi_recorder.tools.calibrate_board:main` | Chọn 4 góc bàn cờ trực quan (lưu `image_size`) và kiểm tra lưới `9×10`. |
| `xiangqi-eval` | `xiangqi_recorder.tools.evaluate_log:main` | Đánh giá biên bản `.txt` với UCI chuẩn hoặc xuất ngược UCI sang biên bản `.txt`. |
| `xiangqi-mock-cam` | `xiangqi_recorder.tools.mock_camera:main` | Máy chủ Flask giả lập IP Camera MJPEG từ file video kèm web UI Play/Pause/Crop. |
| `xiangqi-benchmark` | `xiangqi_recorder.tools.run_scenarios:main` | Chạy kiểm thử tự động hàng loạt (`--no-gui`) theo `scenarios*.yaml` và xuất báo cáo MD/JSON. |

## 2. Tra cứu chi tiết từng lệnh CLI và ví dụ thực tế

### 2.1. `xiangqi-record` / `xiangqi-auto-record` / `xiangqi-live-test`

- **Cờ cơ bản**: `--config`, `--backend` (`yolo`, `yolo-hailo`, `ric-cnn-hough`, `ric-cnn-ellipse`, `ric-cnn-onnx-hough`, `ric-cnn-onnx-ellipse`), `--source`, `--corners`, `--log`, `--model`, `--orientation` (`0`, `90_cw`, `90_ccw`), `--red-at-bottom` / `--red-at-top`, `--anchor-x`, `--anchor-y`, `--conf`, `--stable-frames`, `--no-gui`, `--max-frames`.
- **Cờ Auto-Calibration**: `--auto-init`, `--roi-mode` (`square-crop` \| `letterbox` \| `tight`, mặc định `square-crop`), `--window-size` (`640`), `--overlap` (`0.25`), `--roi-padding` (`0.07`), `--min-board-area` (`10000.0`), `--max-init-attempts`, `--init-timeout`, `--retry-interval` (`0.30`), `--save-corners`.
- **Cờ Live Stream & Motion Gate**: `--motion-gate` / `--no-motion-gate`, `--use-grabber` / `--no-grabber`, `--static-duration` (`0.50`), `--motion-threshold` (`0.40`), `--change-threshold` (`0.25`), `--confirm-detections` (`2`), `--heartbeat` (`3.0`), `--board-margin-cells` (`0.55`), `--hide-mask-preview`.
- **Phím tắt GUI**: `n/p` (ảnh sau/trước), `1/2/3/4` & `a` (bật/tắt `auto_fix`), `i/k/j/l` & `r` (chỉnh/reset neo), `o` (xoay), `f` (đảo Đỏ/Đen), `s` (đồng bộ), `d` (quét AI ngay), `m` (ẩn/hiện mask tĩnh), `q` (thoát).

```bash
# PC có GUI với file góc cố định
xiangqi-record --backend yolo --source data/raw_videos/90_60.mkv \
  --corners configs/corners/board_corners_90_60_video.json \
  --orientation 90_cw --red-at-top --log outputs/logs/game_90_60.txt

# PC chạy IP Camera với Auto-Calibration 4 quân Xe & lưu lại góc ROI
xiangqi-auto-record --backend yolo --source http://127.0.0.1:5000/video_feed \
  --roi-mode square-crop --init-timeout 30 \
  --save-corners configs/corners/auto_roi.json --log outputs/logs/live_auto.txt

# Raspberry Pi 5 + Hailo-8L headless (--no-gui) trên video với MotionGate
xiangqi-auto-record --backend yolo-hailo --source data/raw_videos/0_45.mkv \
  --motion-gate --no-gui --log outputs/logs/pi5_yolo_0_45.txt

# Raspberry Pi 5 chạy RIC-CNN ONNX INT8 (Ellipse) headless
xiangqi-record --backend ric-cnn-onnx-ellipse \
  --source data/experiments/dataset_90_60_adjusted/images \
  --corners configs/corners/board_corners_90_60_adjusted_images.json \
  --orientation 0 --anchor-x 0.20 --anchor-y 0.50 --no-gui
```

### 2.2. `xiangqi-calibrate`, `xiangqi-eval`, `xiangqi-mock-cam`, `xiangqi-benchmark`

```bash
# Hiệu chuẩn 4 góc (lưu kèm image_size); phím trong GUI: w/a/s/d neo, r reset, o xoay, c chọn lại, q thoát
xiangqi-calibrate --source data/raw_videos/90_60.mkv \
  --corners configs/corners/board_corners_90_60_video.json --orientation 90_cw --reselect

# Đánh giá biên bản với UCI chuẩn (--strict trả mã thoát 1 nếu có sai/thiếu/dư)
xiangqi-eval --uci data/raw_videos/base_line_log/90_60_uci_log.txt \
  --log outputs/logs/bien_ban.txt --strict

# Xuất ngược file UCI chuẩn sang biên bản tiếng Việt
xiangqi-eval --uci data/raw_videos/base_line_log/90_60_uci_log.txt \
  --export-log outputs/logs/baseline_vn.txt --red-at-top

# Bật IP Camera giả lập MJPEG (UI tại /, luồng cắt tại /video_feed, luồng gốc tại /raw_feed)
xiangqi-mock-cam --video data/raw_videos/90_60.mkv --host 0.0.0.0 --port 5000

# Chạy benchmark hàng loạt từ YAML và xuất báo cáo Markdown + JSON
xiangqi-benchmark --scenarios configs/scenarios_adjusted_images_rpi5.yaml \
  --config configs/pi5_hailo.yaml --report-format both --verbose-diff
```

## 3. Hướng dẫn cấu hình YAML và kịch bản benchmark

- **`configs/default.yaml`** (PC) và **`configs/pi5_hailo.yaml`** (Raspberry Pi 5 + Hailo-8L): chứa các nhóm `backend`, `source`, `corners_file`, `log_file`, `board` (`orientation`, `red_at_bottom`, `anchor_x`, `anchor_y`, `max_dist_threshold`, `stable_frames_required`), `auto_fix` (4 cờ), `yolo` (`model_path`, `imgsz`, `conf_threshold`, `iou_threshold`, `classes_path`), và `ric_cnn` (`model_path`, `conf_threshold`, `crop_box_size`, `onnx_threads`, `hough`, `ellipse`).
- **Thứ tự ưu tiên**: Cờ CLI > YAML từ `--config` > `configs/default.yaml` > mặc định trong `AppConfig`.
- **Cấu trúc `scenarios*.yaml` cho `xiangqi-benchmark`**:
  - Gốc YAML là `scenarios: [...]` hoặc danh sách trực tiếp (tham số nền lấy từ `--config` / `configs/default.yaml`).
  - Trường bắt buộc mỗi mục: `name`, `backend`, `source`, `corners`, và `uci_log` (đường dẫn file UCI chuẩn; hỗ trợ tương thích cũ `baseline_uci`).
  - Trường tùy chọn: `orientation` (`"90_cw"`), `red_at_bottom` (`false`), `log`, `model`, `conf`, `anchor_x`, `anchor_y`, `stable_frames`, `black_first` (`false`), `min_accuracy` (mặc định `--min-accuracy = 100.0`), `max_frames`.

## 4. Công cụ tiền xử lý (`preprocessing/`) và Hỗ trợ nhãn (`tools/`)

```bash
# Trích xuất khung hình tĩnh từ video (LAB kháng bóng đổ)
python -m xiangqi_recorder.preprocessing.static_scenes data/raw_videos/90_60.mkv \
  -o data/extracted_frames --method shadow_invariant --static-sec 1.0 --interval-sec 0.2 --crop-output

# Cắt ảnh hàng loạt theo tỷ lệ cố định (tương tác hoặc chỉ định --crop-box X Y W H)
python -m xiangqi_recorder.preprocessing.crop data/raw_frames data/cropped_640 --ratio 1:1 --width 640

# Nắn phối cảnh bàn cờ về khung vuông
python -m xiangqi_recorder.preprocessing.warp data/raw_frames data/warped_640 \
  --camera-view side_cw --max-size 640 --padding-ratio 0.03

# Tạo tập dữ liệu tổng hợp YOLO nhân tạo từ ảnh mẫu + nền trống
python -m xiangqi_recorder.preprocessing.augmentation \
  --dataset-dir data/dataset --bg-dir data/empty_background \
  --out-dir data/synthetic_dataset --num-images 150 --target-size 640 --seed 42

# Tự động kế thừa nhãn LabelMe JSON sang ảnh kế tiếp
python -m xiangqi_recorder.tools.label_sync data/frames_to_label --poll-interval 0.3

# Quy đổi nhãn YOLO (.txt) khi cắt vuông trung tâm từ ảnh chữ nhật
python -m xiangqi_recorder.tools.label_crop_adjust data/labels_16_9 data/labels_square \
  --orig-w 1920 --orig-h 1080
```

## 5. Xử lý sự cố thường gặp (Troubleshooting) và Kiểm thử `pytest`

1. **Lệch độ phân giải `board_corners*.json`**: Chạy `xiangqi-calibrate --reselect --source <SOURCE> --corners <JSON_PATH>` để lưu file định dạng mới kèm `"image_size"`, kích hoạt cơ chế tự động scale tọa độ của `load_corners`.
2. **Không đủ / dư 4 quân Xe khi `--auto-init`**: Đảm bảo bàn cờ ở thế khai cuộc (4 Xe ở 4 góc ngoài cùng), thử giảm `--conf 0.40`, tăng `--overlap 0.30`, hạ `--min-board-area`, và luôn đặt `--init-timeout` hoặc `--max-init-attempts` khi chạy tự động.
3. **Thiếu `hailo_platform` hoặc kẹt thiết bị PCIe trên Raspberry Pi 5**: Cài `sudo apt install -y hailo-all python3-hailort`, tạo venv bằng `python3 -m venv --system-site-packages`, kiểm tra bằng `hailortcli fw-control identify`, và chỉ chạy 1 tiến trình `yolo-hailo` tại một thời điểm (thoát bằng `q` hoặc `Ctrl+C` để khối `finally` gọi `detector.close()`).
4. **Nhiễu chuyển động ngoài bàn cờ**: Dùng `BoardMotionGate` (`--motion-gate`), giảm `--board-margin-cells` (ví dụ `0.40`), tăng nhẹ `--motion-threshold` (ví dụ `0.60`), hoặc chuyển `--roi-mode letterbox`.
5. **Chạy bộ kiểm thử `pytest` (121 test: 119 unit + 2 integration, không cần phần cứng Hailo)**:
   ```bash
   pytest -v                                                    # Toàn bộ 121 test
   pytest -v -m "not integration"                               # Chỉ unit test nhanh
   pytest -v tests/unit/test_edge_detectors.py                  # Kiểm thử Hailo & RIC-CNN ONNX
   pytest --cov=xiangqi_recorder --cov-report=term-missing      # Kèm báo cáo coverage
   ```
