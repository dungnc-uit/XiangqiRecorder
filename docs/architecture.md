# Kiến trúc & Cơ chế hoạt động — XiangqiRecorder

Tài liệu này mô tả chi tiết kiến trúc phần mềm và các thuật toán cốt lõi đang triển khai trong `src/xiangqi_recorder/`.

---

## 1. Kiến trúc tổng thể & Luồng dữ liệu

Toàn bộ hệ thống được tổ chức theo mô hình đường ống (pipeline) tách biệt rõ 4 tầng trách nhiệm: **Đọc luồng & Chuẩn hóa ROI** (`pipeline/`), **Nhận diện quân cờ** (`recognition/`), **Hình học bàn cờ & Suy luận nước đi** (`board/`), và **Đánh giá / Đóng gói kết quả** (`tools/`).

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

### Trình tự tương tác khi chạy luồng IP Camera (`xiangqi-auto-record`)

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

---

## 2. Khối Nhận diện quân cờ (`src/xiangqi_recorder/recognition/`)

### 2.1. Giao diện chung `PieceDetector` và `Detection`

Mọi mô hình nhận diện đều giao tiếp với phần còn lại của hệ thống thông qua giao diện tối giản trong `recognition/base.py`:

- **`Detection(NamedTuple)`**: gồm 6 trường `(cls_name: str, x1: float, y1: float, x2: float, y2: float, conf: float)` — tương thích trực tiếp với tuple 6 phần tử (`DetectionTuple`).
- **`PieceDetector(Protocol)`**:
  - Thuộc tính `name -> str`: tên hiển thị trên HUD và tiêu đề file biên bản (`"YOLO"`, `"YOLO-Hailo"`, `"RIC-CNN"`, `"RIC-CNN-ONNX"`).
  - Phương thức `detect(frame: np.ndarray) -> list[Detection]`: nhận ảnh BGR và trả về danh sách quân cờ hợp lệ.
  - Phương thức tùy chọn `close() -> None`: được gọi tự động trong khối `finally` của `runner.py` và `live_runner.py` đối với detector do pipeline tự khởi tạo, giúp giải phóng thiết bị phần cứng (đặc biệt là PCIe `VDevice` của Hailo-8L).

### 2.2. Factory `create_detector` và 6 backend được hỗ trợ

Trong `recognition/__init__.py`, hằng số `SUPPORTED_BACKENDS` đăng ký 6 backend (hàm `normalize_backend_name` tự chuẩn hóa cả dấu `-` từ CLI lẫn `_` từ YAML):

| Backend (CLI / YAML) | Lớp thực thi | Định dạng model mặc định | Bộ đề xuất vùng | Phụ thuộc runtime |
| :--- | :--- | :--- | :--- | :--- |
| `yolo` | `YoloPieceDetector` (`yolo.py`) | `models/yolo/yolo_best_v3.pt` | End-to-end (1 giai đoạn) | `ultralytics` |
| `yolo-hailo` / `yolo_hailo` | `HailoYoloPieceDetector` (`yolo_hailo.py`) | `models/yolo/yolo11m_chess_v1.3.hef` | End-to-end trên NPU Hailo-8L | `hailo_platform` (HailoRT) |
| `ric-cnn-hough` / `ric_cnn_hough` | `RicCnnPieceDetector` (`ric_cnn.py`) | `models/ric_cnn/best_model.pth` | `HoughCircleProposal` | `torch`, `torchvision` |
| `ric-cnn-ellipse` / `ric_cnn_ellipse` | `RicCnnPieceDetector` (`ric_cnn.py`) | `models/ric_cnn/best_model.pth` | `EllipseProposal` | `torch`, `torchvision` |
| `ric-cnn-onnx-hough` / `ric_cnn_onnx_hough` | `RicCnnOnnxPieceDetector` (`ric_cnn_onnx.py`) | `models/ric_cnn/ric_cnn_int8.onnx` | `HoughCircleProposal` | `onnxruntime` (không cần PyTorch) |
| `ric-cnn-onnx-ellipse` / `ric_cnn_onnx_ellipse` | `RicCnnOnnxPieceDetector` (`ric_cnn_onnx.py`) | `models/ric_cnn/ric_cnn_int8.onnx` | `EllipseProposal` | `onnxruntime` (không cần PyTorch) |

**Cơ chế tự nhận diện thông minh trong `create_detector(config)`**:
1. Nếu dùng tên tường minh (`yolo-hailo`, `ric-cnn-onnx-*`) mà `model_path` vẫn giữ giá trị mặc định cũ (`.pt` / `.pth`), factory tự động chuyển sang `DEFAULT_HAILO_YOLO_MODEL` hoặc `DEFAULT_ONNX_RIC_CNN_MODEL`.
2. Nếu giữ tên backend cũ (`yolo`, `ric-cnn-hough`, `ric-cnn-ellipse`) nhưng truyền `--model` có đuôi `.hef` hoặc `.onnx`, factory cũng tự điều hướng sang `HailoYoloPieceDetector` hoặc `RicCnnOnnxPieceDetector`.

### 2.3. Chi tiết kỹ thuật từng nhóm backend

#### a) YOLO Ultralytics (`recognition/yolo.py`)
- Lazy-import `from ultralytics import YOLO` khi khởi tạo.
- Gọi `model.predict(frame, imgsz=self.imgsz, conf=self.conf_threshold, verbose=False)[0]`.
- Lọc bỏ các lớp nằm trong `IGNORE_CLASSES = {"None", "intersection"}`.

#### b) YOLO Hailo-8L (`recognition/yolo_hailo.py`)
- **Quản lý vòng đời PCIe bền vững**: sử dụng `contextlib.ExitStack` để mở một lần duy nhất `HEF` → `VDevice` → `ConfigureParams(HailoStreamInterface.PCIe)` → `InferVStreams(Input=UINT8, Output=FLOAT32)` → `network_group.activate(...)`. Khi khởi tạo xong, chạy sẵn **1 frame warm-up** (`np.zeros((1, H, W, 3), uint8)`). Toàn bộ lời gọi `infer()` được đồng bộ bằng `threading.Lock`.
- **Tiền xử lý `letterbox`**: chuyển `BGR → RGB`, giữ nguyên tỷ lệ khung hình bằng `letterbox(img_rgb, new_shape=(INPUT_H, INPUT_W), color=(114, 114, 114))` (lấy kích thước `640×640` trực tiếp từ metadata HEF), tạo mảng `uint8` liên tục hình dạng `(1, H, W, 3)` (phép chuẩn hóa `[0, 255] → [0, 1]` đã được biên dịch sẵn trong file `.hef`).
- **Giải mã `HAILO_NMS_BY_CLASS` (`parse_hailo_nms_output`)**:
  - Hỗ trợ cả hai cấu trúc đầu ra thực tế của HailoRT: danh sách per-class gồm mảng `(N, 5)` (có hoặc không có lớp bọc batch) và tensor `(num_classes, 5, max_dets)`.
  - Mỗi detection có dạng `[ymin, xmin, ymax, xmax, conf]` chuẩn hóa trong `[0, 1]`, được quy đổi ngược về tọa độ ảnh gốc:
    $$x = \frac{x_{\text{norm}} \cdot W_{\text{in}} - \text{pad}_w}{\text{ratio}}, \qquad y = \frac{y_{\text{norm}} \cdot H_{\text{in}} - \text{pad}_h}{\text{ratio}}$$
  - Ánh xạ `class_id` theo bảng **16 lớp chuẩn** (`YOLO_CLASS_NAMES`, khớp `configs/classes.txt`), tự động bỏ qua chỉ số `7` (`"None"`) và `15` (`"intersection"`).
  - Vì NMS tích hợp trong HEF chỉ khử trùng trong cùng một lớp, detector chạy thêm **Class-Agnostic NMS** (`class_agnostic_nms`, mặc định `iou_threshold=0.45`) để loại bỏ trường hợp một quân cờ bị dự đoán đồng thời bởi 2 lớp khác nhau.

#### c) RIC-CNN hai giai đoạn (`proposals.py`, `ric_cnn.py`, `ric_cnn_onnx.py`)
- **Giai đoạn 1 — Đề xuất vùng quân cờ (`ProposalStrategy`)**:
  - `HoughCircleProposal` (`find_circles`): dùng `cv2.HoughCircles(HOUGH_GRADIENT)` trên ảnh xám với các tham số `dp`, `min_dist`, `param1`, `param2`, `min_radius`, `max_radius`. Phù hợp góc nhìn gần vuông góc (top-down), quân cờ có dạng tròn đều.
  - `EllipseProposal` (`find_ellipses`): làm mượt `GaussianBlur(5×5)` → `adaptiveThreshold(ADAPTIVE_THRESH_GAUSSIAN_C, THRESH_BINARY_INV, 15, 5)` → nếu có `board_polygon` sẽ tạo mặt nạ đa giác giãn nở bằng nhân elip `91×91` để giới hạn vùng tìm kiếm → đóng hình thái học `(3×3)` → `findContours` + `cv2.fitEllipse` lọc theo `min_axis`, `max_axis`, `max_aspect_ratio`, tỷ lệ diện tích contour/elip trong `[0.70, 1.30]` → khử trùng lặp tham lam theo diện tích giảm dần với khoảng cách tối thiểu `min_dist`. Phù hợp góc camera nghiêng (45°–60°) khi quân cờ bị méo thành hình elip.
- **Giai đoạn 2 — Phân loại quân cờ (14 lớp `RIC_LABEL_TO_STANDARD`)**:
  - Từ mỗi tâm ứng viên `(x, y)`, cắt ảnh vuông kích thước `crop_box_size` (mặc định `56×56`, tạo bbox `[x - half_box, y - half_box, x + half_box, y + half_box]`).
  - **PyTorch (`RicCnnPieceDetector`)**: nạp kiến trúc mạng tích chập bất biến xoay `RotInvConvNet` (4 lớp tích chập xoay tọa độ), chuẩn hóa `Resize(32×32) → ToTensor → Normalize(ImageNet)` và chạy `F.softmax`.
  - **ONNX Runtime INT8 (`RicCnnOnnxPieceDetector`)**: thiết kế riêng cho Raspberry Pi 5, không phụ thuộc `torch`/`torchvision`/`PIL`. Cấu hình `SessionOptions` với `intra_op_num_threads=4`, `inter_op_num_threads=1`, `ORT_ENABLE_ALL`, `CPUExecutionProvider`. Tiền xử lý thuần OpenCV/NumPy (`preprocess_ric_cnn_crop` → `(1, 3, 32, 32)` `float32`) và `softmax_1d` thuần NumPy.

---

## 3. Tự động canh khung bàn cờ (`src/xiangqi_recorder/pipeline/auto_init.py`)

Chế độ `--auto-init` (hoặc lệnh `xiangqi-auto-record`) cho phép triển khai nhanh từ IP Camera độ phân giải cao mà không cần chọn tay 4 góc bàn cờ trước.

### 3.1. Luồng xử lý `run_auto_calibration_loop`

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

### 3.2. Trượt cửa sổ & khử trùng lặp vùng chồng lấn

- `generate_sliding_windows(frame_w, frame_h, window_size=640, overlap=0.25)` tạo lưới ô trượt có bước nhảy `step = round(window_size * (1 - overlap))` và luôn ép thêm ô cuối cùng chạm sát cạnh phải/dưới (`length - window_size`) để phủ kín 100% khung hình.
- Trong `detect_with_sliding_window`: mọi box chạm vào biên nội bộ của ô trượt (trong khoảng `edge_margin = 2.0 px`, trừ biên ngoài của ảnh gốc) được gắn cờ `touches_internal_edge = True`.
- `deduplicate_detections` xử lý theo từng lớp (class-aware):
  - Sắp xếp ứng viên theo điểm ưu tiên `conf - (0.10 if touches_border else 0.0)` để ưu tiên giữ nguyên vẹn quân cờ nằm trọn bên trong một ô trượt thay vì bản bị cắt một nửa ở mép ô kế bên.
  - Gộp trùng nếu **IoU >= `nms_iou` (`0.45`)** HOẶC khoảng cách giữa hai tâm **<= `merge_dist_ratio * max(size_a, size_b)`** (mặc định `0.50`).

### 3.3. Quy tắc kiểm tra 4 quân Xe (`validate_and_extract_board`)

Một khung hình chỉ được chấp nhận khi thỏa mãn đồng thời **5 điều kiện nghiêm ngặt**:

1. **Đúng số lượng và chủng loại**: chính xác `2` `Red-Chariot` và `2` `Black-Chariot` (tổng = 4, không thiếu, không dư).
2. **Sắp xếp song ánh 4 góc**: tâm neo `(anchor_x, anchor_y)` của 4 Xe được sắp xếp bởi `order_points` thành `[TL(0), TR(1), BR(2), BL(3)]` và ánh xạ song ánh 1–1 qua `_match_ordered_indices` (không trùng đỉnh).
3. **Tứ giác lồi nghiêm ngặt**: `_is_strictly_convex_quad` kiểm tra 4 tích có hướng liên tiếp đều khác `0` (`|cross| > 1e-3`) và cùng dấu (loại trừ 3 điểm thẳng hàng, tứ giác lõm hoặc tự cắt).
4. **Diện tích tối thiểu**: diện tích Shoelace `_polygon_area(ordered) >= min_area_px` (mặc định `10000.0 px²`).
5. **Tính hợp lệ hình học cờ tướng**: 2 Xe cùng màu phải nằm ở **2 đỉnh kề nhau cùng một cạnh** của tứ giác (nếu nằm chéo góc `{0, 2}` hoặc `{1, 3}` thì bị từ chối).

### 3.4. Công thức suy luận hướng bàn cờ (`infer_board_orientation`)

Dựa trên tập chỉ số `red_indices` của 2 quân Xe Đỏ trên 4 góc đã sắp thứ tự `[TL(0), TR(1), BR(2), BL(3)]`:

| Vị trí 2 quân Xe Đỏ (`red_indices`) | Cạnh chứa Xe Đỏ | `orientation` | `red_at_bottom` | Ý nghĩa phép chiếu Homography |
| :--- | :--- | :---: | :---: | :--- |
| `{2, 3}` | Cạnh dưới (`BR`, `BL`) | `"0"` | `True` | Không xoay; hàng đáy Đỏ chiếu vào hàng 9 |
| `{0, 1}` | Cạnh trên (`TL`, `TR`) | `"0"` | `False` | Không xoay; hàng đáy Đỏ chiếu vào hàng 0 |
| `{1, 2}` | Cạnh phải (`TR`, `BR`) | `"90_cw"` | `True` | Xoay 90° theo chiều kim đồng hồ đưa cạnh phải xuống hàng 9 |
| `{0, 3}` | Cạnh trái (`TL`, `BL`) | `"90_ccw"` | `True` | Xoay 90° ngược chiều kim đồng hồ đưa cạnh trái xuống hàng 9 |
| `{0, 2}` hoặc `{1, 3}` | Đường chéo | `None` *(Lỗi)* | — | Bất hợp lệ, từ chối và thử khung hình kế tiếp |

### 3.5. Ba chế độ cắt/chuẩn hóa ROI (`compute_board_roi`)

Từ khung bao ngoài của 4 quân Xe cộng thêm lề `max(roi_min_padding_px=40, round(span * roi_padding_ratio=0.07))`, hệ thống hỗ trợ 3 chế độ `--roi-mode`:

| Chế độ (`roi_mode`) | Cách tạo ảnh đầu vào cho bước ghi biên bản | Đặc điểm |
| :--- | :--- | :--- |
| `square-crop` *(mặc định)* | Mở rộng vùng cắt thành hình vuông 1:1 bằng pixel thật từ khung hình gốc (giữ tâm gần bàn cờ). Chỉ đệm viền xám `(114, 114, 114)` cho phần dư bất khả kháng khi cạnh vuông lớn hơn kích thước ảnh gốc. | Giữ đúng tỷ lệ 1:1 tối ưu cho YOLO mà hạn chế viền nhân tạo. |
| `letterbox` | Cắt sát quanh 4 Xe + lề rồi đệm viền xám `(114, 114, 114)` cân đối hai phía cạnh ngắn thành hình vuông 1:1. | Không bao gồm vùng ngoài bàn cờ, đạt đúng tỷ lệ 1:1. |
| `tight` | Cắt sát hình chữ nhật, không đệm viền (`roi_padding = (0, 0, 0, 0)`). | Giữ nguyên hành vi cắt chặt tối giản. |

Tọa độ 4 góc bàn cờ trên khung gốc `frame_corners` được quy đổi chính xác sang hệ tọa độ ảnh sau cắt + đệm (`roi_corners`):

$$x_{\text{roi}} = x_{\text{frame}} - x_1 + \text{pad}_{\text{left}}, \qquad y_{\text{roi}} = y_{\text{frame}} - y_1 + \text{pad}_{\text{top}}$$

---

## 4. Luồng IP Camera độ trễ thấp (`src/xiangqi_recorder/pipeline/stream.py`)

Khi chạy trên nguồn trực tiếp (RTSP/HTTP/webcam), `runner.py` tự động bật hai thành phần sau (có thể bật/tắt bằng `--motion-gate` / `--no-motion-gate` và `--use-grabber` / `--no-grabber` để đối chiếu song song):

1. **`LatestFrameGrabber`**:
   - Khởi chạy một luồng nền (`daemon=True`) liên tục gọi `cap.read()` để rút sạch hàng đợi của FFmpeg/OpenCV, chỉ giữ duy nhất khung hình mới nhất (`_latest_frame`, `_latest_seq`) và đếm số khung cũ đã bỏ qua (`dropped_frames`).
   - Triển khai đầy đủ giao diện `read()`, `read_latest()`, `grab()`, `get()`, `isOpened()`, `stop()`, `release()` nên cắm trực tiếp được vào cả `run_auto_calibration_loop` và vòng lặp chính.

2. **`BoardMotionGate`**:
   - Dùng `build_board_thumb_homography(H, thumb_width=180, thumb_height=200, margin_cells=0.55)` để chiếu **chỉ phần bên trong tứ giác bàn cờ (+ lề nhỏ `0.55` ô)** thành ảnh nhỏ `180×200`. Nhờ đó, chuyển động ngoài bàn cờ (tay gõ nhịp, người qua lại trong vùng mở rộng của `square-crop`) bị loại bỏ 100%.
   - Trích xuất bản đồ đặc trưng kháng bóng đổ trong không gian màu CIE-LAB (`extract_shadow_invariant_map` từ `preprocessing/static_scenes.py`) và tính tỷ lệ diện tích thay đổi (`compute_changed_percent`) với bước lấy mẫu `sample_interval_sec = 0.05s`.
   - Vận hành theo 5 trạng thái (`INIT`, `MOVING`, `SETTLING`, `DETECT`, `IDLE`):
     - `diff_prev > motion_area_percent (0.40%)` → `MOVING` (không gọi AI).
     - Sau khi dừng chuyển động, chờ đủ `static_duration_sec (0.50s)` (`SETTLING`).
     - Khi hết thời gian chờ, so sánh với mốc thế cờ gần nhất (`diff_eval >= change_vs_eval_percent = 0.25%`): nếu thực sự có quân thay đổi mới kích hoạt `confirm_detections (2)` lượt suy luận AI liên tiếp để chốt nước đi; nếu tay chỉ lướt qua mà bàn cờ không đổi thì chuyển thẳng về `IDLE` (tiết kiệm hoàn toàn lượt gọi AI).
     - Nếu bàn cờ đứng yên lâu, cơ chế `heartbeat_interval_sec (3.0s)` vẫn kích hoạt quét định kỳ an toàn (đặt `0` để tắt).

---

## 5. Lõi bàn cờ & Suy luận nước đi (`src/xiangqi_recorder/board/`)

### 5.1. Phép biến đổi Homography & Ánh xạ lưới `9×10` (`geometry.py`)

Bàn cờ tiêu chuẩn được biểu diễn trong không gian phẳng kích thước **`800 × 900 px`** (`WARPED_BOARD_WIDTH = 800`, `WARPED_BOARD_HEIGHT = 900`), mỗi ô lưới có cạnh **`GRID_CELL_SIZE = 100.0 px`**:
- `9` cột: `col ∈ [0..8]` ứng với `x = col * 100.0 ∈ [0, 800]`.
- `10` hàng: `row ∈ [0..9]` ứng với `y = row * 100.0 ∈ [0, 900]`.

Hàm `get_homography_matrix(board_corners, orientation)` trước hết sắp xếp 4 góc ảnh thành `[TL, TR, BR, BL]` bằng `order_points` (dựa trên tổng `x+y` và hiệu `y-x`), sau đó ánh xạ sang 4 đỉnh đích tùy theo hướng camera:

| `orientation` | Điểm đích tương ứng với `[TL, TR, BR, BL]` trên mặt phẳng `800×900` |
| :--- | :--- |
| `"0"` | `[0, 0], [800, 0], [800, 900], [0, 900]` |
| `"90_cw"` | `[800, 0], [800, 900], [0, 900], [0, 0]` |
| `"90_ccw"` | `[0, 900], [0, 0], [800, 0], [800, 900]` |

Trong `map_detections_to_grid`:
1. Điểm neo của mỗi bbox được tính tại `ax = x1 + (x2 - x1) * anchor_x`, `ay = y1 + (y2 - y1) * anchor_y` (mặc định `0.50, 0.50`; có thể chỉnh sang chân quân cờ khi camera nghiêng).
2. Chiếu đồng loạt tất cả điểm neo bằng `cv2.perspectiveTransform` → `(tx, ty)`.
3. Làm tròn tới giao điểm gần nhất `col = round(tx / 100)`, `row = round(ty / 100)`.
4. Chỉ chấp nhận nếu `0 <= row < 10`, `0 <= col < 9` và khoảng cách Euclid tới giao điểm `<= max_dist_threshold` (mặc định `50.0 px`). Nếu hai detection cùng rơi vào một giao điểm, giữ detection có `conf` cao hơn; các điểm ngoài lưới hoặc vượt ngưỡng được đưa vào `rejected_items`.

### 5.2. Luật di chuyển hình học (`rules.py`)

- `get_standard_initial_board(red_at_bottom=True)` khởi tạo ma trận `10×9` chuẩn với đủ 32 quân (hàng 0 & 9 gồm `Chariot, Horse, Elephant, Guard, General, Guard, Elephant, Horse, Chariot`; Pháo ở hàng `2`/`7` cột `1, 7`; Tốt ở hàng `3`/`6` cột `0, 2, 4, 6, 8`).
- `is_plausible_move(piece_name, from_pos, to_pos)` kiểm tra tính hợp lý theo **hình học bước đi** (`dr = |r2 - r1|`, `dc = |c2 - c1|`):
  - `Chariot`, `Cannon`: đi ngang hoặc dọc (`(dr == 0 and dc > 0) or (dc == 0 and dr > 0)`).
  - `Horse`: hình chữ L (`(dr, dc) ∈ {(2, 1), (1, 2)}`).
  - `Elephant`: đi chéo 2 ô (`dr == 2 and dc == 2`).
  - `Guard`: đi chéo 1 ô (`dr == 1 and dc == 1`).
  - `General`, `Soldier`: đi thẳng/ngang 1 ô (`dr + dc == 1`).
  - *(Lưu ý thiết kế: hàm này cố ý chỉ kiểm tra hình học delta, không chặn cản chân/ngòi Pháo/cửu cung/sông để đảm bảo chịu nhiễu tốt khi có quân bị nhận diện sót tạm thời.)*

### 5.3. Ổn định khung hình (`MoveRecorder` — `recorder.py`) & Suy luận nước đi (`move_detector.py`)

**Cơ chế lọc nhiễu khung hình của `MoveRecorder`**:
- Duy trì 2 trạng thái chính: `committed_board` (thế cờ đã chốt) và `candidate_board` (thế cờ ứng viên kèm bộ đếm `candidate_count`).
- Chỉ khi nhận diện liên tiếp `stable_required` khung hình giống hệt nhau (`current_board == candidate_board`) thì mới chốt xử lý:
  - Thư mục ảnh tĩnh: `stable_required = 1`.
  - Chế độ bật `BoardMotionGate`: `stable_required = confirm_detections` (mặc định `2`).
  - Video/camera chạy liên tục (`--no-motion-gate`): `stable_required = board.stable_frames_required` (mặc định `12`).
- Khi `committed_board` chưa khởi tạo, yêu cầu phát hiện ít nhất `2` quân trên bàn để khóa thế cờ ban đầu.

**Thuật toán `detect_moves_between_boards` (2 lượt khớp)**:
1. **So sánh từng ô `(r, c)`** giữa `prev_board` và `curr_board`:
   - `quân → None`: đưa vào `from_cells` (vị trí quân rời đi hoặc bị nhận diện sót).
   - `None → quân`: đưa vào `to_cells` (nước đi tới ô trống).
   - `quân cũ → quân mới`: nếu **cùng phe** và `fix_wrong_label_move=True` thì bỏ qua (nhiễu nhấp nháy nhãn tại chỗ); ngược lại đưa vào `to_cells` với tư cách ứng viên ăn quân.
2. **Pass 1 (Khớp nhãn chính xác)**: với mỗi `to_cell` (loại trừ ăn quân cùng phe), tìm các `from_cell` chưa dùng có đúng cùng nhãn và thỏa `is_plausible_move`. Chỉ chốt khi có **duy nhất 1 ứng viên** (`len(candidates) == 1`).
3. **Pass 2 (Khôi phục nước đi bị sai nhãn — khi `fix_wrong_label_move=True`)**: với các `to_cell` còn lại, tìm `from_cell` chưa dùng **cùng phe** (bất kể loại quân) mà nhãn gốc `p_old` thỏa `is_plausible_move`. Nếu duy nhất 1 ứng viên, tin theo nhãn gốc `p_old` và gắn thẻ `[SỬA NHÃN: <nhãn_sai>-><nhãn_đúng>]`.
4. **Sắp xếp & mô phỏng tuần tự**: nếu phát hiện nhiều hơn 1 nước đi cùng lúc (khi `fix_multi_move_recovery=True`), sắp xếp ưu tiên nước của phe `expected_side` đi trước, mô phỏng tuần tự trên bản sao `temp_board` để sinh ký hiệu chính xác và gắn thẻ `[GHI BÙ]` cho nước đi được khôi phục trước.

**Bảng tổng hợp 4 cơ chế tự sửa lỗi (`auto_fix`)**:

| Cờ cấu hình | Mặc định | Phím GUI | Cơ chế hoạt động |
| :--- | :---: | :---: | :--- |
| `fix_init_board` | `True` | `1` | Tại bước khóa thế cờ ban đầu, đối chiếu đúng 32 giao điểm khởi đầu chuẩn để tự động bù quân bị nhận diện sót (`None`) và sửa quân bị gán sai nhãn (không can thiệp 58 ô trống). |
| `fix_missing_pieces` | `True` | `2` | Cho phép vẫn ghi nhận nước đi hợp lệ ngay cả khi còn các ô `from_cells` chưa khớp (quân đứng yên bị che/sót tạm thời). Đồng thời cập nhật `committed_board` theo kiểu **vá tăng dần (incremental)** để giữ nguyên các quân bị sót. |
| `fix_wrong_label_move` | `True` | `3` | Bỏ qua lỗi đổi nhãn cùng phe trên quân đứng yên, kích hoạt Pass 2 khôi phục nước đi bị gán nhầm loại quân cùng phe, và bảo toàn nhãn gốc khi cập nhật `committed_board`. |
| `fix_multi_move_recovery` | `True` | `4` | Cho phép ghi bù nhiều nước đi (ví dụ 2 nước liên tiếp) trong cùng một lần cập nhật ổn định khi khung hình trung gian bị bỏ lỡ. Khi tắt, >1 nước đồng thời sẽ bị bỏ qua. |

### 5.4. Chuyển đổi ký hiệu cờ tướng Việt Nam ↔ UCI (`notation.py`)

- **Hệ tọa độ UCI (`a0`–`i9`)**:
  - `rc_to_uci(r, c)`: cột `0..8` → `'a'..'i'`, hàng `0..9` → `'9'..'0'` (ví dụ `(7, 7) → "h2"`, `(9, 0) → "a0"`, `(0, 8) → "i9"`).
  - `uci_to_rc(sq)`: phép chuyển ngược `c = ord(sq[0]) - ord('a')`, `r = 9 - int(sq[1])`.
- **Quy ước ký hiệu cờ tướng Việt Nam (`format_xiangqi_notation` & `parse_vn_notation_to_rc`)**:
  - Mã chữ cái quân cờ (`PIECE_CHAR_MAP`): Tướng `T`, Sĩ `S`, Tượng/Voi `V`, Mã `M`, Xe `X`, Pháo `P`, Tốt/Binh `B`.
  - Đánh số cột `1..9` **từ phải sang trái theo góc nhìn người đi**:
    - Phe ở dưới bàn: `file = 9 - col` (`col=8 → 1`, `col=0 → 9`).
    - Phe ở trên bàn: `file = col + 1` (`col=0 → 1`, `col=8 → 9`).
  - **Phân biệt Tiền / Hậu**: khi có từ 2 quân cùng loại cùng phe trên cùng 1 cột, thay số cột xuất phát bằng `t` (tiền — quân đứng gần đối phương hơn) hoặc `s` (hậu — quân đứng sau). Ví dụ: `Xt+2`, `Ps.5`.
  - **Hành động & đích đến**:
    - `.` (Bình — đi ngang): luôn ghi **số cột đích** (ví dụ `P2.5`).
    - `+` (Tiến) / `-` (Thoái): quân đi thẳng (`X, P, T, B`) ghi **số bước tiến/thoái** (ví dụ `X1+2`, `B7+1`); quân đi chéo/Mã (`M, V, S`) ghi **số cột đích** (ví dụ `M8+7`, `V3+5`, `S4+5`).
- **Quy đổi & Đánh giá biên bản**:
  - `log_to_uci` đọc file biên bản tiếng Việt (hỗ trợ cả tùy chọn `black_first=True` khi bên Đen đi tiên), mô phỏng lại từng nước đi và xuất chuỗi UCI kèm danh sách thẻ tự sửa lỗi `[GHI BÙ]` / `[SỬA NHÃN:...]`.
  - `diff_uci_moves` dùng `difflib.SequenceMatcher` để căn chỉnh chuỗi UCI thực tế với chuỗi chuẩn, tính `accuracy = matched_count / total * 100%` và liệt kê từng sai lệch theo 3 nhãn `[SAI]`, `[THIẾU]`, `[DƯ]`.

---

## 6. Quản lý tọa độ 4 góc bàn cờ theo độ phân giải (`config.py`)

Khi hiệu chuẩn thủ công bằng `xiangqi-calibrate` hoặc lưu góc từ `--save-corners`, hàm `save_corners` ghi file JSON theo **định dạng mới có `image_size`**:

```json
{
  "corners": [[240, 214], [849, 206], [1001, 775], [101, 795]],
  "image_size": [1080, 1080]
}
```

Khi nạp lại bằng `load_corners(corners_path, target_image_size=(w, h))`:
1. **Tương thích ngược**: đọc được cả định dạng cũ chỉ có danh sách 4 điểm `[[x1, y1], [x2, y2], [x3, y3], [x4, y4]]` lẫn định dạng mới dạng object chứa `"corners"` và `"image_size"`.
2. **Tự động scale theo độ phân giải**: nếu file có `image_size = [saved_w, saved_h]` khác với `target_image_size = (target_w, target_h)`, tọa độ 4 góc tự động được nhân theo tỷ lệ:
   $$x' = x \cdot \frac{\text{target\_w}}{\text{saved\_w}}, \qquad y' = y \cdot \frac{\text{target\_h}}{\text{saved\_h}}$$
   và in thông báo `[THÔNG TIN] Đã tự động scale 4 góc bàn cờ...` ra console.
3. **Cảnh báo lệch khung hình**: nếu file dùng định dạng cũ (không có `image_size`) nhưng có bất kỳ đỉnh nào nằm ngoài `[0, target_w] × [0, target_h]`, hệ thống phát cảnh báo `UserWarning` kèm hướng dẫn hiệu chuẩn lại bằng `xiangqi-calibrate --reselect`.
