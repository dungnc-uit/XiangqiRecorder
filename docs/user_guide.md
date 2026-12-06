# Hướng dẫn sử dụng chi tiết — XiangqiRecorder

Tài liệu này hướng dẫn sử dụng đầy đủ toàn bộ các lệnh CLI trong `pyproject.toml`, cấu hình hệ thống YAML, chạy kiểm thử tự động hàng loạt, công cụ tiền xử lý/gán nhãn và xử lý các sự cố thường gặp.

---

## 1. Danh mục 7 lệnh CLI trong `pyproject.toml`

Sau khi cài đặt gói (`pip install -e ...`), 7 lệnh dòng lệnh sau sẽ khả dụng trong môi trường Python:

| Lệnh CLI | Entrypoint | Chức năng chính |
| :--- | :--- | :--- |
| `xiangqi-record` | `xiangqi_recorder.cli:record_cmd` | Chạy nhận diện quân cờ và ghi biên bản (dùng file góc `--corners` hoặc bật `--auto-init`). |
| `xiangqi-auto-record` | `xiangqi_recorder.cli:auto_record_cmd` | Alias của `xiangqi-record` với `--auto-init` tự động bật sẵn (canh khung bằng 4 quân Xe). |
| `xiangqi-live-test` | `xiangqi_recorder.pipeline.live_runner:main` | Tiến trình thử nghiệm độc lập cho IP Camera độ trễ thấp (`LatestFrameGrabber` + `BoardMotionGate`). |
| `xiangqi-calibrate` | `xiangqi_recorder.tools.calibrate_board:main` | Chọn 4 góc bàn cờ trực quan (lưu kèm `image_size`) và kiểm tra phép chiếu lưới `9×10` theo thời gian thực. |
| `xiangqi-eval` | `xiangqi_recorder.tools.evaluate_log:main` | So sánh biên bản tiếng Việt `.txt` với file UCI chuẩn, hoặc xuất ngược UCI chuẩn sang biên bản `.txt`. |
| `xiangqi-mock-cam` | `xiangqi_recorder.tools.mock_camera:main` | Khởi chạy máy chủ Flask IP Camera giả lập (MJPEG) từ file video có sẵn kèm giao diện web Play/Pause/Crop. |
| `xiangqi-benchmark` | `xiangqi_recorder.tools.run_scenarios:main` | Chạy kiểm thử tự động hàng loạt (`--no-gui`) theo file kịch bản `scenarios*.yaml` và xuất báo cáo Markdown/JSON. |

---

## 2. Tra cứu chi tiết từng lệnh CLI & ví dụ thực tế

### 2.1. `xiangqi-record` và `xiangqi-auto-record`

Hai lệnh dùng chung cùng một bộ tham số (`build_record_parser` trong `cli.py`); `xiangqi-auto-record` chỉ tự động bật sẵn `--auto-init`.

#### Nhóm cờ cơ bản

| Cờ CLI | Kiểu / Lựa chọn | Mặc định | Mô tả |
| :--- | :--- | :--- | :--- |
| `--config` | `PATH` | `configs/default.yaml` *(nếu có)* | Đường dẫn file cấu hình YAML nền. |
| `--backend` | `yolo`, `yolo-hailo`, `ric-cnn-hough`, `ric-cnn-ellipse`, `ric-cnn-onnx-hough`, `ric-cnn-onnx-ellipse` *(hỗ trợ cả dạng `_`)* | Theo YAML (`yolo`) | Chọn backend nhận diện quân cờ. |
| `--source` | `STR` | Theo YAML | Thư mục ảnh tĩnh, file video, chỉ số webcam (`0`) hoặc URL IP Camera (`rtsp://`, `http://`). |
| `--corners` | `PATH` | Theo YAML | File JSON tọa độ 4 góc bàn cờ (không cần khi bật `--auto-init`). |
| `--log` | `PATH` | `outputs/logs/bien_ban.txt` | Đường dẫn file biên bản `.txt` đầu ra. |
| `--model` | `PATH` | Theo YAML / backend | Ghi đè file trọng số (`.pt`, `.hef`, `.pth`, `.onnx`). Đuôi `.hef`/`.onnx` tự kích hoạt backend tương ứng. |
| `--orientation` | `0`, `90_cw`, `90_ccw` | `90_cw` | Góc xoay bàn cờ theo hướng camera. |
| `--red-at-bottom` / `--red-at-top` | Cờ loại trừ nhau | Theo YAML (`false`) | Đặt phe Đỏ ở hàng dưới (hàng 9) hoặc hàng trên (hàng 0). |
| `--anchor-x`, `--anchor-y` | `FLOAT` (`0.0–1.0`) | `0.50`, `0.50` | Tọa độ điểm neo tương đối bên trong bounding box quân cờ. |
| `--conf` | `FLOAT` | `0.5` | Ngưỡng độ tin cậy tối thiểu để chấp nhận quân cờ. |
| `--stable-frames` | `INT` | `12` | Số khung hình liên tiếp giống nhau để chốt trạng thái (khi không bật MotionGate). |
| `--no-gui` | Cờ boolean | `False` | Chạy headless không mở cửa sổ OpenCV (phù hợp server, Raspberry Pi 5, CI). |
| `--max-frames` | `INT` | `None` | Giới hạn số khung hình xử lý tối đa. |

#### Nhóm cờ Auto-Calibration (`--auto-init`)

| Cờ CLI | Mặc định | Mô tả |
| :--- | :--- | :--- |
| `--auto-init` | `False` *(bật sẵn ở `xiangqi-auto-record`)* | Bật chế độ tự canh khung ROI, 4 góc và chiều bàn cờ bằng Sliding Window + 4 quân Xe. |
| `--roi-mode` | `square-crop` | Chế độ chuẩn hóa ROI: `square-crop` (vuông 1:1 từ ảnh gốc, tự fallback đệm phần dư) \| `letterbox` (cắt ôm bàn + đệm viền xám `114` thành 1:1) \| `tight` (cắt sát chữ nhật). |
| `--window-size` | `640` | Kích thước ô cửa sổ trượt (px). |
| `--overlap` | `0.25` | Tỷ lệ chồng lấn giữa các ô trượt (`0.0` đến `< 1.0`). |
| `--roi-padding` | `0.07` | Tỷ lệ lề mở rộng quanh 4 quân Xe khi cắt ROI. |
| `--min-board-area` | `10000.0` | Diện tích tối thiểu (`px²`) của tứ giác 4 quân Xe hợp lệ. |
| `--max-init-attempts` | `None` | Số khung hình thử tối đa trong bước Auto-Calibration. |
| `--init-timeout` | `None` | Thời gian chờ tối đa (giây) cho bước Auto-Calibration. |
| `--retry-interval` | `0.30` | Khoảng nghỉ (giây) giữa các lần thử lại kèm xả buffer trên luồng live. |
| `--save-corners` | `None` | Lưu 4 góc bàn cờ theo hệ tọa độ ROI vừa canh được ra file JSON (kèm `image_size`). |

#### Nhóm cờ Live Stream & Motion Gate

Mặc định `BoardMotionGate` và `LatestFrameGrabber` **tự bật** khi nguồn là IP Camera/webcam (`rtsp://`, `http://`, chỉ số webcam) và **tự tắt** cho thư mục ảnh/file video offline. Dùng các cặp cờ sau để ép bật/tắt khi cần đối chiếu song song:

| Cờ CLI | Mặc định | Mô tả |
| :--- | :--- | :--- |
| `--motion-gate` / `--no-motion-gate` | Tự động theo nguồn | Ép bật hoặc ép tắt `BoardMotionGate` (chỉ giám sát tĩnh bên trong bàn cờ). |
| `--use-grabber` / `--no-grabber` | Tự động theo nguồn | Ép bật hoặc ép tắt luồng nền `LatestFrameGrabber` xả buffer. |
| `--static-duration` | `0.50` | Thời gian (giây) bên trong bàn cờ cần đứng yên sau chuyển động trước khi gọi AI. |
| `--motion-threshold` | `0.40` | Ngưỡng `%` diện tích nội bàn cờ thay đổi giữa 2 khung để coi là đang chuyển động. |
| `--change-threshold` | `0.25` | Ngưỡng `%` khác biệt tối thiểu so với thế cờ trước để kích hoạt AI. |
| `--confirm-detections` | `2` | Số lượt suy luận AI khớp nhau để chốt nước đi khi bật MotionGate. |
| `--heartbeat` | `3.0` | Chu kỳ (giây) quét AI an toàn định kỳ khi bàn cờ đứng yên lâu (`0` để tắt). |
| `--board-margin-cells` | `0.55` | Độ rộng lề mở rộng (theo đơn vị ô cờ) quanh 4 cạnh bàn cờ cho vùng giám sát tĩnh. |
| `--hide-mask-preview` | `False` | Ẩn ô xem trước vùng giám sát tĩnh ở góc dưới-phải cửa sổ GUI. |

#### Phím tắt khi chạy chế độ GUI (`xiangqi-record` / `xiangqi-auto-record`)

- `n` / `p`: chuyển ảnh sau / ảnh trước *(chế độ thư mục ảnh tĩnh)*.
- `1`, `2`, `3`, `4`: bật/tắt độc lập từng cơ chế `auto_fix` (`1:Init`, `2:Miss`, `3:Lbl`, `4:Mul`); `a`: bật/tắt tất cả 4 cơ chế.
- `i` / `k` / `j` / `l`: tinh chỉnh điểm neo `anchor_y` / `anchor_x` bước `±0.02`; `r`: đặt lại điểm neo mặc định.
- `o`: xoay vòng hướng bàn cờ (`0 → 90_cw → 90_ccw`); `f`: đảo chiều Đỏ dưới / Đỏ trên; `s`: đồng bộ cưỡng bức bàn cờ hiện tại (`force_sync_board`).
- `d`: buộc quét AI ngay lập tức; `m`: ẩn/hiện ô xem trước mask nội bàn cờ *(khi bật MotionGate)*.
- `q`: thoát an toàn và giải phóng tài nguyên (bao gồm thiết bị Hailo PCIe).

#### Ví dụ thực tế

```bash
# 1. PC có GUI: chạy YOLO trên video với file góc có sẵn
xiangqi-record --backend yolo \
  --source data/raw_videos/90_60.mkv \
  --corners configs/corners/board_corners_90_60_video.json \
  --orientation 90_cw --red-at-top \
  --log outputs/logs/game_90_60.txt

# 2. PC chạy tự động canh khung 4 quân Xe từ IP Camera (có GUI + lưu lại file góc ROI)
xiangqi-auto-record --backend yolo \
  --source http://127.0.0.1:5000/video_feed \
  --roi-mode square-crop --init-timeout 30 \
  --save-corners configs/corners/auto_roi.json \
  --log outputs/logs/live_auto.txt

# 3. Đối chiếu cùng nguồn IP Camera nhưng TẮT MotionGate (chế độ cũ quét liên tục)
xiangqi-auto-record --backend yolo \
  --source http://127.0.0.1:5000/video_feed \
  --no-motion-gate --log outputs/logs/live_continuous.txt

# 4. Raspberry Pi 5 + Hailo-8L chạy headless (--no-gui) trên video với MotionGate
xiangqi-auto-record --backend yolo-hailo \
  --source data/raw_videos/0_45.mkv \
  --motion-gate --no-gui \
  --log outputs/logs/pi5_yolo_0_45.txt

# 5. Raspberry Pi 5 chạy RIC-CNN ONNX INT8 (Ellipse) chế độ headless
xiangqi-record --backend ric-cnn-onnx-ellipse \
  --source data/experiments/dataset_90_60_adjusted/images \
  --corners configs/corners/board_corners_90_60_adjusted_images.json \
  --orientation 0 --anchor-x 0.20 --anchor-y 0.50 \
  --no-gui --log outputs/logs/pi5_ric_ellipse.txt
```

---

### 2.2. `xiangqi-live-test`

Tái sử dụng toàn bộ bảng cờ tham số của `xiangqi-record`, luôn kích hoạt `BoardMotionGate` để thử nghiệm độc lập trên luồng trực tiếp hoặc video (mặc định bật Auto-Init nếu không truyền `--corners`):

```bash
# Chạy thử nghiệm độ trễ thấp với IP Camera (tự động canh 4 Xe)
xiangqi-live-test --backend yolo --source http://127.0.0.1:5000/video_feed

# Chạy headless trên video với tối đa 500 khung hình
xiangqi-live-test --backend yolo-hailo --source data/raw_videos/0_45.mkv \
  --no-grabber --max-frames 500 --no-gui
```

---

### 2.3. `xiangqi-calibrate`

Công cụ trực quan chọn 4 góc bàn cờ (lưu JSON kèm `image_size`) và quan sát trực tiếp 2 cửa sổ: ảnh gốc có bbox/điểm neo và bàn cờ đã warp `800×900` (thu nhỏ `450×500`) có lưới `9×10` cùng điểm bị loại (`rejected_items`).

| Cờ CLI | Mặc định | Mô tả |
| :--- | :--- | :--- |
| `--config` | `configs/default.yaml` | File cấu hình YAML nền. |
| `--model` | Theo YAML (`models/yolo/yolo_best_v3.pt`) | Đường dẫn trọng số YOLO `.pt` dùng kiểm tra trực quan. |
| `--source` | Theo YAML | Thư mục ảnh, file video, webcam hoặc URL IP Camera. |
| `--corners` | Theo YAML | Đường dẫn file JSON đọc/ghi 4 góc bàn cờ. |
| `--orientation` | Theo YAML (`90_cw`) | Hướng xoay ban đầu: `0`, `90_cw`, `90_ccw`. |
| `--conf` | `0.5` | Ngưỡng tin cậy YOLO. |
| `--anchor-x`, `--anchor-y` | `0.50`, `0.50` | Tọa độ điểm neo khởi đầu. |
| `--max-dist` | `50.0` | Khoảng cách tối đa (px) từ điểm neo chiếu tới giao điểm lưới. |
| `--reselect` | `False` | Ép mở cửa sổ chọn lại 4 góc dù file `--corners` đã tồn tại. |

**Phím tắt trong `xiangqi-calibrate`**:
- Cửa sổ chọn 4 góc: click trái chọn 4 điểm → `Enter`/`Space` xác nhận lưu, `r` chọn lại, `q` hủy.
- Cửa sổ kiểm tra lưới: `w/s/a/d` chỉnh điểm neo `±0.02`, `r` đặt lại neo, `o` xoay hướng, `c` chọn lại 4 góc, `n/p` chuyển ảnh sau/trước, `q` thoát.

```bash
xiangqi-calibrate --source data/raw_videos/90_60.mkv \
  --corners configs/corners/board_corners_90_60_video.json \
  --orientation 90_cw --reselect
```

---

### 2.4. `xiangqi-eval`

Đánh giá file biên bản tiếng Việt so với file UCI chuẩn (`difflib.SequenceMatcher`) hoặc xuất ngược UCI chuẩn ra định dạng biên bản tiếng Việt.

| Cờ CLI | Bắt buộc / Mặc định | Mô tả |
| :--- | :--- | :--- |
| `--uci` | **Bắt buộc** | Đường dẫn file `.txt` chứa chuỗi nước đi UCI chuẩn. |
| `--log` | `None` | Đường dẫn file biên bản tiếng Việt `.txt` cần đánh giá. |
| `--export-log` | `None` | Xuất file UCI chuẩn thành biên bản tiếng Việt `.txt` tại đường dẫn này. |
| `--black-first` | `False` | Bật nếu ván đấu mẫu có bên Đen đi tiên (đổi ánh xạ Đen ↔ Đỏ trong UCI). |
| `--red-at-top` | `False` | Dùng cùng `--export-log` để ghi biên bản theo góc nhìn Đỏ trên (`red_at_bottom=False`). |
| `--hide-corrections` | `False` | Ẩn danh sách thống kê các nước `[GHI BÙ]` và `[SỬA NHÃN]`. |
| `--strict` | `False` | Trả về mã thoát `1` nếu phát hiện bất kỳ sai lệch nào (`[SAI]`, `[THIẾU]`, `[DƯ]`). |

```bash
# Đánh giá biên bản và báo lỗi (exit code 1) nếu có bất kỳ nước sai/thiếu/dư nào
xiangqi-eval --uci data/raw_videos/base_line_log/90_60_uci_log.txt \
  --log outputs/logs/bien_ban.txt --strict

# Xuất file UCI chuẩn sang biên bản tiếng Việt dễ đọc
xiangqi-eval --uci data/raw_videos/base_line_log/90_60_uci_log.txt \
  --export-log outputs/logs/baseline_vn.txt --red-at-top
```

---

### 2.5. `xiangqi-mock-cam`

Chạy máy chủ Flask giả lập IP Camera MJPEG từ file video cục bộ để kiểm thử pipeline live mà không cần camera thật.

| Cờ CLI | Mặc định | Mô tả |
| :--- | :--- | :--- |
| `--video` | `data/raw_videos/90_60.mkv` | Đường dẫn file video nguồn. |
| `--host` | `0.0.0.0` | Địa chỉ lắng nghe của Flask server. |
| `--port` | `5000` | Cổng HTTP. |

**Các endpoint HTTP của `xiangqi-mock-cam`**:
- `GET /`: Giao diện web điều khiển (Play, Pause, Reset và kéo khung cắt Crop trực tiếp).
- `GET /video_feed`: Luồng MJPEG đã áp dụng khung cắt Crop (dùng làm `--source` cho `xiangqi-record` / `xiangqi-auto-record`).
- `GET /raw_feed`: Luồng MJPEG gốc chưa cắt.
- `GET /api/info`: Trả JSON trạng thái (`WAITING | PLAYING | PAUSED | FINISHED`), kích thước khung hình, vùng crop hiện tại.
- `POST /api/crop`: Đặt vùng cắt `{"x": ..., "y": ..., "w": ..., "h": ...}` hoặc xóa vùng cắt `{"reset": true}`.
- `POST /control/<action>`: Điều khiển phát lại với `<action>` là `play`, `pause` hoặc `reset`.

```bash
xiangqi-mock-cam --video data/raw_videos/90_60.mkv --host 0.0.0.0 --port 5000
```

---

### 2.6. `xiangqi-benchmark`

Chạy tự động hàng loạt toàn bộ kịch bản trong file YAML (`no_gui=True`), so sánh UCI và xuất bảng tổng hợp kèm báo cáo Markdown/JSON. Trả về mã thoát `0` nếu tất cả kịch bản đều `PASS`, ngược lại trả về `1`.

| Cờ CLI | Mặc định | Mô tả |
| :--- | :--- | :--- |
| `--scenarios` | `configs/scenarios.yaml` | File YAML chứa danh sách kịch bản kiểm thử. |
| `--config` | `configs/default.yaml` *(nếu có)* | File cấu hình YAML nền dùng làm giá trị cơ sở. |
| `--min-accuracy` | `100.0` | Ngưỡng độ chính xác tối thiểu (`0.0–100.0%`) để đánh giá `PASS`. |
| `--report-format` | `md` | Định dạng báo cáo: `md`, `json`, `both`, hoặc `none`. |
| `--report-dir` | `outputs/reports` | Thư mục lưu báo cáo tự động (`benchmark_<YYYYMMDD_HHMMSS>.<ext>`). |
| `--report-out` | `None` | Ghi đè đường dẫn file báo cáo *(chỉ áp dụng khi `--report-format` là `md` hoặc `json`)*. |
| `--only` | `None` | Chỉ chạy các kịch bản có đúng `name` được liệt kê (nhận nhiều tên). |
| `--verbose-diff` | `False` | In chi tiết từng nước `[SAI]`/`[THIẾU]`/`[DƯ]` ra terminal. |

```bash
# Chạy toàn bộ kịch bản mẫu cho Pi 5 và xuất cả Markdown lẫn JSON
xiangqi-benchmark --scenarios configs/scenarios_adjusted_images_rpi5.yaml \
  --config configs/pi5_hailo.yaml \
  --report-format both --verbose-diff

# Chỉ chạy lại 2 kịch bản cụ thể
xiangqi-benchmark --scenarios configs/scenarios.example.yaml \
  --only demo_yolo_90cw_static demo_ric_cnn_ellipse_90cw
```

---

## 3. Hướng dẫn cấu hình YAML

### 3.1. File cấu hình hệ thống (`configs/default.yaml` & `configs/pi5_hailo.yaml`)

Cấu trúc file YAML ánh xạ trực tiếp tới dataclass `AppConfig` trong `src/xiangqi_recorder/config.py`:

```yaml
backend: yolo_hailo  # yolo | yolo_hailo | ric_cnn_hough | ric_cnn_ellipse | ric_cnn_onnx_hough | ric_cnn_onnx_ellipse
source: "http://127.0.0.1:5000/video_feed"
corners_file: "configs/corners/board_corners_90_60_cropted.json"
log_file: "outputs/logs/bien_ban.txt"

board:
  orientation: "90_cw"        # "0" | "90_cw" | "90_ccw"
  red_at_bottom: false        # true = Đỏ ở dưới (hàng 9), false = Đỏ ở trên (hàng 0)
  anchor_x: 0.50              # Điểm neo ngang trong bbox (0.0 -> 1.0)
  anchor_y: 0.50              # Điểm neo dọc trong bbox (0.0 -> 1.0)
  max_dist_threshold: 50.0    # Khoảng cách tối đa (px) từ điểm chiếu tới giao điểm lưới
  stable_frames_required: 12  # Số khung hình ổn định liên tiếp (khi tắt MotionGate)

auto_fix:
  fix_init_board: true
  fix_missing_pieces: true
  fix_wrong_label_move: true
  fix_multi_move_recovery: true

yolo:
  model_path: "models/yolo/yolo11m_chess_v1.3.hef"  # Trên PC: "models/yolo/yolo_best_v3.pt"
  imgsz: 640
  conf_threshold: 0.5
  iou_threshold: 0.45                 # Ngưỡng Class-Agnostic NMS cho Hailo YOLO
  classes_path: "configs/classes.txt" # Tùy chọn; mặc định dùng bảng 16 lớp chuẩn

ric_cnn:
  model_path: "models/ric_cnn/ric_cnn_int8.onnx"    # Trên PC: "models/ric_cnn/best_model.pth"
  conf_threshold: 0.5
  crop_box_size: 56
  onnx_threads: 4                     # Số luồng intra-op ONNX Runtime (tối ưu 4 nhân Pi 5)
  hough:
    dp: 1
    min_dist: 30
    param1: 100
    param2: 20
    min_radius: 18
    max_radius: 26
  ellipse:
    min_axis: 22
    max_axis: 72
    max_aspect_ratio: 1.8
    min_dist: 32
    canny_low: 25
    canny_high: 100
```

> **Thứ tự ưu tiên tham số**: Cờ dòng lệnh CLI > File YAML truyền qua `--config` > `configs/default.yaml` (nếu tồn tại) > Giá trị mặc định trong `AppConfig`.

### 3.2. Cách viết file kịch bản `scenarios*.yaml` cho `xiangqi-benchmark`

File kịch bản có thể là một mapping chứa khóa `scenarios: [...]` hoặc trực tiếp là một danh sách YAML. Các giá trị cơ sở lấy từ `--config` / `configs/default.yaml` (không dùng khóa `defaults` ở cấp cao nhất).

| Trường trong mỗi kịch bản | Bắt buộc | Mặc định | Ghi chú |
| :--- | :---: | :--- | :--- |
| `name` | Có | — | Tên định danh duy nhất của kịch bản. |
| `backend` | Có | — | Một trong 6 backend hỗ trợ (`yolo`, `yolo-hailo`, `ric-cnn-hough`, `ric-cnn-ellipse`, `ric-cnn-onnx-hough`, `ric-cnn-onnx-ellipse`). |
| `source` | Có | — | Đường dẫn thư mục ảnh, video hoặc URL IP Camera. |
| `corners` | Có | — | File JSON tọa độ 4 góc bàn cờ. |
| `uci_log` *(khuyến nghị)* | Có *(hoặc `baseline_uci`)* | `None` | Đường dẫn file `.txt` chứa chuỗi nước đi UCI chuẩn. |
| `baseline_uci` *(tương thích cũ)* | Dự phòng | `None` | Chấp nhận đường dẫn file `.txt` hoặc chuỗi UCI nội tuyến phân cách bằng dấu cách. |
| `orientation` | Không | `"90_cw"` | `"0"`, `"90_cw"`, hoặc `"90_ccw"`. |
| `red_at_bottom` | Không | `false` | `true` (Đỏ dưới) / `false` (Đỏ trên). |
| `log` | Không | `outputs/logs/benchmark/<name>.txt` | Đường dẫn file biên bản xuất ra. |
| `model` | Không | Theo `--config` / backend | Ghi đè trọng số mô hình (`.pt`, `.hef`, `.pth`, `.onnx`). |
| `conf` | Không | Theo `--config` | Ghi đè ngưỡng độ tin cậy. |
| `anchor_x`, `anchor_y` | Không | Theo `--config` | Ghi đè điểm neo (ví dụ góc nghiêng `90_60` thường đặt `anchor_x: 0.20`). |
| `stable_frames` | Không | Theo `--config` | Ghi đè `board.stable_frames_required`. |
| `black_first` | Không | `false` | `true` nếu bên Đen đi trước trong ván đấu mẫu. |
| `min_accuracy` | Không | `--min-accuracy` (`100.0`) | Ghi đè ngưỡng `PASS` (%) riêng cho kịch bản. |
| `max_frames` | Không | `None` | Giới hạn số khung hình xử lý. |

Ví dụ mẫu (rút gọn từ `configs/scenarios.example.yaml` và `configs/scenarios_adjusted_images_rpi5.yaml`):

```yaml
scenarios:
  - name: "yolo_hailo_0_45_adjusted"
    backend: "yolo-hailo"
    source: "data/experiments/dataset_0_45_adjusted/images"
    corners: "configs/corners/board_corners_0_45_adjusted_images.json"
    uci_log: "data/raw_videos/base_line_log/0_45_uci_log.txt"
    orientation: "0"
    red_at_bottom: false
    log: "outputs/logs/yolo_hailo_0_45.txt"
    anchor_x: 0.50
    anchor_y: 0.50
    min_accuracy: 95.0
```

---

## 4. Công cụ tiền xử lý (`preprocessing/`) & Hỗ trợ nhãn (`tools/`)

Các module sau có entrypoint `python -m <module>` trực tiếp (không nằm trong `[project.scripts]`):

### 4.1. Tiền xử lý dữ liệu (`src/xiangqi_recorder/preprocessing/`)

1. **Trích xuất khung hình bàn cờ tĩnh từ video (`static_scenes.py`)**:
   ```bash
   python -m xiangqi_recorder.preprocessing.static_scenes data/raw_videos/90_60.mkv \
     -o data/extracted_frames --method shadow_invariant \
     --static-sec 1.0 --interval-sec 0.2 --crop-output
   ```
   - Cờ hỗ trợ: `video` (bắt buộc), `-o/--output-dir` (`extracted_frames`), `--method` (`shadow_invariant` \| `basic`), `--static-sec` (`1.0`), `--interval-sec` (`0.2`), `--roi X Y W H`, `--no-roi-gui`, `--crop-output`, `--quiet`.

2. **Cắt ảnh hàng loạt theo tỷ lệ cố định (`crop.py`)**:
   ```bash
   # Mở cửa sổ kéo/chỉnh vùng cắt trực quan (WASD 5px, mũi tên 1px, +/- thu phóng, ENTER xác nhận)
   python -m xiangqi_recorder.preprocessing.crop data/raw_frames data/cropped_640 \
     --ratio 1:1 --width 640

   # Hoặc chạy tự động không mở GUI bằng --crop-box
   python -m xiangqi_recorder.preprocessing.crop data/raw_frames data/cropped_640 \
     --ratio 1:1 --width 640 --crop-box 420 0 1080 1080
   ```
   - Cờ hỗ trợ: `input_dir`, `output_dir`, `--ratio` (`1:1`), `--width` (`640`), `--crop-box X Y W H`.

3. **Nắn phối cảnh bàn cờ về khung vuông (`warp.py`)**:
   ```bash
   python -m xiangqi_recorder.preprocessing.warp data/raw_frames data/warped_640 \
     --camera-view side_cw --board-width 305.0 --board-height 345.0 \
     --max-size 640 --padding-ratio 0.03
   ```
   - Cờ hỗ trợ: `input_dir`, `output_dir`, `--camera-view` (`front` \| `side_cw` \| `side_ccw`), `--board-width` (`305.0`), `--board-height` (`345.0`), `--max-size` (`640`), `--padding-ratio` (`0.03`).

4. **Tổng hợp dữ liệu huấn luyện YOLO nhân tạo (`augmentation.py`)**:
   ```bash
   python -m xiangqi_recorder.preprocessing.augmentation \
     --dataset-dir data/dataset --bg-dir data/empty_background \
     --out-dir data/synthetic_dataset --num-images 150 --target-size 640 --seed 42
   ```
   - Cờ hỗ trợ: `--dataset-dir` (`data/dataset`), `--bg-dir` (`data/empty_background`), `--out-dir` (`data/synthetic_dataset`), `--num-images` (`150`), `--target-size` (`640`), `--seed`.
   - Tự động trích ngân hàng quân cờ (14 lớp hợp lệ, loại bỏ `7: None` và `15: intersection`) + mảnh nền âm tính, xoay ngẫu nhiên `0–360°`, co giãn `0.85–1.15`, làm mềm biên elip và lọc trùng lặp theo IoU (`<= 0.05`).

### 4.2. Công cụ hỗ trợ gán nhãn (`src/xiangqi_recorder/tools/`)

1. **Tự động kế thừa nhãn LabelMe JSON giữa các khung hình liên tiếp (`label_sync.py`)**:
   ```bash
   python -m xiangqi_recorder.tools.label_sync data/frames_to_label --poll-interval 0.3
   ```
   - Khi bạn lưu file `.json` cho ảnh thứ `i` trong LabelMe, công cụ tự động sao chép sang ảnh `i+1` (cập nhật `imagePath` và đặt `imageData: null`) nếu ảnh kế tiếp chưa được chỉnh tay, giúp giảm mạnh thời gian gán nhãn ván cờ.

2. **Quy đổi nhãn YOLO sau khi cắt vuông trung tâm (`label_crop_adjust.py`)**:
   ```bash
   python -m xiangqi_recorder.tools.label_crop_adjust data/labels_16_9 data/labels_square \
     --orig-w 1920 --orig-h 1080
   ```
   - Chuyển tọa độ chuẩn hóa YOLO `.txt` từ khung hình chữ nhật `orig_w × orig_h` sang khung vuông trung tâm `orig_h × orig_h`, tự cắt biên `[0, 1]`, bỏ qua file `classes.txt` và các box có tâm rơi ra ngoài vùng cắt.

---

## 5. Xử lý sự cố thường gặp (Troubleshooting)

### 5.1. Lệch độ phân giải file `board_corners*.json`
- **Biểu hiện**: Hệ thống in `[CẢNH BÁO] File góc '...' dùng định dạng cũ (không có 'image_size') nhưng có tọa độ vượt ngoài kích thước khung hình hiện tại...` hoặc các quân cờ bị chiếu lệch khỏi giao điểm lưới `9×10`.
- **Nguyên nhân**: File góc được lưu theo định dạng mảng cũ `[[x1, y1], ...]` ở một độ phân giải khác (ví dụ `1920×1080`) nhưng chạy trên ảnh đã resize (ví dụ `640×640`).
- **Cách khắc phục**: Hiệu chuẩn lại một lần bằng `xiangqi-calibrate --reselect --source <SOURCE> --corners <JSON_PATH>` để lưu file theo định dạng mới có `"image_size": [width, height]`. Từ đó về sau, `load_corners` sẽ tự động scale tọa độ khi thay đổi độ phân giải.

### 5.2. Lỗi không đủ / dư 4 quân Xe hoặc hình học bất thường khi `--auto-init`
- **Biểu hiện**: Console liên tục báo `Chưa đủ 4 quân Xe`, `Phát hiện dư quân Xe`, `4 quân Xe không tạo thành tứ giác lồi hợp lệ`, `Diện tích tứ giác bàn cờ quá nhỏ`, hoặc `2 Xe cùng màu nằm chéo góc`.
- **Nguyên nhân & cách xử lý**:
  - Đảm bảo **bàn cờ đang ở thế khởi đầu** (4 quân Xe nằm ở 4 góc ngoài cùng) và không bị tay người chơi che khuất.
  - Nếu quân Xe bị nhận diện thiếu ở vùng mép ô trượt hoặc thiếu sáng: giảm nhẹ `--conf` (ví dụ `0.40`), tăng `--overlap` (ví dụ `0.30`–`0.35`), hoặc kiểm tra `--window-size 640`.
  - Nếu camera đặt xa khiến diện tích bàn cờ nhỏ: hạ `--min-board-area` (mặc định `10000.0`).
  - Khi chạy tự động không giám sát (script/service), luôn đặt `--init-timeout 30` hoặc `--max-init-attempts 50` để tránh chờ vô hạn.

### 5.3. Lỗi thiếu `hailo_platform` hoặc kẹt thiết bị PCIe trên Raspberry Pi 5
- **Biểu hiện**: `ImportError: Không tìm thấy thư viện 'hailo_platform' (HailoRT)` hoặc lỗi không mở được `VDevice` trên Hailo-8L.
- **Cách khắc phục**:
  1. Kiểm tra gói hệ thống: `sudo apt install -y hailo-all python3-hailort` và kiểm tra phần cứng bằng `hailortcli fw-control identify`.
  2. Kiểm tra venv có được tạo bằng `--system-site-packages` hay không (`include-system-site-packages = true` trong file `pyvenv.cfg`). Nếu không, tạo lại venv theo mục cài đặt Pi 5 trong `README.md`.
  3. Không chạy đồng thời 2 tiến trình `yolo-hailo` cùng chiếm một thiết bị Hailo PCIe; khi dừng tiến trình, dùng phím `q` hoặc `Ctrl+C` bình thường để khối `finally` gọi `detector.close()` giải phóng `VDevice` sạch sẽ.

### 5.4. Chuyển động bên ngoài bàn cờ làm nhiễu chế độ tĩnh hoặc video bị trễ/nhảy cóc
- **Cách khắc phục**:
  - Trên IP Camera, đảm bảo đang bật `BoardMotionGate` và `LatestFrameGrabber` (mặc định bật tự động cho URL `rtsp://`/`http://`; với file video offline có thể ép bật bằng `--motion-gate`).
  - Nếu người chơi để tay rất sát mép bàn cờ, giảm `--board-margin-cells` (mặc định `0.55`, có thể giảm về `0.40`) hoặc chuyển `--roi-mode letterbox` để không cắt vùng ngoài bàn cờ.
  - Nếu ánh sáng đèn nhấp nháy gây kích hoạt chuyển động giả, tăng nhẹ `--motion-threshold` (ví dụ từ `0.40` lên `0.60`).

### 5.5. Kiểm tra toàn bộ hệ thống bằng `pytest`

Cấu hình kiểm thử nằm tại `[tool.pytest.ini_options]` trong `pyproject.toml` (`testpaths = ["tests"]`, `addopts = "-ra -q"`, marker `integration` và `slow`). Toàn bộ bộ kiểm thử hiện có **121 test** (119 unit test trong 13 file ở `tests/unit/` + 2 integration test ở `tests/integration/`) và **không cần phần cứng Hailo-8L** để chạy:

```bash
# Chạy toàn bộ 121 bài kiểm thử (hiển thị chi tiết từng test)
pytest -v

# Chỉ chạy bộ unit test nhanh (bỏ qua integration test)
pytest -v -m "not integration"

# Chạy riêng kiểm thử backend Pi 5 / Hailo-8L (bao gồm smoke test thật với ric_cnn_int8.onnx)
pytest -v tests/unit/test_edge_detectors.py

# Chạy riêng kiểm thử Auto-Calibration 4 quân Xe & luồng Live MotionGate
pytest -v tests/unit/test_auto_init.py tests/unit/test_live_stream.py

# Chạy kèm báo cáo độ phủ mã nguồn (cần cài nhóm [dev])
pytest --cov=xiangqi_recorder --cov-report=term-missing
```
