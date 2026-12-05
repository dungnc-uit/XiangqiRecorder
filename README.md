# XiangqiRecorder

Hệ thống tự động nhận diện quân cờ tướng từ ảnh, video hoặc luồng IP Camera và ghi biên bản ván đấu (ký hiệu cờ tướng Việt Nam & UCI).

## Cấu trúc dự án

- `src/xiangqi_recorder/recognition/`: Lõi nhận diện quân cờ (YOLO, RIC-CNN + HoughCircles / Ellipse).
- `src/xiangqi_recorder/board/`: Biến đổi Homography, luật hình học, chuyển đổi ký hiệu VN/UCI, suy luận nước đi và ghi biên bản.
- `src/xiangqi_recorder/pipeline/`: Luồng chạy nhận diện (hỗ trợ cả GUI và `--no-gui`) và trực quan hóa HUD.
- `src/xiangqi_recorder/preprocessing/`: Trích xuất khung hình tĩnh, cắt ảnh theo tỉ lệ, nắn phối cảnh bàn cờ và tăng cường dữ liệu tổng hợp.
- `src/xiangqi_recorder/tools/`: Công cụ hiệu chỉnh 4 góc bàn cờ, so sánh biên bản UCI, đồng bộ nhãn, chỉnh nhãn YOLO và giả lập IP Camera.
- `configs/`: File cấu hình hệ thống (`default.yaml`), cấu hình dataset (`dataset.yaml`), danh sách lớp (`classes.txt`) và tọa độ góc bàn cờ (`corners/`).
- `models/`: Trọng số mô hình (`yolo/`, `ric_cnn/`).
- `data/`: Video gốc và các bộ dữ liệu huấn luyện/thực nghiệm.
- `outputs/`: Biên bản và kết quả đầu ra.
- `tests/`: Bộ kiểm thử đơn vị và tích hợp với `pytest`.

## Cài đặt phát triển

```bash
pip install -e ".[all,dev]"
```
