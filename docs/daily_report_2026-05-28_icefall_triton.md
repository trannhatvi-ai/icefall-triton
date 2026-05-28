# Daily Report - Icefall Triton ASR

Ngày: 2026-05-28

## Hôm qua

- Chuyển toàn bộ phần Icefall/Triton về đúng project `icefall-triton`.
- Tạo bộ script và tài liệu ban đầu cho pipeline offline ASR qua Triton.
- Chuẩn bị môi trường Ubuntu/WSL và cài các dependency cơ bản.
- Tải được model thật, tokenizer và audio test thật từ Hugging Face.
- Phát hiện checkpoint ban đầu bị sai vì chỉ là file pointer rất nhỏ.
- Xác định Docker WSL integration là blocker chính khiến chưa chạy được Triton.
- Ghi nhận benchmark và transcript vẫn chưa có kết quả thật vì runtime chưa chạy xong.

## Hôm nay

- Sửa Docker WSL integration để Ubuntu gọi được Docker daemon.
- Kiểm tra Docker chạy được bằng container test cơ bản.
- Kiểm tra Docker container nhìn thấy GPU RTX 3050.
- Sửa hướng dùng checkpoint đúng để tránh export nhầm file pointer.
- Xác định môi trường Python hiện tại không phù hợp với Icefall/k2 cũ.
- Chuyển hướng sang dùng Docker image Icefall chính thức để có đúng runtime.
- Tiếp tục tải image runtime, sau đó export ONNX, chạy Triton, chạy client và benchmark thật.
