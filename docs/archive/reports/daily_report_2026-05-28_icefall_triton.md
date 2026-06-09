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
- Đã khởi động Docker Desktop, pull được `nvcr.io/nvidia/tritonserver:24.07-py3`.
- Đã sửa runtime script để Triton Python backend dùng `TRITON_ASR_EXTRA_SITE` và `LD_PRELOAD` cho `libstdc++.so.6`, tránh lỗi import `numpy`/`kaldifeat`.
- Đã chạy Triton container thật, model `transducer` READY, health endpoint HTTP 200.
- Đã chạy client gRPC thật, transcript audio mẫu khớp LibriSpeech.
- Đã chạy benchmark Triton thật với batch size 1/2/4/8 và lưu artifact trong `docs/triton_asr_benchmark_results.md`.
