# Triton Python Beam Backend

## Cấu trúc

```text
models/triton_beam_asr_model_repository/
  transducer/
    config.pbtxt
    1/
      model.py
      custom_beam_decode.py
      encoder.onnx
      decoder.onnx
      joiner.onnx
      tokens.txt
```

## Luồng chạy

- Client gửi audio mono 16 kHz dạng `float32` vào input `AUDIO`.
- Client gửi sample rate vào input `SAMPLE_RATE`.
- Triton gọi `TritonPythonModel.execute()`.
- `execute()` gọi decoder custom trong `custom_beam_decode.py`.
- Decoder tạo fbank 80 chiều từ waveform.
- `encoder.onnx` biến fbank thành encoder frames.
- Với từng frame, beam search giữ `beam_size` hypothesis tốt nhất.
- Mỗi hypothesis lấy 2 token context cuối để chạy `decoder.onnx`.
- `joiner.onnx` chấm điểm vocab cho từng hypothesis.
- Beam search chọn các nhánh có tổng log-prob cao nhất.
- Kết quả token được chuyển thành text bằng `tokens.txt`.

## Vì sao không dùng Sherpa

- `sherpa-onnx` đã được dùng để kiểm chứng ONNX đúng, nhưng backend này không gọi `sherpa-onnx`.
- Beam search được viết trực tiếp bằng Python + ONNX Runtime.
- Logic decode nằm trong Triton Python backend, đúng tại `TritonPythonModel.execute()`.

## Đổi accuracy/speed

- Beam search chính xác hơn greedy search vì giữ nhiều nhánh ứng viên.
- Beam search chậm hơn greedy search vì mỗi frame phải chấm điểm nhiều hypothesis.
- `beam_size=4` là mức cân bằng ban đầu.
- Tăng `BEAM_SIZE` trong `config.pbtxt` có thể tăng accuracy nhưng sẽ chậm hơn.

## Phụ thuộc runtime

Triton Python backend cần môi trường Python có các package:

```text
onnxruntime
kaldifeat
torch
numpy
```

Các package này đã có trong `.venv-icefall310` để test local. Khi chạy trong Triton container thật, cần cài cùng dependency vào container hoặc tạo Python execution environment riêng cho Triton Python backend.
