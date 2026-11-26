# BÀI TẬP LỚN CSE457 – XỬ LÝ ÂM THANH VÀ TIẾNG NÓI
## Đề tài: Điền biểu mẫu bằng giọng nói cho các trường có cấu trúc
*(Voice-based Form Filling for Structured Fields)*

---

| Thông tin | Chi tiết |
| :--- | :--- |
| **Sinh viên thực hiện** | **Dương Tiến Đạt** |
| **Mã số sinh viên** | **2251172268** |
| **Trường** | Trường Đại học Thủy lợi (TLU) – Khoa Công nghệ Thông tin |
| **Học phần** | CSE457 – Xử lý âm thanh và tiếng nói |
| **Bài báo tham khảo chính** | Dalmia et al. (2026), *FormBharo: Designing and Evaluating a Voice Agent for Conversational Form Filling*, arXiv:2608.06027 |

---

## 1. Cấu trúc mã nguồn

```
BTL_DienBieuMauGiongNoi_2251172268_DuongTienDat/
├── app/
│   ├── __init__.py
│   ├── dsp_pipeline.py      ← Tiền xử lý âm thanh: 16kHz, VAD (STE/ZCR), Spectral Subtraction, MFCC, Spectrogram
│   ├── asr_engine.py        ← Nhận dạng tiếng nói Faster-Whisper & TTS phản hồi (pyttsx3)
│   ├── slot_extractor.py    ← Trích xuất đa trường có cấu trúc + Kiểm tra ràng buộc tất định (Deterministic Validator)
│   └── server.py            ← Web Server Starlette + REST API
├── static/
│   └── index.html           ← Giao diện Web SmartVoice Form (2 biểu mẫu: Tiếp nhận Bệnh nhân & Nhập kho Nhà thuốc)
├── results/
│   ├── figures/             ← Biểu đồ thực nghiệm (Waveform/Spectrogram, SNR, Slot Accuracy)
│   └── audio/               ← File âm thanh mẫu kiểm thử
├── evaluate_btl.py          ← Script chạy thực nghiệm DSP, đánh giá Slot Accuracy và kiểm thử API
├── generate_btl_report.py   ← Script tạo báo cáo Word chuẩn Khóa luận tốt nghiệp ĐH Thủy lợi
├── BTL_DienBieuMauGiongNoi_2251172268.docx ← Báo cáo Word hoàn chỉnh
└── requirements.txt
```

## 2. Hướng dẫn cài đặt và chạy ứng dụng

### Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### Chạy kiểm thử & sinh biểu đồ thực nghiệm
```bash
python evaluate_btl.py
```

### Khởi chạy ứng dụng Web SmartVoice Form
```bash
uvicorn app.server:app --host 127.0.0.1 --port 8000
```
Sau đó mở trình duyệt tại địa chỉ: `http://127.0.0.1:8000`

