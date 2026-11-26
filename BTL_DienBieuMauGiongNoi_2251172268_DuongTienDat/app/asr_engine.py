"""
asr_engine.py
=============
Module Nhận dạng tiếng nói (ASR) và Phản hồi giọng nói (TTS):
- Hỗ trợ Faster-Whisper (tiny/base) để nhận dạng tệp WAV tải lên hoặc thu âm từ microphone.
- Tự động tạo âm thanh mẫu tiếng nói (TTS) bằng pyttsx3 để kiểm thử pipeline end-to-end.

Sinh viên: Dương Tiến Đạt - MSSV: 2251172268
"""

import os
import tempfile
import pyttsx3

_WHISPER_MODEL = None


def get_whisper_model(model_size="base"):
    """Nạp mô hình Faster-Whisper (lazy loading để tiết kiệm RAM)."""
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        from faster_whisper import WhisperModel
        _WHISPER_MODEL = WhisperModel(model_size, device="cpu", compute_type="int8")
    return _WHISPER_MODEL


def transcribe_audio_file(audio_path, language="vi", model_size="base"):
    """
    Chuyển đổi tệp âm thanh 16kHz thành văn bản (Speech-to-Text) bằng Faster-Whisper.
    Trả về dict gồm transcript, ngôn ngữ phát hiện và độ tin cậy trung bình.
    """
    model = get_whisper_model(model_size=model_size)
    segments, info = model.transcribe(audio_path, language=language, beam_size=5, vad_filter=True)
    seg_list = list(segments)
    text = " ".join(seg.text.strip() for seg in seg_list).strip()
    avg_prob = 0.0
    if seg_list:
        import math
        avg_prob = sum(math.exp(seg.avg_logprob) for seg in seg_list) / len(seg_list)
    return {
        "transcript": text,
        "language": getattr(info, "language", language),
        "confidence": round(float(avg_prob), 4),
    }


def synthesize_tts_wav(text, out_path, rate=155):
    """Tổng hợp giọng nói xác nhận (TTS) ra tệp WAV."""
    eng = pyttsx3.init()
    eng.setProperty("rate", rate)
    eng.save_to_file(text, out_path)
    eng.runAndWait()
    eng.stop()
    del eng
    return out_path

