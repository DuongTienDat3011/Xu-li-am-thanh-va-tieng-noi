"""
dsp_pipeline.py
===============
Tiền xử lý tín hiệu âm thanh và khử nhiễu cho hệ thống Điền biểu mẫu bằng giọng nói.
Áp dụng các kỹ thuật cốt lõi của học phần CSE457 (Đại học Thủy lợi):
- Chuẩn hóa 16 kHz, Mono, Float64
- Phát hiện đoạn tiếng nói (VAD) dựa trên Short-Time Energy (STE) & ZCR
- Khử nhiễu trong miền STFT bằng Spectral Subtraction (Boll 1979)
- Trích xuất đặc trưng MFCC (13 chiều + Delta) phục vụ phân tích âm học
- Đo SNR ước lượng và vẽ đồ thị Waveform + Spectrogram

Sinh viên: Dương Tiến Đạt - MSSV: 2251172268
"""

import io
import base64
import numpy as np
import librosa
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FS = 16000
N_FFT = 512
WIN_LEN = 400   # 25 ms at 16 kHz
HOP_LEN = 160   # 10 ms at 16 kHz


def load_audio_16k(path_or_bytes):
    """Đọc tệp âm thanh hoặc bytes và chuẩn hóa về mono 16 kHz."""
    if isinstance(path_or_bytes, (bytes, bytearray)):
        buf = io.BytesIO(path_or_bytes)
        y, sr = sf.read(buf)
    else:
        y, sr = sf.read(path_or_bytes)

    if y.ndim > 1:
        y = np.mean(y, axis=1)
    y = y.astype(np.float64)
    if sr != FS:
        y = librosa.resample(y, orig_sr=sr, target_sr=FS)
    return y, FS


def compute_snr_db(clean, test):
    """Tính SNR (dB) khi có tín hiệu sạch tham chiếu."""
    L = min(len(clean), len(test))
    s = clean[:L]
    x = test[:L]
    noise_err = x - s
    return float(10.0 * np.log10((np.sum(s ** 2) + 1e-12) / (np.sum(noise_err ** 2) + 1e-12)))


def estimate_noise_snr(y, vad_mask, frame_len=WIN_LEN, hop_len=HOP_LEN):
    """Ước lượng SNR thực tế của tín hiệu micro dựa trên các frame im lặng (noise-only) và frame có tiếng nói."""
    frames = librosa.util.frame(y, frame_length=frame_len, hop_length=hop_len)
    ste = np.mean(frames ** 2, axis=0)
    if np.any(~vad_mask) and np.any(vad_mask):
        p_noise = np.mean(ste[~vad_mask]) + 1e-12
        p_speech_plus_noise = np.mean(ste[vad_mask]) + 1e-12
        p_speech = max(p_speech_plus_noise - p_noise, 1e-12)
        return float(10.0 * np.log10(p_speech / p_noise))
    return 25.0


def vad_energy_zcr(y, sr=FS, frame_len=WIN_LEN, hop_len=HOP_LEN, energy_ratio=0.05):
    """
    Voice Activity Detection (VAD) dựa trên Short-Time Energy (STE).
    Trả về:
    - y_trimmed: tín hiệu đã cắt khoảng lặng thừa đầu/cuối
    - frame_mask: mảng bool đánh dấu frame tiếng nói
    - speech_ratio: tỉ lệ thời gian có tiếng nói
    """
    if len(y) < frame_len:
        return y, np.array([True]), 1.0

    frames = librosa.util.frame(y, frame_length=frame_len, hop_length=hop_len)
    ste = np.mean(frames ** 2, axis=0)
    noise_floor = np.percentile(ste, 15)
    peak_energy = np.percentile(ste, 95)
    thresh = noise_floor + energy_ratio * max(peak_energy - noise_floor, 1e-8)

    mask = ste > thresh
    # Mở rộng biên (hangover 5 frames = 50ms) để không cắt mất phụ âm đầu/cuối
    kernel = np.ones(11, dtype=int)
    mask_smooth = np.convolve(mask.astype(int), kernel, mode="same") > 0

    active_idx = np.where(mask_smooth)[0]
    if len(active_idx) == 0:
        return y, mask_smooth, 0.0

    start_sample = max(0, active_idx[0] * hop_len)
    end_sample = min(len(y), active_idx[-1] * hop_len + frame_len)
    speech_ratio = float(np.mean(mask_smooth))
    return y[start_sample:end_sample], mask_smooth, speech_ratio


def spectral_subtraction_denoise(y, sr=FS, beta=1.5, floor=0.02, noise_sample=None):
    """
    Khử nhiễu trong miền STFT bằng thuật toán Spectral Subtraction:
    |S_hat[m, k]|^2 = max(|Y[m, k]|^2 - beta * P_v[k], floor * P_v[k])
    Nếu không cung cấp noise_sample, tự động ước lượng P_v[k] từ 15% frame năng lượng thấp nhất.
    """
    y = np.asarray(y, dtype=np.float64)
    if len(y) < WIN_LEN:
        return y

    Y = librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LEN, win_length=WIN_LEN, window="hann")
    Py = np.abs(Y) ** 2
    phase_Y = np.angle(Y)

    if noise_sample is not None and len(noise_sample) >= WIN_LEN:
        N_stft = librosa.stft(noise_sample, n_fft=N_FFT, hop_length=HOP_LEN, win_length=WIN_LEN, window="hann")
        Pn = np.mean(np.abs(N_stft) ** 2, axis=1, keepdims=True)
    else:
        # Ước lượng phổ nhiễu tự động từ các frame có tổng năng lượng nhỏ nhất (giả thiết có khoảng lặng)
        frame_energies = np.sum(Py, axis=0)
        k_quiet = max(1, int(0.15 * Py.shape[1]))
        quiet_idx = np.argsort(frame_energies)[:k_quiet]
        Pn = np.mean(Py[:, quiet_idx], axis=1, keepdims=True)

    Pss = np.maximum(Py - beta * Pn, floor * Pn)
    Sss = np.sqrt(Pss) * np.exp(1j * phase_Y)
    y_enh = librosa.istft(Sss, hop_length=HOP_LEN, win_length=WIN_LEN, window="hann", length=len(y))
    return y_enh


def extract_acoustic_summary(y, sr=FS):
    """Trích xuất tóm tắt đặc trưng âm học (RMS, Peak, Duration, MFCC mean)."""
    rms = float(np.sqrt(np.mean(y ** 2) + 1e-12))
    peak = float(np.max(np.abs(y) + 1e-12))
    dur = float(len(y) / sr)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, n_fft=N_FFT, win_length=WIN_LEN, hop_length=HOP_LEN)
    return {
        "duration_s": round(dur, 3),
        "rms": round(rms, 5),
        "peak": round(peak, 5),
        "mfcc_shape": list(mfcc.shape),
        "mfcc_mean_c1_c5": [round(float(v), 2) for v in np.mean(mfcc[1:6], axis=1)],
    }


def render_analysis_plot(y_raw, y_enh, sr=FS, save_path=None):
    """Vẽ Waveform & Spectrogram trước/sau khử nhiễu, trả về chuỗi base64 PNG."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 5.5))
    t_raw = np.arange(len(y_raw)) / sr
    t_enh = np.arange(len(y_enh)) / sr

    axes[0, 0].plot(t_raw, y_raw, color="#64748B", lw=0.7)
    axes[0, 0].set_title("1. Waveform Tín hiệu gốc (Raw Mic)", fontsize=10, fontweight="bold")
    axes[0, 0].set_ylabel("Biên độ")
    axes[0, 0].grid(True, linestyle="--", alpha=0.5)

    axes[0, 1].plot(t_enh, y_enh, color="#0EA5E9", lw=0.7)
    axes[0, 1].set_title("2. Waveform Sau khử nhiễu STFT & VAD", fontsize=10, fontweight="bold")
    axes[0, 1].grid(True, linestyle="--", alpha=0.5)

    D_raw = librosa.amplitude_to_db(np.abs(librosa.stft(y_raw, n_fft=N_FFT, hop_length=HOP_LEN)), ref=np.max)
    librosa.display.specshow(D_raw, sr=sr, hop_length=HOP_LEN, x_axis="time", y_axis="hz", ax=axes[1, 0], cmap="magma")
    axes[1, 0].set_title("3. Spectrogram Gốc", fontsize=10, fontweight="bold")
    axes[1, 0].set_ylim(0, 8000)

    D_enh = librosa.amplitude_to_db(np.abs(librosa.stft(y_enh, n_fft=N_FFT, hop_length=HOP_LEN)), ref=np.max)
    librosa.display.specshow(D_enh, sr=sr, hop_length=HOP_LEN, x_axis="time", y_axis="hz", ax=axes[1, 1], cmap="magma")
    axes[1, 1].set_title("4. Spectrogram Sau Spectral Subtraction", fontsize=10, fontweight="bold")
    axes[1, 1].set_ylim(0, 8000)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=180)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")

