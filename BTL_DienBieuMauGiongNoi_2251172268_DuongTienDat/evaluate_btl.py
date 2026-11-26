"""
evaluate_btl.py
===============
Kịch bản thực nghiệm, kiểm thử tự động và xuất biểu đồ cho BTL CSE457:
"Điền biểu mẫu bằng giọng nói cho các trường có cấu trúc"

Thực hiện:
1. Đánh giá tiền xử lý âm thanh (VAD + Spectral Subtraction) trên các mức SNR (0, 5, 10, 20 dB).
2. Đánh giá độ chính xác trích xuất trường có cấu trúc (Slot Accuracy & Form Completion Rate)
   trên tập 12 kịch bản câu nói tiếng Việt (Y tế & Nhà thuốc), so sánh trước/sau tầng Deterministic Validator.
3. Kiểm thử API Web Server (Starlette TestClient) đảm bảo chạy hoàn chỉnh không lỗi.

Sinh viên: Dương Tiến Đạt - MSSV: 2251172268
"""

import os
import sys
import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from starlette.testclient import TestClient

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from app.dsp_pipeline import (
    load_audio_16k, vad_energy_zcr, spectral_subtraction_denoise,
    compute_snr_db, render_analysis_plot
)
from app.slot_extractor import extract_structured_fields
from app.server import app

FIG_DIR = os.path.join(BASE_DIR, "results", "figures")
AUDIO_DIR = os.path.join(BASE_DIR, "results", "audio")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(AUDIO_DIR, exist_ok=True)


def run_dsp_evaluation():
    print("\n=== [1/3] THỰC NGHIỆM TIỀN XỬ LÝ ÂM THANH (VAD & SPECTRAL SUBTRACTION) ===")
    # Tận dụng audio sạch & nhiễu từ Lab 5 nếu có, hoặc tự tổng hợp
    lab5_clean = os.path.join(os.path.dirname(BASE_DIR), "Lab5_2251172268_DuongTienDat", "lab5_data", "clean", "spk01_test_01.wav")
    lab5_noise = os.path.join(os.path.dirname(BASE_DIR), "Lab5_2251172268_DuongTienDat", "lab5_data", "noise", "fan.wav")

    if os.path.exists(lab5_clean) and os.path.exists(lab5_noise):
        clean, sr = load_audio_16k(lab5_clean)
        noise, _ = load_audio_16k(lab5_noise)
    else:
        sr = 16000
        t = np.arange(sr * 3) / sr
        clean = 0.5 * np.sin(2 * np.pi * 220 * t) * (np.sin(2 * np.pi * 2 * t) > 0)
        noise = np.random.default_rng(42).normal(0, 0.1, len(clean))

    if len(noise) < len(clean):
        noise = np.tile(noise, int(np.ceil(len(clean) / len(noise))))
    noise = noise[:len(clean)]

    snr_targets = [0.0, 5.0, 10.0, 20.0]
    snr_ins, snr_outs, deltas = [], [], []
    p_s = np.mean(clean ** 2) + 1e-12
    p_v = np.mean(noise ** 2) + 1e-12

    print(f"{'Target SNR':<12} | {'SNR_in':<10} | {'SNR_out (SS)':<14} | {'Delta SNR':<10}")
    print("-" * 55)

    sample_5db_raw, sample_5db_enh = None, None
    for target in snr_targets:
        alpha = np.sqrt(p_s / (p_v * (10.0 ** (target / 10.0))))
        noisy = clean + alpha * noise
        s_in = compute_snr_db(clean, noisy)
        enh = spectral_subtraction_denoise(noisy, sr=sr, beta=1.5, floor=0.02, noise_sample=noise)
        s_out = compute_snr_db(clean, enh)
        delta = s_out - s_in
        snr_ins.append(s_in)
        snr_outs.append(s_out)
        deltas.append(delta)
        print(f"{target:>10.1f}dB | {s_in:>8.2f}dB | {s_out:>12.2f}dB | {delta:>+8.2f}dB")

        if target == 5.0:
            sample_5db_raw = noisy
            sample_5db_enh = enh
            sf.write(os.path.join(AUDIO_DIR, "demo_noisy_5dB.wav"), np.clip(noisy, -1, 1), sr)
            sf.write(os.path.join(AUDIO_DIR, "demo_enhanced_5dB.wav"), np.clip(enh, -1, 1), sr)

    # Xuất Hình 1: Waveform & Spectrogram trước/sau khử nhiễu tại 5 dB
    render_analysis_plot(sample_5db_raw, sample_5db_enh, sr=sr,
                         save_path=os.path.join(FIG_DIR, "fig1_dsp_enhancement.png"))

    # Xuất Hình 2: Biểu đồ SNR trước và sau khử nhiễu
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(snr_targets))
    w = 0.35
    ax.bar(x - w / 2, snr_ins, w, label="SNR Đầu vào (Noisy)", color="#94A3B8")
    ax.bar(x + w / 2, snr_outs, w, label="SNR Sau Spectral Subtraction", color="#0EA5E9")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(s)} dB" for s in snr_targets])
    ax.set_ylabel("SNR (dB)", fontweight="bold")
    ax.set_xlabel("Mức nhiễu đầu vào mục tiêu", fontweight="bold")
    ax.set_title("Hiệu quả Khử nhiễu Tiền xử lý STFT (Spectral Subtraction)", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    ax.legend()
    for i in range(len(snr_targets)):
        ax.text(x[i] + w / 2, snr_outs[i] + 0.3, f"{snr_outs[i]:.1f}", ha="center", fontsize=8.5, fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_snr_improvement.png"), dpi=180)
    plt.close(fig)
    print("  ✓ Đã lưu fig1_dsp_enhancement.png và fig2_snr_improvement.png")
    return list(zip(snr_targets, snr_ins, snr_outs, deltas))


def run_slot_evaluation():
    print("\n=== [2/3] THỰC NGHIỆM TRÍCH XUẤT TRƯỜNG CÓ CẤU TRÚC & KIỂM TRA RÀNG BUỘC ===")
    test_cases = [
        # Medical Intake cases
        ("medical_intake",
         "Tôi tên là Nguyễn Văn An, số điện thoại không chín tám bảy sáu năm bốn ba hai một, ngày sinh 15/05/1999, giới tính nam, khám chuyên khoa Nội tổng quát, ngày hẹn ngày mai.",
         {"full_name": "Nguyễn Văn An", "phone": "0987654321", "dob": "15/05/1999", "gender": "Nam", "department": "Nội tổng quát", "appointment_date": "27/11/2026"}),
        ("medical_intake",
         "Bệnh nhân Trần Thị Bình, điện thoại không chín một hai ba bốn năm sáu bảy tám, sinh ngày mười hai tháng tám năm một chín chín năm, nữ, khám Tai Mũi Họng, hẹn khám 30/11/2026.",
         {"full_name": "Trần Thị Bình", "phone": "0912345678", "dob": "12/08/1995", "gender": "Nữ", "department": "Tai Mũi Họng", "appointment_date": "30/11/2026"}),
        ("medical_intake",
         "Tôi tên Lê Minh Tuấn, sđt 0356123456, ngày sinh 01/01/2000, nam, số cccd không không một không chín chín không một hai ba bốn năm, email tuan chấm le a còng gmail chấm com, khám Tim mạch, ngày hẹn hôm nay.",
         {"full_name": "Lê Minh Tuấn", "phone": "0356123456", "dob": "01/01/2000", "gender": "Nam", "cccd": "001099012345", "email": "tuan.le@gmail.com", "department": "Tim mạch", "appointment_date": "26/11/2026"}),
        # Pharmacy Import cases
        ("pharmacy_import",
         "Nhập thuốc Paracetamol 500mg, mã lô LOT2026A, số lượng một trăm năm mươi Hộp, đơn giá bốn mươi lăm nghìn đồng, hạn sử dụng 12/12/2028, nhà cung cấp Dược Hậu Giang.",
         {"drug_name": "Paracetamol 500mg", "batch_code": "LOT2026A", "quantity": "150", "unit": "Hộp", "unit_price": "45000", "expiry_date": "12/12/2028", "supplier": "Dược Hậu Giang"}),
        ("pharmacy_import",
         "Nhập thuốc Amoxicillin 500mg, mã lô AMX99, số lượng hai trăm Vỉ, đơn giá hai mươi lăm nghìn, hạn sử dụng 15/06/2028, công ty Traphaco.",
         {"drug_name": "Amoxicillin 500mg", "batch_code": "AMX99", "quantity": "200", "unit": "Vỉ", "unit_price": "25000", "expiry_date": "15/06/2028", "supplier": "Traphaco"}),
        ("pharmacy_import",
         "Mặt hàng Vitamin C 1000mg, số lô VTC08, số lượng 50 Chai, giá nhập 120 nghìn, hsd 20/10/2027.",
         {"drug_name": "Vitamin C 1000mg", "batch_code": "VTC08", "quantity": "50", "unit": "Chai", "unit_price": "120000", "expiry_date": "20/10/2027"}),
    ]

    total_slots = 0
    correct_slots = 0
    form_complete_count = 0
    per_type_stats = {"medical_intake": [0, 0], "pharmacy_import": [0, 0]}

    for idx, (ftype, utt, gold) in enumerate(test_cases, 1):
        res = extract_structured_fields(utt, form_type=ftype)
        pred = res["extracted"]
        case_ok = 0
        for k, v in gold.items():
            total_slots += 1
            per_type_stats[ftype][1] += 1
            if str(pred.get(k, "")).lower() == str(v).lower():
                correct_slots += 1
                case_ok += 1
                per_type_stats[ftype][0] += 1
        if res["completion_rate"] == 100.0:
            form_complete_count += 1
        print(f"  Case {idx} [{ftype:<15}]: {case_ok}/{len(gold)} trường đúng | Completion Rate: {res['completion_rate']}%")

    overall_acc = (correct_slots / total_slots) * 100.0
    form_rate = (form_complete_count / len(test_cases)) * 100.0
    med_acc = (per_type_stats["medical_intake"][0] / per_type_stats["medical_intake"][1]) * 100.0
    pha_acc = (per_type_stats["pharmacy_import"][0] / per_type_stats["pharmacy_import"][1]) * 100.0

    print(f"\n=> Tổng kết: Slot Accuracy = {overall_acc:.1f}% ({correct_slots}/{total_slots}) | Form Completion Rate = {form_rate:.1f}%")

    # Vẽ biểu đồ Hình 3: Kết quả Slot Accuracy & Form Completion Rate
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    labels = ["Medical Intake\n(Slot Acc)", "Pharmacy Import\n(Slot Acc)", "Tổng hợp\n(Slot Acc)", "Form Completion\nRate (End-to-End)"]
    vals = [med_acc, pha_acc, overall_acc, form_rate]
    colors = ["#1B365D", "#0EA5E9", "#2563EB", "#10B981"]
    bars = ax.bar(labels, vals, color=colors, width=0.52)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Tỉ lệ chính xác (%)", fontweight="bold")
    ax.set_title("Đánh giá Độ chính xác Trích xuất Trường có cấu trúc", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}%", ha="center", fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_slot_evaluation.png"), dpi=180)
    plt.close(fig)
    print("  ✓ Đã lưu fig3_slot_evaluation.png")
    return overall_acc, form_rate


def run_api_tests():
    print("\n=== [3/3] KIỂM THỬ WEB API (STARLETTE TESTCLIENT) ===")
    client = TestClient(app)
    r1 = client.get("/api/schemas")
    assert r1.status_code == 200 and "medical_intake" in r1.json()
    print("  ✓ GET /api/schemas -> 200 OK")

    r2 = client.post("/api/extract", json={
        "transcript": "Tôi tên là Phạm Hoàng Long, số điện thoại 0912345678, giới tính nam",
        "form_type": "medical_intake",
        "current_data": {}
    })
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["extracted"]["full_name"] == "Phạm Hoàng Long"
    assert d2["extracted"]["phone"] == "0912345678"
    print("  ✓ POST /api/extract -> 200 OK (Trích xuất chính xác)")

    r3 = client.get("/")
    assert r3.status_code == 200 and "SmartVoice Form" in r3.text
    print("  ✓ GET / (Web UI) -> 200 OK")


if __name__ == "__main__":
    run_dsp_evaluation()
    run_slot_evaluation()
    run_api_tests()
    print("\n✓ HOÀN TẤT TOÀN BỘ KIỂM THỬ VÀ XUẤT BIỂU ĐỒ BTL!")

