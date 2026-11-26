"""
server.py
=========
Web Application Backend (Starlette + Uvicorn) cho hệ thống:
"Điền biểu mẫu bằng giọng nói cho các trường có cấu trúc" (SmartVoice Form)

Chạy server:
    uvicorn app.server:app --host 127.0.0.1 --port 8000 --reload

Sinh viên: Dương Tiến Đạt - MSSV: 2251172268 - Đại học Thủy lợi
"""

import os
import json
import tempfile
from datetime import datetime
import soundfile as sf
from starlette.applications import Starlette
from starlette.responses import JSONResponse, HTMLResponse
from starlette.routing import Route, Mount
from starlette.staticfiles import StaticFiles

from app.slot_extractor import FORM_SCHEMAS, extract_structured_fields
from app.dsp_pipeline import (
    load_audio_16k, vad_energy_zcr, spectral_subtraction_denoise,
    estimate_noise_snr, extract_acoustic_summary, render_analysis_plot
)
from app.asr_engine import transcribe_audio_file

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC_DIR = os.path.join(BASE_DIR, "static")
DATA_DIR = os.path.join(BASE_DIR, "data")
RECORDS_FILE = os.path.join(DATA_DIR, "submitted_records.json")
os.makedirs(DATA_DIR, exist_ok=True)


async def homepage(request):
    index_path = os.path.join(STATIC_DIR, "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


async def get_schemas(request):
    return JSONResponse(FORM_SCHEMAS)


async def api_extract(request):
    body = await request.json()
    transcript = body.get("transcript", "")
    form_type = body.get("form_type", "medical_intake")
    current_data = body.get("current_data", {})
    result = extract_structured_fields(transcript, form_type=form_type, current_data=current_data)
    return JSONResponse(result)


async def api_process_audio(request):
    form = await request.form()
    upload = form.get("audio")
    form_type = form.get("form_type", "medical_intake")
    use_denoise = str(form.get("denoise", "true")).lower() == "true"
    current_data = json.loads(form.get("current_data", "{}"))

    if upload is None:
        return JSONResponse({"error": "Không tìm thấy tệp âm thanh."}, status_code=400)

    raw_bytes = await upload.read()
    y_raw, sr = load_audio_16k(raw_bytes)
    y_vad, vad_mask, speech_ratio = vad_energy_zcr(y_raw, sr=sr)
    snr_est = estimate_noise_snr(y_raw, vad_mask)

    if use_denoise:
        y_proc = spectral_subtraction_denoise(y_vad, sr=sr, beta=1.5, floor=0.02)
    else:
        y_proc = y_vad

    plot_b64 = render_analysis_plot(y_raw, y_proc, sr=sr)
    acoustic_stats = extract_acoustic_summary(y_proc, sr=sr)
    acoustic_stats["estimated_snr_db"] = round(snr_est, 2)
    acoustic_stats["vad_speech_ratio"] = round(speech_ratio * 100.0, 1)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        sf.write(tmp_path, y_proc, sr, subtype="PCM_16")
        asr_res = transcribe_audio_file(tmp_path, language="vi", model_size="base")
    except Exception as e:
        asr_res = {"transcript": "", "language": "vi", "confidence": 0.0, "error": str(e)}
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    slot_res = extract_structured_fields(asr_res["transcript"], form_type=form_type, current_data=current_data)
    return JSONResponse({
        "asr": asr_res,
        "dsp": acoustic_stats,
        "plot_base64": plot_b64,
        "slots": slot_res,
    })


async def api_save_record(request):
    body = await request.json()
    records = []
    if os.path.exists(RECORDS_FILE):
        with open(RECORDS_FILE, "r", encoding="utf-8") as f:
            records = json.load(f)

    entry = {
        "id": len(records) + 1,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "form_type": body.get("form_type"),
        "data": body.get("data", {}),
    }
    records.insert(0, entry)
    with open(RECORDS_FILE, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    return JSONResponse({"status": "saved", "record": entry, "total": len(records)})


async def api_get_records(request):
    if not os.path.exists(RECORDS_FILE):
        return JSONResponse([])
    with open(RECORDS_FILE, "r", encoding="utf-8") as f:
        return JSONResponse(json.load(f))


routes = [
    Route("/", homepage),
    Route("/api/schemas", get_schemas, methods=["GET"]),
    Route("/api/extract", api_extract, methods=["POST"]),
    Route("/api/process_audio", api_process_audio, methods=["POST"]),
    Route("/api/save_record", api_save_record, methods=["POST"]),
    Route("/api/records", api_get_records, methods=["GET"]),
    Mount("/static", StaticFiles(directory=STATIC_DIR), name="static"),
]

app = Starlette(debug=True, routes=routes)

