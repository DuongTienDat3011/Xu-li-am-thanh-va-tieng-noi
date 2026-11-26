"""
slot_extractor.py
=================
Bộ trích xuất và kiểm tra ràng buộc tất định cho các trường dữ liệu có cấu trúc
(Structured Slot Filling & Deterministic Rule-based Validation).

Thiết kế theo kiến trúc Hybrid Pipeline của bài báo nền tảng:
- Dalmia et al. (2026), "FormBharo: Designing and Evaluating a Voice Agent for Conversational Form Filling"
- Huang, Acero, Hon (2001), "Spoken Language Processing" - Ch. 17/18 (Frame/Slot SLU)

Hỗ trợ 2 biểu mẫu thực tế:
1. medical_intake   : Phiếu Tiếp nhận Bệnh nhân / Đăng ký Khám bệnh
2. pharmacy_import  : Phiếu Nhập kho Nhà thuốc (theo đúng gợi ý đề tài môn học)

Sinh viên: Dương Tiến Đạt - MSSV: 2251172268
"""

import re
from datetime import datetime, timedelta

# ══════════════════════════════════════════════════════════════════════════════
# 1. ĐỊNH NGHĨA SCHEMA BIỂU MẪU CÓ CẤU TRÚC
# ══════════════════════════════════════════════════════════════════════════════
FORM_SCHEMAS = {
    "medical_intake": {
        "title": "Phiếu Tiếp nhận Bệnh nhân (Medical Intake Form)",
        "description": "Tiếp nhận thông tin hành chính và đăng ký khám bệnh bằng giọng nói.",
        "fields": [
            {"id": "full_name", "label": "Họ và tên", "type": "person_name", "required": True,
             "example": "Nguyễn Văn An"},
            {"id": "phone", "label": "Số điện thoại", "type": "phone_vn", "required": True,
             "example": "0987654321"},
            {"id": "dob", "label": "Ngày sinh", "type": "date_vn", "required": True,
             "example": "15/05/1999"},
            {"id": "gender", "label": "Giới tính", "type": "enum", "options": ["Nam", "Nữ", "Khác"], "required": True,
             "example": "Nam"},
            {"id": "cccd", "label": "Số CCCD", "type": "cccd_vn", "required": False,
             "example": "001099012345"},
            {"id": "email", "label": "Email", "type": "email", "required": False,
             "example": "an.nguyen@gmail.com"},
            {"id": "department", "label": "Chuyên khoa khám", "type": "enum",
             "options": ["Nội tổng quát", "Tai Mũi Họng", "Răng Hàm Mặt", "Tim mạch", "Nhi khoa", "Da liễu"],
             "required": True, "example": "Nội tổng quát"},
            {"id": "appointment_date", "label": "Ngày hẹn khám", "type": "date_vn", "required": True,
             "example": "28/11/2026"},
        ],
    },
    "pharmacy_import": {
        "title": "Phiếu Nhập kho Nhà thuốc (Pharmacy Inventory Form)",
        "description": "Nhập thông tin lô thuốc vào hệ thống quản lý cửa hàng thuốc bằng giọng nói.",
        "fields": [
            {"id": "drug_name", "label": "Tên thuốc / Mặt hàng", "type": "text_cap", "required": True,
             "example": "Paracetamol 500mg"},
            {"id": "batch_code", "label": "Mã lô sản xuất", "type": "alnum_upper", "required": True,
             "example": "LOT2026A"},
            {"id": "quantity", "label": "Số lượng nhập", "type": "positive_int", "required": True,
             "example": "150"},
            {"id": "unit", "label": "Đơn vị tính", "type": "enum",
             "options": ["Hộp", "Vỉ", "Viên", "Chai", "Lọ", "Tuýp"], "required": True,
             "example": "Hộp"},
            {"id": "unit_price", "label": "Đơn giá (VNĐ)", "type": "currency_vnd", "required": True,
             "example": "45000"},
            {"id": "expiry_date", "label": "Hạn sử dụng", "type": "date_vn", "required": True,
             "example": "12/12/2028"},
            {"id": "supplier", "label": "Nhà cung cấp", "type": "text_cap", "required": False,
             "example": "Dược Hậu Giang"},
        ],
    },
}

# ══════════════════════════════════════════════════════════════════════════════
# 2. BỘ CHUYỂN ĐỔI NGÔN NGỮ NÓI TIẾNG VIỆT SANG DỮ LIỆU CÓ CẤU TRÚC
# ══════════════════════════════════════════════════════════════════════════════
VI_DIGITS = {
    "không": "0", "linh": "0", "một": "1", "mốt": "1", "hai": "2",
    "ba": "3", "bốn": "4", "tư": "4", "năm": "5", "lăm": "5", "nhăm": "5",
    "sáu": "6", "bảy": "7", "bẩy": "7", "tám": "8", "chín": "9",
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}

VI_UNITS = {
    "không": 0, "linh": 0, "một": 1, "mốt": 1, "hai": 2, "ba": 3,
    "bốn": 4, "tư": 4, "năm": 5, "lăm": 5, "nhăm": 5, "sáu": 6,
    "bảy": 7, "bẩy": 7, "tám": 8, "chín": 9, "mười": 10,
}


def spoken_digits_to_string(text):
    """Chuyển chuỗi số đọc từng chữ (SĐT, CCCD) sang chuỗi số: 'không chín tám bảy' -> '0987'."""
    tokens = re.findall(r"[\w]+", text.lower())
    out = []
    for tok in tokens:
        if tok.isdigit():
            out.append(tok)
        elif tok in VI_DIGITS:
            out.append(VI_DIGITS[tok])
    return "".join(out)


def spoken_number_to_int(text):
    """
    Chuyển số đếm tiếng Việt tự nhiên thành số nguyên:
    VD: 'một trăm năm mươi' -> 150, 'bốn mươi lăm nghìn' -> 45000, '2 trăm' -> 200.
    """
    s = text.lower().strip()
    # Nếu đã là số nguyên thuần túy kèm hậu tố nghìn/triệu
    m_num = re.search(r"(\d[\d\.,]*)\s*(nghìn|ngàn|k|triệu|tr)?", s)
    if m_num and re.fullmatch(r"[\d\.,\s]*(nghìn|ngàn|k|triệu|tr)?", s):
        val = float(m_num.group(1).replace(".", "").replace(",", ""))
        mult = m_num.group(2)
        if mult in ("nghìn", "ngàn", "k"):
            val *= 1000
        elif mult in ("triệu", "tr"):
            val *= 1000000
        return int(round(val))

    tokens = re.findall(r"\w+", s)
    total = 0
    current = 0
    i = 0
    recognized = False
    while i < len(tokens):
        tok = tokens[i]
        if tok.isdigit():
            current += int(tok)
            recognized = True
        elif tok in VI_UNITS:
            val = VI_UNITS[tok]
            if val == 10:
                current = max(current, 1) * 10 if current > 0 and current < 10 else current + 10
            else:
                current += val
            recognized = True
        elif tok == "mươi":
            if current % 10 != 0:
                current = (current // 10) * 10 + (current % 10) * 10
            else:
                current = max(current, 10)
            recognized = True
        elif tok in ("trăm",):
            base = current % 10 if current % 10 != 0 else 1
            current = (current - (current % 10)) + base * 100
            recognized = True
        elif tok in ("nghìn", "ngàn", "k"):
            total += max(current, 1) * 1000
            current = 0
            recognized = True
        elif tok in ("triệu", "tr"):
            total += max(current, 1) * 1000000
            current = 0
            recognized = True
        i += 1
    return (total + current) if recognized else None


def normalize_spoken_date(text, ref_date=None):
    """Chuẩn hóa ngày nói tiếng Việt: 'hôm nay', 'ngày mai', '15 tháng 5 năm 1999' -> 'DD/MM/YYYY'."""
    if ref_date is None:
        ref_date = datetime(2026, 11, 26)
    s = text.lower().strip().rstrip(".,;")
    if "hôm nay" in s:
        return ref_date.strftime("%d/%m/%Y")
    if "ngày mai" in s or s == "mai":
        return (ref_date + timedelta(days=1)).strftime("%d/%m/%Y")
    if "ngày kia" in s or s == "kia":
        return (ref_date + timedelta(days=2)).strftime("%d/%m/%Y")

    # Dạng số sẵn: 15/05/1999 hoặc 15-5-1999
    m = re.search(r"(\d{1,2})[/\-](\d{1,2})[/\-](\d{2,4})", s)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if y < 100:
            y += 2000 if y < 50 else 1900
        if 1 <= d <= 31 and 1 <= mo <= 12:
            return f"{d:02d}/{mo:02d}/{y:04d}"

    # Dạng nói: "ngày 15 tháng 5 năm 1999" hoặc "mười lăm tháng năm năm một chín chín chín"
    m_vi = re.search(r"(?:ngày\s+)?(.+?)\s+tháng\s+(.+?)(?:\s+năm\s+(.+))?$", s)
    if m_vi:
        d_raw, m_raw, y_raw = m_vi.group(1), m_vi.group(2), m_vi.group(3)
        d = spoken_number_to_int(d_raw)
        mo = spoken_number_to_int(m_raw)
        if y_raw:
            y_digits = spoken_digits_to_string(y_raw)
            y = int(y_digits) if len(y_digits) == 4 else spoken_number_to_int(y_raw)
        else:
            y = ref_date.year
        if d and mo and y and 1 <= d <= 31 and 1 <= mo <= 12:
            return f"{d:02d}/{mo:02d}/{y:04d}"
    return text.strip()


def normalize_spoken_email(text):
    """Chuẩn hóa email nói: 'an chấm nguyễn a còng gmail chấm com' -> 'an.nguyen@gmail.com'."""
    s = text.lower().strip()
    replacements = [
        (r"\ba\s*còng\b|\baccount\b|\b@\b", "@"),
        (r"\bchấm\b|\bdot\b", "."),
        (r"\bgạch\s*dưới\b|\bunderscore\b", "_"),
        (r"\bgạch\s*ngang\b|\bdash\b", "-"),
        (r"\bgờ\s*meo\b|\bgmail\b", "gmail"),
        (r"\bcom\b|\bcom\b", "com"),
    ]
    for pat, rep in replacements:
        s = re.sub(pat, rep, s)
    s = re.sub(r"\s+", "", s)
    return s


# ══════════════════════════════════════════════════════════════════════════════
# 3. TẦNG KIỂM TRA RÀNG BUỘC TẤT ĐỊNH (DETERMINISTIC VALIDATOR)
# ══════════════════════════════════════════════════════════════════════════════
def validate_field(field_def, value):
    """Kiểm tra tính hợp lệ cấu trúc của từng trường theo schema."""
    if value is None or str(value).strip() == "":
        return {
            "value": "",
            "status": "missing" if field_def["required"] else "empty",
            "message": f"Thiếu trường bắt buộc: {field_def['label']}" if field_def["required"] else "Chưa nhập",
        }

    val = str(value).strip()
    ftype = field_def["type"]

    if ftype == "phone_vn":
        digits = re.sub(r"\D", "", val)
        if re.fullmatch(r"0[35789]\d{8}", digits):
            return {"value": digits, "status": "valid", "message": "Số điện thoại hợp lệ (10 số)"}
        return {"value": digits or val, "status": "warning",
                "message": f"SĐT cần đủ 10 chữ số bắt đầu bằng 03/05/07/08/09 (hiện có {len(digits)} số)"}

    if ftype == "cccd_vn":
        digits = re.sub(r"\D", "", val)
        if re.fullmatch(r"\d{12}", digits):
            return {"value": digits, "status": "valid", "message": "CCCD hợp lệ (12 số)"}
        return {"value": digits or val, "status": "warning",
                "message": f"Số CCCD phải gồm đúng 12 chữ số (hiện có {len(digits)} số)"}

    if ftype == "date_vn":
        if re.fullmatch(r"\d{2}/\d{2}/\d{4}", val):
            try:
                datetime.strptime(val, "%d/%m/%Y")
                return {"value": val, "status": "valid", "message": "Ngày hợp lệ (DD/MM/YYYY)"}
            except ValueError:
                pass
        return {"value": val, "status": "warning", "message": "Định dạng ngày cần dạng DD/MM/YYYY"}

    if ftype == "email":
        if re.fullmatch(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", val):
            return {"value": val, "status": "valid", "message": "Email hợp lệ"}
        return {"value": val, "status": "warning", "message": "Email chưa đúng định dạng chuẩn"}

    if ftype == "positive_int":
        digits = re.sub(r"\D", "", val)
        if digits and int(digits) > 0:
            return {"value": digits, "status": "valid", "message": "Số lượng hợp lệ"}
        return {"value": val, "status": "warning", "message": "Số lượng phải là số nguyên dương"}

    if ftype == "currency_vnd":
        digits = re.sub(r"\D", "", val)
        if digits and int(digits) >= 0:
            return {"value": digits, "status": "valid", "message": f"{int(digits):,} VNĐ"}
        return {"value": val, "status": "warning", "message": "Đơn giá phải là số hợp lệ"}

    if ftype == "enum":
        opts = field_def.get("options", [])
        for opt in opts:
            if opt.lower() in val.lower() or val.lower() in opt.lower():
                return {"value": opt, "status": "valid", "message": f"Khớp danh mục: {opt}"}
        return {"value": val, "status": "warning", "message": f"Cần chọn trong danh mục: {', '.join(opts)}"}

    if ftype == "person_name":
        cleaned = " ".join(w.capitalize() for w in val.split())
        if len(cleaned.split()) >= 2:
            return {"value": cleaned, "status": "valid", "message": "Họ tên hợp lệ"}
        return {"value": cleaned, "status": "warning", "message": "Họ và tên nên có ít nhất 2 từ"}

    if ftype == "alnum_upper":
        cleaned = re.sub(r"\s+", "", val).upper()
        if len(cleaned) >= 3:
            return {"value": cleaned, "status": "valid", "message": "Mã hợp lệ"}
        return {"value": cleaned, "status": "warning", "message": "Mã lô cần ít nhất 3 ký tự"}

    # text_cap
    return {"value": val[:1].upper() + val[1:], "status": "valid", "message": "Hợp lệ"}


# ══════════════════════════════════════════════════════════════════════════════
# 4. BỘ TRÍCH XUẤT ĐA TRƯỜNG (MULTI-FIELD EXTRACTION ENGINE)
# ══════════════════════════════════════════════════════════════════════════════
def extract_structured_fields(transcript, form_type="medical_intake", current_data=None):
    """
    Trích xuất đồng thời nhiều trường có cấu trúc từ câu nói tự nhiên (transcript)
    và áp dụng tầng kiểm tra ràng buộc tất định.
    Hỗ trợ cả lệnh chỉnh sửa hội thoại (VD: 'Sửa số điện thoại thành ...').
    """
    if form_type not in FORM_SCHEMAS:
        raise ValueError(f"Form không hỗ trợ: {form_type}")

    schema = FORM_SCHEMAS[form_type]
    text = transcript.strip()
    extracted = dict(current_data) if current_data else {}
    updated_fields = []

    # Xử lý lệnh xóa toàn bộ hoặc xác nhận
    intent = "fill"
    if re.search(r"\b(xóa\s*hết|làm\s*lại|reset)\b", text.lower()):
        return {
            "intent": "reset",
            "extracted": {},
            "validated": {f["id"]: validate_field(f, "") for f in schema["fields"]},
            "updated_fields": [],
            "completion_rate": 0.0,
        }
    if re.search(r"\b(xác\s*nhận|lưu\s*phiếu|hoàn\s*tất|gửi\s*biểu\s*mẫu)\b", text.lower()):
        intent = "confirm"

    if form_type == "medical_intake":
        # 1. Họ và tên
        m_name = re.search(
            r"(?:tôi\s+tên(?:\s+là)?|tôi\s+là|họ\s+(?:và\s+)?tên(?:\s+là)?|bệnh\s+nhân)\s+([^\d,;.\n]+?)(?=\s*(?:,|;|\.|số\s*điện|điện\s*thoại|sđt|sinh|ngày\s*sinh|giới\s*tính|cccd|căn\s*cước|email|khám|khoa|ngày\s*hẹn|$))",
            text, re.IGNORECASE
        )
        if m_name:
            extracted["full_name"] = m_name.group(1).strip()
            updated_fields.append("full_name")

        # 2. Số điện thoại
        m_phone = re.search(
            r"(?:số\s*điện\s*thoại|điện\s*thoại|sđt)\s*(?:là|mới|thành)?\s*([^,;\n]+?)(?=\s*(?:,|;|sinh|ngày\s*sinh|giới\s*tính|cccd|căn\s*cước|email|khám|khoa|ngày\s*hẹn|$))",
            text, re.IGNORECASE
        )
        if m_phone:
            digits = spoken_digits_to_string(m_phone.group(1))
            if digits:
                extracted["phone"] = digits
                updated_fields.append("phone")
        else:
            # Bắt trực tiếp chuỗi số 10 chữ số bắt đầu bằng 0
            m_p_raw = re.search(r"\b(0[35789]\d{8})\b", re.sub(r"[\s\.]", "", text))
            if m_p_raw:
                extracted["phone"] = m_p_raw.group(1)
                updated_fields.append("phone")

        # 3. Ngày sinh
        m_dob = re.search(
            r"(?:ngày\s*sinh|sinh\s*ngày)\s*(?:là|thành)?\s*([^,;\n]+?)(?=\s*(?:,|;|giới\s*tính|cccd|căn\s*cước|email|khám|khoa|số\s*điện|điện\s*thoại|ngày\s*hẹn|$))",
            text, re.IGNORECASE
        )
        if m_dob:
            extracted["dob"] = normalize_spoken_date(m_dob.group(1))
            updated_fields.append("dob")

        # 4. Giới tính
        m_gender = re.search(r"(?:giới\s*tính\s*(?:là)?\s*)?\b(nam|nữ|khác)\b", text, re.IGNORECASE)
        if m_gender and ("giới tính" in text.lower() or m_gender.group(1).lower() in ("nam", "nữ")):
            g = m_gender.group(1).lower()
            extracted["gender"] = "Nam" if g == "nam" else ("Nữ" if g == "nữ" else "Khác")
            updated_fields.append("gender")

        # 5. Số CCCD
        m_cccd = re.search(
            r"(?:cccd|căn\s*cước(?:\s*công\s*dân)?)\s*(?:số|là|thành)?\s*([^,;\n]+?)(?=\s*(?:,|;|email|khám|khoa|ngày\s*hẹn|số\s*điện|$))",
            text, re.IGNORECASE
        )
        if m_cccd:
            digits = spoken_digits_to_string(m_cccd.group(1))
            if digits:
                extracted["cccd"] = digits
                updated_fields.append("cccd")

        # 6. Email
        m_email = re.search(
            r"(?:email|thư\s*điện\s*tử|địa\s*chỉ\s*mail)\s*(?:là|thành)?\s*([^,;\n]+?)(?=\s*(?:,|;|khám|khoa|ngày\s*hẹn|$))",
            text, re.IGNORECASE
        )
        if m_email:
            extracted["email"] = normalize_spoken_email(m_email.group(1))
            updated_fields.append("email")

        # 7. Chuyên khoa khám
        dept_opts = FORM_SCHEMAS["medical_intake"]["fields"][6]["options"]
        for opt in dept_opts:
            if opt.lower() in text.lower() or (opt == "Nội tổng quát" and re.search(r"\bkhoa\s+nội\b", text, re.IGNORECASE)):
                extracted["department"] = opt
                updated_fields.append("department")
                break

        # 8. Ngày hẹn khám
        m_appt = re.search(
            r"(?:ngày\s*hẹn|hẹn\s*khám|đặt\s*lịch)\s*(?:vào|ngày|là|thành)?\s*([^,;\n]+?)(?=\s*(?:,|;|tại|khoa|$))",
            text, re.IGNORECASE
        )
        if m_appt:
            extracted["appointment_date"] = normalize_spoken_date(m_appt.group(1))
            updated_fields.append("appointment_date")

    elif form_type == "pharmacy_import":
        # 1. Tên thuốc
        m_drug = re.search(
            r"(?:nhập\s+thuốc|tên\s+thuốc|mặt\s+hàng)\s*(?:là|tên)?\s*([^,;\n]+?)(?=\s*(?:,|;|mã\s*lô|lô|số\s*lượng|đơn\s*giá|giá|hạn|nhà\s*cung|$))",
            text, re.IGNORECASE
        )
        if m_drug:
            extracted["drug_name"] = m_drug.group(1).strip()
            updated_fields.append("drug_name")

        # 2. Mã lô
        m_lot = re.search(
            r"(?:mã\s*lô|số\s*lô)\s*(?:là|thành)?\s*([a-zA-Z0-9\s\-]+?)(?=\s*(?:,|;|số\s*lượng|đơn\s*giá|hạn|nhà\s*cung|$))",
            text, re.IGNORECASE
        )
        if m_lot:
            extracted["batch_code"] = m_lot.group(1).strip().replace(" ", "").upper()
            updated_fields.append("batch_code")

        # 3. Số lượng & Đơn vị tính
        unit_opts = FORM_SCHEMAS["pharmacy_import"]["fields"][3]["options"]
        unit_pat = "|".join(unit_opts)
        m_qty = re.search(
            rf"(?:số\s*lượng(?:\s*nhập)?\s*(?:là)?\s*)?([a-zA-ZÀ-ỹ0-9\s]+?)\s*\b({unit_pat})\b",
            text, re.IGNORECASE
        )
        if m_qty:
            qty_val = spoken_number_to_int(m_qty.group(1))
            if qty_val is not None:
                extracted["quantity"] = str(qty_val)
                updated_fields.append("quantity")
            for u in unit_opts:
                if u.lower() == m_qty.group(2).lower():
                    extracted["unit"] = u
                    updated_fields.append("unit")
                    break

        # 4. Đơn giá
        m_price = re.search(
            r"(?:đơn\s*giá|giá\s*nhập|giá)\s*(?:là|thành)?\s*([^,;\n]+?)(?=\s*(?:đồng|vnđ|vnd|,|;|hạn|nhà\s*cung|$))",
            text, re.IGNORECASE
        )
        if m_price:
            price_val = spoken_number_to_int(m_price.group(1))
            if price_val is not None:
                extracted["unit_price"] = str(price_val)
                updated_fields.append("unit_price")

        # 5. Hạn sử dụng
        m_exp = re.search(
            r"(?:hạn\s*sử\s*dụng|hsd)\s*(?:đến|là|ngày)?\s*([^,;\n]+?)(?=\s*(?:,|;|nhà\s*cung|$))",
            text, re.IGNORECASE
        )
        if m_exp:
            extracted["expiry_date"] = normalize_spoken_date(m_exp.group(1))
            updated_fields.append("expiry_date")

        # 6. Nhà cung cấp
        m_sup = re.search(r"(?:nhà\s*cung\s*cấp|công\s*ty)\s*(?:là)?\s*([^,;\n]+)", text, re.IGNORECASE)
        if m_sup:
            extracted["supplier"] = m_sup.group(1).strip().rstrip(".,;")
            updated_fields.append("supplier")

    # Kiểm tra ràng buộc tất định cho toàn bộ các trường trong schema
    validated = {}
    valid_required = 0
    total_required = 0
    for fdef in schema["fields"]:
        fid = fdef["id"]
        res = validate_field(fdef, extracted.get(fid, ""))
        validated[fid] = res
        if res["status"] == "valid":
            extracted[fid] = res["value"]
        if fdef["required"]:
            total_required += 1
            if res["status"] == "valid":
                valid_required += 1

    completion_rate = round((valid_required / total_required) * 100.0, 1) if total_required > 0 else 100.0

    return {
        "intent": intent,
        "extracted": extracted,
        "validated": validated,
        "updated_fields": sorted(list(set(updated_fields))),
        "completion_rate": completion_rate,
    }
