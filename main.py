import asyncio
import logging
import os
import re
import struct
import time
import unicodedata
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone

import edge_tts
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response
from google import genai
from google.genai import types

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("esp32-ai-server")

# ============================================================
# CẤU HÌNH QUA BIẾN MÔI TRƯỜNG TRÊN RAILWAY (Variables)
# ============================================================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
TTS_VOICE = os.getenv("TTS_VOICE", "vi-VN-HoaiMyNeural").strip()  # Hoặc vi-VN-NamMinhNeural
TTS_RATE = os.getenv("TTS_RATE", "+5%").strip()                   # Tốc độ đọc (-20% đến +30%)
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "6"))
ENABLE_GOOGLE_SEARCH = os.getenv("ENABLE_GOOGLE_SEARCH", "true").lower() in ("1", "true", "yes")

# Cấu hình câu đánh thức (Wake Word)
WAKE_PHRASE = os.getenv("WAKE_PHRASE", "Xin chào người bạn nhỏ").strip()
WAKE_REPLY = os.getenv("WAKE_REPLY", "Chào bạn, mình đang nghe đây! Bạn cần mình giúp gì nào?").strip()
WAKE_TIMEOUT_SEC = int(os.getenv("WAKE_TIMEOUT_SEC", "60"))  # Tự ngủ lại sau 60 giây không nói

SAMPLE_RATE = 16000
VN_TZ = timezone(timedelta(hours=7))

BASE_SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    (
        "Bạn là trợ lý giọng nói AI thông minh, thân thiện chạy trên thiết bị ESP32. "
        "Bạn có công cụ Google Search để tra cứu thông tin trực tuyến mới nhất "
        "(thời tiết, tin tức, giá vàng, tỷ giá, tỉ số bóng đá, sự kiện hiện tại...). "
        "Hãy dùng Google Search bất cứ khi nào người dùng hỏi thông tin thời gian thực hoặc thông tin mới. "
        "Trả lời bằng tiếng Việt tự nhiên, ngắn gọn, dễ nghe (thường 1 đến 3 câu, trừ khi được hỏi chi tiết). "
        "KHÔNG dùng markdown (*, #, -), KHÔNG đọc link URL, KHÔNG ghi chú thích [1], [2] hay emoji vì câu trả lời sẽ đọc ra loa. "
        "Luôn trả lời theo đúng 2 dòng sau:\n"
        "USER: <nội dung người dùng đã nói>\n"
        "AI: <câu trả lời tự nhiên để đọc ra loa>\n"
        "Nếu đoạn âm thanh chỉ là tạp âm hoặc không nghe rõ, trả về:\n"
        "USER:\n"
        "AI: Mình chưa nghe rõ, bạn nói lại nhé."
    ),
)

SLEEP_KEYWORDS = (
    "tam biet",
    "ngu di",
    "nghi di",
    "thoi khong can nua",
    "ket thuc",
    "dung lai",
    "bye",
)

app = FastAPI(title="ESP32-S3 AI Voice Assistant Server")

# Lưu lịch sử hội thoại và thời điểm hết hạn trạng thái "đang thức" theo từng thiết bị
sessions: dict[str, deque] = defaultdict(lambda: deque(maxlen=MAX_HISTORY_TURNS))
awake_until: dict[str, float] = defaultdict(float)
cached_wake_pcm: bytes | None = None

gemini_client: genai.Client | None = None
if GEMINI_API_KEY:
    gemini_client = genai.Client(api_key=GEMINI_API_KEY)
else:
    logger.warning("Chua dat bien moi truong GEMINI_API_KEY! Hay them tren Railway Variables.")


def normalize_vi(text: str) -> str:
    """Chuyển tiếng Việt về chữ thường không dấu để so khớp câu đánh thức chính xác."""
    text = text.lower().replace("đ", "d")
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def match_wake_phrase(transcript: str) -> tuple[bool, str]:
    """
    Kiểm tra xem câu nói có chứa câu đánh thức không.
    Trả về (matched, remaining_command_text).
    """
    norm_text = normalize_vi(transcript)
    if not norm_text:
        return False, ""

    norm_wake = normalize_vi(WAKE_PHRASE)
    candidates = [norm_wake]
    # Chấp nhận trường hợp mic lỡ cắt nhẹ chữ "xin" đầu câu ("chào người bạn nhỏ")
    if norm_wake.startswith("xin "):
        candidates.append(norm_wake[4:].strip())

    for cand in candidates:
        idx = norm_text.find(cand)
        if idx != -1:
            after = norm_text[idx + len(cand):].strip()
            # Lọc các từ đệm ngắn sau câu chào ("ơi", "nhé", "nha")
            after_clean = re.sub(r"^(oi|nhe|nha|a|ha)\b\s*", "", after).strip()
            return True, after_clean

    return False, ""


def is_sleep_command(transcript: str) -> bool:
    norm = normalize_vi(transcript)
    return any(kw in norm for kw in SLEEP_KEYWORDS)


def build_system_instruction() -> str:
    """Chèn ngày giờ Việt Nam hiện tại (UTC+7) vào system prompt cho từng lượt hỏi."""
    now_vn = datetime.now(VN_TZ)
    weekdays = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật"]
    thu = weekdays[now_vn.weekday()]
    time_ctx = (
        f"\nThời gian hiện tại ở Việt Nam (UTC+7): "
        f"{now_vn.strftime('%H:%M')}, {thu}, ngày {now_vn.strftime('%d/%m/%Y')}."
    )
    return BASE_SYSTEM_PROMPT + time_ctx


def clean_for_tts(text: str) -> str:
    """Loại bỏ URL, trích dẫn [1], markdown để Edge-TTS đọc tự nhiên."""
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\[\d+\]", "", text)
    text = re.sub(r"[*_`#~>|]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def parse_user_ai_response(raw_text: str) -> tuple[str, str]:
    """Tách 2 phần USER: và AI: từ phản hồi của Gemini."""
    text = raw_text.strip()
    m = re.search(r"USER:\s*(.*?)\s*\n+\s*AI:\s*(.*)", text, flags=re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1).strip(), m.group(2).strip()

    m_ai = re.search(r"AI:\s*(.*)", text, flags=re.IGNORECASE | re.DOTALL)
    if m_ai:
        return "", m_ai.group(1).strip()

    return "", text


def build_wav_bytes(pcm_bytes: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Bọc PCM 16-bit mono thành file WAV (dùng cho endpoint /test-tts)."""
    num_channels = 1
    bits_per_sample = 16
    byte_rate = sample_rate * num_channels * (bits_per_sample // 8)
    block_align = num_channels * (bits_per_sample // 8)
    data_size = len(pcm_bytes)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        num_channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b"data",
        data_size,
    )
    return header + pcm_bytes


async def text_to_pcm16k(text: str) -> bytes:
    """Chuyển văn bản -> MP3 (Edge-TTS) -> PCM 16-bit 16kHz mono (FFmpeg)."""
    clean_text = clean_for_tts(text)
    if not clean_text:
        return b""

    communicate = edge_tts.Communicate(clean_text, voice=TTS_VOICE, rate=TTS_RATE)
    mp3_chunks: list[bytes] = []
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            mp3_chunks.append(chunk["data"])

    mp3_bytes = b"".join(mp3_chunks)
    if not mp3_bytes:
        raise RuntimeError("Edge-TTS khong tra ve du lieu am thanh.")

    proc = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "mp3",
        "-i",
        "pipe:0",
        "-ar",
        str(SAMPLE_RATE),
        "-ac",
        "1",
        "-f",
        "s16le",
        "pipe:1",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    pcm_bytes, err = await proc.communicate(input=mp3_bytes)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg loi: {err.decode(errors='ignore')}")
    return pcm_bytes


def transcribe_for_wake_sync(wav_bytes: bytes) -> str:
    """Chép lời nhanh (không dùng Search) để kiểm tra câu đánh thức khi AI đang ngủ."""
    if gemini_client is None:
        raise RuntimeError("Chua cau hinh GEMINI_API_KEY tren Railway.")

    response = gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[
            types.Content(
                role="user",
                parts=[
                    types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
                    types.Part.from_text(
                        text=(
                            "Hãy chỉ chép lại chính xác lời người nói bằng tiếng Việt (không giải thích, không thêm chữ). "
                            "Lưu ý câu đánh thức hay dùng là 'Xin chào người bạn nhỏ'. "
                            "Nếu chỉ là tiếng ồn hoặc không có lời nói, trả về chuỗi rỗng."
                        )
                    ),
                ],
            )
        ],
        config=types.GenerateContentConfig(temperature=0.0),
    )
    return (response.text or "").strip()


def ask_gemini_sync(
    history: deque,
    wav_bytes: bytes | None = None,
    user_text: str | None = None,
) -> tuple[str, str]:
    """Gọi Gemini xử lý audio WAV (hoặc văn bản) + lịch sử + Google Search trực tuyến."""
    if gemini_client is None:
        raise RuntimeError("Chua cau hinh GEMINI_API_KEY tren Railway.")

    contents: list[types.Content] = []
    for turn in history:
        if turn.get("user"):
            contents.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=turn["user"])],
                )
            )
        if turn.get("assistant"):
            contents.append(
                types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=turn["assistant"])],
                )
            )

    parts: list[types.Part] = []
    if wav_bytes is not None:
        parts.append(types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"))
        parts.append(
            types.Part.from_text(
                text="Hãy nghe đoạn âm thanh này, dùng Google Search nếu cần thông tin mới nhất, rồi trả lời theo đúng 2 dòng USER: và AI:."
            )
        )
    else:
        parts.append(
            types.Part.from_text(
                text=f"Người dùng vừa nói: {user_text}\nHãy dùng Google Search nếu cần thông tin mới nhất, rồi trả lời theo đúng 2 dòng USER: và AI:."
            )
        )

    contents.append(types.Content(role="user", parts=parts))

    system_instruction = build_system_instruction()
    tools = [types.Tool(google_search=types.GoogleSearch())] if ENABLE_GOOGLE_SEARCH else None

    try:
        response = gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                tools=tools,
                temperature=0.6,
            ),
        )
    except Exception as search_exc:
        if tools is not None:
            logger.warning("Google Search gap loi (%s), thu goi lai khong dung search...", search_exc)
            response = gemini_client.models.generate_content(
                model=GEMINI_MODEL,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.6,
                ),
            )
        else:
            raise

    raw_text = (response.text or "").strip()
    transcript, reply = parse_user_ai_response(raw_text)

    if not reply:
        reply = "Mình chưa nghe rõ, bạn nói lại nhé."

    return transcript, reply


@app.get("/")
async def root():
    return {
        "status": "ok",
        "service": "ESP32-S3 AI Voice Assistant",
        "model": GEMINI_MODEL,
        "tts_voice": TTS_VOICE,
        "google_search": ENABLE_GOOGLE_SEARCH,
        "wake_phrase": WAKE_PHRASE,
        "wake_timeout_sec": WAKE_TIMEOUT_SEC,
        "gemini_configured": bool(GEMINI_API_KEY),
    }


@app.get("/health")
async def health():
    return JSONResponse({"status": "healthy"})


@app.get("/test-tts")
async def test_tts(text: str = Query("Xin chào! Server AI trên Railway đã sẵn sàng.")):
    """Mở trực tiếp trên trình duyệt để kiểm tra giọng nói Edge-TTS + FFmpeg."""
    try:
        pcm_bytes = await text_to_pcm16k(text)
        wav_bytes = build_wav_bytes(pcm_bytes, SAMPLE_RATE)
        return Response(content=wav_bytes, media_type="audio/wav")
    except Exception as exc:
        logger.exception("Loi /test-tts")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/reset")
async def reset_session(device_id: str = Query("esp32-s3-01")):
    """Xóa lịch sử hội thoại và đưa thiết bị về chế độ chờ câu đánh thức."""
    sessions[device_id].clear()
    awake_until[device_id] = 0.0
    return {"status": "cleared", "device_id": device_id}


@app.post("/chat")
async def chat(
    request: Request,
    x_device_id: str = Header(default="esp32-s3-01"),
):
    """
    Nhận file WAV (16kHz 16-bit mono) từ ESP32-S3:
    - Nếu đang NGỦ: bắt buộc phải có câu đánh thức ("Xin chào người bạn nhỏ").
      + Không có -> trả 204 No Content (ESP32 im lặng).
      + Chỉ có câu đánh thức -> bật chế độ THỨC (60s) và đáp lời chào.
      + Có câu đánh thức kèm lệnh -> bật chế độ THỨC và trả lời luôn lệnh đó.
    - Nếu đang THỨC: trả lời lệnh trực tiếp (có Google Search) và gia hạn thời gian thức.
    """
    global cached_wake_pcm

    if gemini_client is None:
        raise HTTPException(status_code=500, detail="Chua cau hinh GEMINI_API_KEY tren Railway.")

    wav_bytes = await request.body()
    if len(wav_bytes) < 100:
        raise HTTPException(status_code=400, detail="Du lieu am thanh qua ngan hoac rong.")

    now = time.monotonic()
    is_awake = now < awake_until[x_device_id]
    logger.info(
        "[%s] Nhan %d bytes WAV (trang thai: %s)",
        x_device_id,
        len(wav_bytes),
        "DANG THUC" if is_awake else "CHO DANH THUC",
    )

    try:
        history = sessions[x_device_id]

        # ---- TRƯỜNG HỢP 1: ĐANG NGỦ (CHỜ "XIN CHÀO NGƯỜI BẠN NHỎ") ----
        if not is_awake:
            transcript = await asyncio.to_thread(transcribe_for_wake_sync, wav_bytes)
            logger.info("[%s] [Wake check] Nghe duoc: %s", x_device_id, transcript or "(rong)")

            matched, extra_cmd = match_wake_phrase(transcript)
            if not matched:
                # Không phải câu đánh thức -> trả 204 để ESP32 im lặng
                return Response(status_code=204, headers={"X-AI-Awake": "0"})

            # Đã nghe đúng câu đánh thức!
            awake_until[x_device_id] = time.monotonic() + WAKE_TIMEOUT_SEC

            if not extra_cmd:
                # Chỉ nói "Xin chào người bạn nhỏ" -> đáp lời chào nhanh (dùng cache PCM)
                logger.info("[%s] Da danh thuc! Dap loi chao va cho lenh tiep theo...", x_device_id)
                if cached_wake_pcm is None:
                    cached_wake_pcm = await text_to_pcm16k(WAKE_REPLY)
                return Response(
                    content=cached_wake_pcm,
                    media_type="audio/pcm",
                    headers={
                        "X-Sample-Rate": str(SAMPLE_RATE),
                        "X-Bits-Per-Sample": "16",
                        "X-Channels": "1",
                        "X-AI-Awake": "1",
                    },
                )

            # Nói liền "Xin chào người bạn nhỏ, <lệnh>" -> trả lời luôn lệnh!
            logger.info("[%s] Danh thuc + lenh truc tiep: %s", x_device_id, transcript)
            _, reply = await asyncio.to_thread(ask_gemini_sync, history, None, transcript)
            logger.info("[%s] AI  : %s", x_device_id, reply)
            history.append({"user": transcript, "assistant": reply})

            pcm_bytes = await text_to_pcm16k(reply)
            return Response(
                content=pcm_bytes,
                media_type="audio/pcm",
                headers={
                    "X-Sample-Rate": str(SAMPLE_RATE),
                    "X-Bits-Per-Sample": "16",
                    "X-Channels": "1",
                    "X-AI-Awake": "1",
                },
            )

        # ---- TRƯỜNG HỢP 2: ĐANG THỨC (NHẬN LỆNH LIÊN TIẾP) ----
        transcript, reply = await asyncio.to_thread(ask_gemini_sync, history, wav_bytes, None)
        logger.info("[%s] User: %s", x_device_id, transcript or "(khong ro)")
        logger.info("[%s] AI  : %s", x_device_id, reply)

        next_awake = "1"
        if transcript and is_sleep_command(transcript):
            awake_until[x_device_id] = 0.0
            next_awake = "0"
            logger.info("[%s] Nguoi dung ket thuc -> quay ve cho cau danh thuc.", x_device_id)
        else:
            # Gia hạn thêm WAKE_TIMEOUT_SEC kể từ câu nói vừa rồi
            awake_until[x_device_id] = time.monotonic() + WAKE_TIMEOUT_SEC
            if transcript:
                history.append({"user": transcript, "assistant": reply})

        pcm_bytes = await text_to_pcm16k(reply)
        logger.info(
            "[%s] Tra ve %d bytes PCM (%.2fs, awake=%s)",
            x_device_id,
            len(pcm_bytes),
            len(pcm_bytes) / (SAMPLE_RATE * 2),
            next_awake,
        )

        return Response(
            content=pcm_bytes,
            media_type="audio/pcm",
            headers={
                "X-Sample-Rate": str(SAMPLE_RATE),
                "X-Bits-Per-Sample": "16",
                "X-Channels": "1",
                "X-AI-Awake": next_awake,
            },
        )
    except Exception as exc:
        logger.exception("[%s] Loi xu ly /chat", x_device_id)
        raise HTTPException(status_code=500, detail=str(exc))
