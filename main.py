import asyncio
import logging
import os
import re
import struct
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

app = FastAPI(title="ESP32-S3 AI Voice Assistant Server")

# Lưu lịch sử hội thoại theo từng thiết bị (trong RAM)
sessions: dict[str, deque] = defaultdict(lambda: deque(maxlen=MAX_HISTORY_TURNS))

gemini_client: genai.Client | None = None
if GEMINI_API_KEY:
    gemini_client = genai.Client(api_key=GEMINI_API_KEY)
else:
    logger.warning("Chua dat bien moi truong GEMINI_API_KEY! Hay them tren Railway Variables.")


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

    # Trường hợp chỉ có dòng AI:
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


def ask_gemini_sync(wav_bytes: bytes, history: deque) -> tuple[str, str]:
    """Gọi Gemini xử lý audio WAV + lịch sử + Google Search trực tuyến."""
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

    contents.append(
        types.Content(
            role="user",
            parts=[
                types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
                types.Part.from_text(
                    text="Hãy nghe đoạn âm thanh này, dùng Google Search nếu cần thông tin mới nhất, rồi trả lời theo đúng 2 dòng USER: và AI:."
                ),
            ],
        )
    )

    system_instruction = build_system_instruction()

    # Bật Google Search Grounding (có fallback tự động nếu gặp lỗi tool)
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
    """Xóa lịch sử hội thoại của thiết bị."""
    sessions[device_id].clear()
    return {"status": "cleared", "device_id": device_id}


@app.post("/chat")
async def chat(
    request: Request,
    x_device_id: str = Header(default="esp32-s3-01"),
):
    """
    Nhận file WAV (16kHz 16-bit mono) từ ESP32-S3,
    gửi Gemini (kèm Google Search trực tuyến) + Edge-TTS tổng hợp giọng nói,
    trả về raw PCM 16kHz 16-bit mono để ESP32 phát ra MAX98357A.
    """
    if gemini_client is None:
        raise HTTPException(status_code=500, detail="Chua cau hinh GEMINI_API_KEY tren Railway.")

    wav_bytes = await request.body()
    if len(wav_bytes) < 100:
        raise HTTPException(status_code=400, detail="Du lieu am thanh qua ngan hoac rong.")

    logger.info("[%s] Nhan %d bytes WAV tu ESP32", x_device_id, len(wav_bytes))

    try:
        history = sessions[x_device_id]
        transcript, reply = await asyncio.to_thread(ask_gemini_sync, wav_bytes, history)
        logger.info("[%s] User: %s", x_device_id, transcript or "(khong ro)")
        logger.info("[%s] AI  : %s", x_device_id, reply)

        if transcript:
            history.append({"user": transcript, "assistant": reply})

        pcm_bytes = await text_to_pcm16k(reply)
        logger.info("[%s] Tra ve %d bytes PCM (%.2fs)", x_device_id, len(pcm_bytes), len(pcm_bytes) / (SAMPLE_RATE * 2))

        return Response(
            content=pcm_bytes,
            media_type="audio/pcm",
            headers={
                "X-Sample-Rate": str(SAMPLE_RATE),
                "X-Bits-Per-Sample": "16",
                "X-Channels": "1",
            },
        )
    except Exception as exc:
        logger.exception("[%s] Loi xu ly /chat", x_device_id)
        raise HTTPException(status_code=500, detail=str(exc))
