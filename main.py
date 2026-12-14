import asyncio
import json
import logging
import os
import re
import struct
from collections import defaultdict, deque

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
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
TTS_VOICE = os.getenv("TTS_VOICE", "vi-VN-HoaiMyNeural").strip()  # Hoặc vi-VN-NamMinhNeural
TTS_RATE = os.getenv("TTS_RATE", "+5%").strip()                   # Tốc độ đọc (-20% đến +30%)
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "6"))
SAMPLE_RATE = 16000

SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    (
        "Bạn là trợ lý giọng nói AI thông minh, thân thiện chạy trên thiết bị ESP32. "
        "Hãy nghe đoạn âm thanh của người dùng và trả lời bằng tiếng Việt tự nhiên, ngắn gọn "
        "(thường 1 đến 3 câu, trừ khi người dùng yêu cầu giải thích dài). "
        "Không dùng ký tự markdown (*, #, -, danh sách đánh số, emoji) vì câu trả lời sẽ được đọc thành tiếng. "
        "Luôn trả về đúng định dạng JSON với 2 trường: "
        '{"transcript": "nội dung người dùng đã nói", "reply": "câu trả lời tự nhiên để đọc ra loa"}. '
        'Nếu đoạn âm thanh chỉ là tạp âm hoặc không nghe rõ lời nói, đặt "transcript": "" và '
        '"reply": "Mình chưa nghe rõ, bạn nói lại nhé."'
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


def clean_for_tts(text: str) -> str:
    """Loại bỏ ký tự markdown/ký hiệu thừa để Edge-TTS đọc mượt."""
    text = re.sub(r"[*_`#~>|]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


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
    """Gọi Gemini xử lý trực tiếp audio WAV + lịch sử hội thoại."""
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
                types.Part.from_text(text="Hãy nghe đoạn âm thanh này và trả lời theo đúng JSON đã hướng dẫn."),
            ],
        )
    )

    response = gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            temperature=0.7,
        ),
    )

    raw_text = (response.text or "").strip()
    transcript = ""
    reply = ""

    try:
        parsed = json.loads(raw_text)
        transcript = str(parsed.get("transcript", "")).strip()
        reply = str(parsed.get("reply", "")).strip()
    except json.JSONDecodeError:
        # Dự phòng nếu model trả về text thuần thay vì JSON
        reply = raw_text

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
    gửi Gemini xử lý + Edge-TTS tổng hợp giọng nói,
    trả về raw PCM 16kHz 16-bit mono để ESP32 stream thẳng ra MAX98357A.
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

