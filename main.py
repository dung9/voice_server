import asyncio
import io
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
from gtts import gTTS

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

# TTS_ENGINE:
#   - "gtts" (mặc định): Google TTS siêu nhanh (~0.3-0.5s trên Railway, không bị treo 15s)
#   - "edge": Microsoft Edge-TTS (tự động fallback sang gtts nếu quá 3.5s)
TTS_ENGINE = os.getenv("TTS_ENGINE", "gtts").strip().lower()
TTS_VOICE = os.getenv("TTS_VOICE", "vi-VN-HoaiMyNeural").strip()
TTS_RATE = os.getenv("TTS_RATE", "+10%").strip()
TTS_SPEED = float(os.getenv("TTS_SPEED", "1.12"))  # Tăng nhẹ tốc độ đọc gTTS (1.0 = thường, 1.12 = tự nhiên gọn)

MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "6"))
ENABLE_GOOGLE_SEARCH = os.getenv("ENABLE_GOOGLE_SEARCH", "true").lower() in ("1", "true", "yes")

# Cấu hình câu đánh thức (Wake Word)
WAKE_PHRASE = os.getenv("WAKE_PHRASE", "Xin chào người bạn nhỏ").strip()
WAKE_REPLY = os.getenv("WAKE_REPLY", "Chào bạn, mình đang nghe đây!").strip()
WAKE_TIMEOUT_SEC = int(os.getenv("WAKE_TIMEOUT_SEC", "60"))

SAMPLE_RATE = 16000
VN_TZ = timezone(timedelta(hours=7))

BASE_SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    (
        "Bạn là trợ lý giọng nói AI nhanh nhẹn, thân thiện trên thiết bị ESP32. "
        "Bạn có công cụ Google Search để tra cứu thông tin trực tuyến mới nhất "
        "(thời tiết, tin tức, giá vàng, tỷ giá, tỉ số bóng đá, sự kiện hiện tại...). "
        "CHỈ dùng Google Search khi câu hỏi cần dữ liệu trực tuyến/thời gian thực; các câu hỏi thường hãy trả lời ngay không cần tìm kiếm. "
        "Trả lời bằng tiếng Việt tự nhiên, ngắn gọn (1 đến 2 câu). "
        "KHÔNG dùng markdown (*, #, -), KHÔNG đọc link URL, KHÔNG ghi chú thích [1], [2] hay emoji. "
        "Luôn trả lời theo đúng 2 dòng:\n"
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
    """Kiểm tra câu đánh thức và tách phần lệnh kèm theo (nếu có)."""
    norm_text = normalize_vi(transcript)
    if not norm_text:
        return False, ""

    norm_wake = normalize_vi(WAKE_PHRASE)
    candidates = [norm_wake]
    if norm_wake.startswith("xin "):
        candidates.append(norm_wake[4:].strip())

    for cand in candidates:
        idx = norm_text.find(cand)
        if idx != -1:
            after = norm_text[idx + len(cand):].strip()
            after_clean = re.sub(r"^(oi|nhe|nha|a|ha)\b\s*", "", after).strip()
            return True, after_clean

    return False, ""


def is_sleep_command(transcript: str) -> bool:
    norm = normalize_vi(transcript)
    return any(kw in norm for kw in SLEEP_KEYWORDS)


def build_system_instruction() -> str:
    now_vn = datetime.now(VN_TZ)
    weekdays = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật"]
    thu = weekdays[now_vn.weekday()]
    time_ctx = (
        f"\nThời gian hiện tại ở Việt Nam (UTC+7): "
        f"{now_vn.strftime('%H:%M')}, {thu}, ngày {now_vn.strftime('%d/%m/%Y')}."
    )
    return BASE_SYSTEM_PROMPT + time_ctx


def clean_for_tts(text: str) -> str:
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\[\d+\]", "", text)
    text = re.sub(r"[*_`#~>|]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def parse_user_ai_response(raw_text: str) -> tuple[str, str]:
    text = raw_text.strip()
    m = re.search(r"USER:\s*(.*?)\s*\n+\s*AI:\s*(.*)", text, flags=re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1).strip(), m.group(2).strip()

    m_ai = re.search(r"AI:\s*(.*)", text, flags=re.IGNORECASE | re.DOTALL)
    if m_ai:
        return "", m_ai.group(1).strip()

    return "", text


def build_wav_bytes(pcm_bytes: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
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


def gtts_to_mp3_sync(text: str) -> bytes:
    """Tổng hợp giọng tiếng Việt siêu nhanh bằng Google TTS (~0.3-0.5s)."""
    buf = io.BytesIO()
    tts = gTTS(text=text, lang="vi", slow=False)
    tts.write_to_fp(buf)
    return buf.getvalue()


async def edge_tts_to_mp3(text: str) -> bytes:
    communicate = edge_tts.Communicate(text, voice=TTS_VOICE, rate=TTS_RATE)
    chunks: list[bytes] = []
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            chunks.append(chunk["data"])
    return b"".join(chunks)


async def mp3_to_pcm16k(mp3_bytes: bytes, speed: float = 1.0) -> bytes:
    """Giải mã MP3 -> PCM 16-bit 16kHz mono bằng FFmpeg (~0.03s)."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "mp3",
        "-i",
        "pipe:0",
    ]
    if abs(speed - 1.0) > 0.02 and 0.5 <= speed <= 2.0:
        cmd.extend(["-filter:a", f"atempo={speed:.2f}"])
    cmd.extend(["-ar", str(SAMPLE_RATE), "-ac", "1", "-f", "s16le", "pipe:1"])

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    pcm_bytes, err = await proc.communicate(input=mp3_bytes)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg loi: {err.decode(errors='ignore')}")
    return pcm_bytes


async def text_to_pcm16k(text: str) -> bytes:
    """Chuyển văn bản -> PCM 16kHz cực nhanh (ưu tiên gTTS ~0.35s, có tùy chọn edge)."""
    clean_text = clean_for_tts(text)
    if not clean_text:
        return b""

    t0 = time.perf_counter()
    used_engine = TTS_ENGINE
    speed = 1.0

    if TTS_ENGINE == "edge":
        try:
            mp3_bytes = await asyncio.wait_for(edge_tts_to_mp3(clean_text), timeout=3.5)
            if not mp3_bytes:
                raise RuntimeError("Edge-TTS rong")
        except Exception as exc:
            logger.warning("Edge-TTS cham/loi (%s) -> chuyen nhanh sang gTTS", exc)
            used_engine = "gtts-fallback"
            mp3_bytes = await asyncio.to_thread(gtts_to_mp3_sync, clean_text)
            speed = TTS_SPEED
    else:
        used_engine = "gtts"
        mp3_bytes = await asyncio.to_thread(gtts_to_mp3_sync, clean_text)
        speed = TTS_SPEED

    t1 = time.perf_counter()
    pcm_bytes = await mp3_to_pcm16k(mp3_bytes, speed=speed)
    t2 = time.perf_counter()
    logger.info("[Timing] TTS(%s)=%.2fs | FFmpeg=%.2fs", used_engine, t1 - t0, t2 - t1)
    return pcm_bytes


def generate_fast_sync(
    contents: list[types.Content],
    system_instruction: str | None = None,
    use_search: bool = False,
    temperature: float = 0.5,
    max_output_tokens: int = 160,
):
    """
    Gọi Gemini ở chế độ phản hồi nhanh (tắt Thinking để giảm độ trễ từ ~8s xuống ~1s).
    Tự động fallback nếu model/SDK không hỗ trợ thinking_budget=0 hoặc google_search.
    """
    if gemini_client is None:
        raise RuntimeError("Chua cau hinh GEMINI_API_KEY tren Railway.")

    tools = [types.Tool(google_search=types.GoogleSearch())] if (use_search and ENABLE_GOOGLE_SEARCH) else None

    # Danh sách cấu hình thử từ nhanh nhất -> dự phòng an toàn
    thinking_attempts = [
        types.ThinkingConfig(thinking_budget=0),
        None,
    ]

    last_exc: Exception | None = None
    for think_cfg in thinking_attempts:
        for active_tools in ([tools, None] if tools is not None else [None]):
            try:
                cfg_kwargs = {
                    "temperature": temperature,
                    "max_output_tokens": max_output_tokens,
                }
                if system_instruction:
                    cfg_kwargs["system_instruction"] = system_instruction
                if active_tools is not None:
                    cfg_kwargs["tools"] = active_tools
                if think_cfg is not None:
                    cfg_kwargs["thinking_config"] = think_cfg

                return gemini_client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=contents,
                    config=types.GenerateContentConfig(**cfg_kwargs),
                )
            except Exception as exc:
                last_exc = exc
                logger.warning("Thu lai Gemini config khac do loi: %s", exc)
                continue

    raise last_exc or RuntimeError("Khong the goi Gemini API")


def transcribe_for_wake_sync(wav_bytes: bytes) -> str:
    """Chép lời siêu nhanh (tắt Thinking, không Search) để kiểm tra câu đánh thức."""
    t0 = time.perf_counter()
    response = generate_fast_sync(
        contents=[
            types.Content(
                role="user",
                parts=[
                    types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
                    types.Part.from_text(
                        text=(
                            "Chỉ chép lại chính xác lời người nói bằng tiếng Việt (không giải thích). "
                            "Câu đánh thức hay dùng: 'Xin chào người bạn nhỏ'. "
                            "Nếu chỉ là tạp âm, trả về rỗng."
                        )
                    ),
                ],
            )
        ],
        use_search=False,
        temperature=0.0,
        max_output_tokens=40,
    )
    logger.info("[Timing] Gemini(wake)=%.2fs", time.perf_counter() - t0)
    return (response.text or "").strip()


def ask_gemini_sync(
    history: deque,
    wav_bytes: bytes | None = None,
    user_text: str | None = None,
) -> tuple[str, str]:
    """Gọi Gemini phản hồi nhanh + lịch sử + Google Search trực tuyến."""
    t0 = time.perf_counter()
    contents: list[types.Content] = []
    for turn in history:
        if turn.get("user"):
            contents.append(types.Content(role="user", parts=[types.Part.from_text(text=turn["user"])]))
        if turn.get("assistant"):
            contents.append(types.Content(role="model", parts=[types.Part.from_text(text=turn["assistant"])]))

    parts: list[types.Part] = []
    if wav_bytes is not None:
        parts.append(types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"))
        parts.append(
            types.Part.from_text(
                text="Nghe âm thanh và trả lời ngắn gọn theo đúng 2 dòng USER: và AI:."
            )
        )
    else:
        parts.append(
            types.Part.from_text(
                text=f"Người dùng nói: {user_text}\nTrả lời ngắn gọn theo đúng 2 dòng USER: và AI:."
            )
        )

    contents.append(types.Content(role="user", parts=parts))

    response = generate_fast_sync(
        contents=contents,
        system_instruction=build_system_instruction(),
        use_search=True,
        temperature=0.5,
        max_output_tokens=160,
    )
    logger.info("[Timing] Gemini(chat)=%.2fs", time.perf_counter() - t0)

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
        "tts_engine": TTS_ENGINE,
        "google_search": ENABLE_GOOGLE_SEARCH,
        "wake_phrase": WAKE_PHRASE,
        "wake_timeout_sec": WAKE_TIMEOUT_SEC,
        "gemini_configured": bool(GEMINI_API_KEY),
    }


@app.get("/health")
async def health():
    return JSONResponse({"status": "healthy"})


@app.get("/test-tts")
async def test_tts(text: str = Query("Xin chào! Server AI tốc độ cao đã sẵn sàng.")):
    try:
        pcm_bytes = await text_to_pcm16k(text)
        wav_bytes = build_wav_bytes(pcm_bytes, SAMPLE_RATE)
        return Response(content=wav_bytes, media_type="audio/wav")
    except Exception as exc:
        logger.exception("Loi /test-tts")
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/reset")
async def reset_session(device_id: str = Query("esp32-s3-01")):
    sessions[device_id].clear()
    awake_until[device_id] = 0.0
    return {"status": "cleared", "device_id": device_id}


@app.post("/chat")
async def chat(
    request: Request,
    x_device_id: str = Header(default="esp32-s3-01"),
):
    global cached_wake_pcm

    if gemini_client is None:
        raise HTTPException(status_code=500, detail="Chua cau hinh GEMINI_API_KEY tren Railway.")

    t_start = time.perf_counter()
    wav_bytes = await request.body()
    if len(wav_bytes) < 100:
        raise HTTPException(status_code=400, detail="Du lieu am thanh qua ngan hoac rong.")

    now = time.monotonic()
    is_awake = now < awake_until[x_device_id]
    logger.info(
        "[%s] Nhan %d bytes WAV (%s)",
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
                return Response(status_code=204, headers={"X-AI-Awake": "0"})

            awake_until[x_device_id] = time.monotonic() + WAKE_TIMEOUT_SEC

            if not extra_cmd:
                if cached_wake_pcm is None:
                    cached_wake_pcm = await text_to_pcm16k(WAKE_REPLY)
                logger.info("[%s] Danh thuc xong trong %.2fs", x_device_id, time.perf_counter() - t_start)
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

            _, reply = await asyncio.to_thread(ask_gemini_sync, history, None, transcript)
            logger.info("[%s] AI  : %s", x_device_id, reply)
            history.append({"user": transcript, "assistant": reply})

            pcm_bytes = await text_to_pcm16k(reply)
            logger.info("[%s] Tong thoi gian: %.2fs", x_device_id, time.perf_counter() - t_start)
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
        else:
            awake_until[x_device_id] = time.monotonic() + WAKE_TIMEOUT_SEC
            if transcript:
                history.append({"user": transcript, "assistant": reply})

        pcm_bytes = await text_to_pcm16k(reply)
        logger.info(
            "[%s] Tong thoi gian: %.2fs | Tra ve %d bytes PCM (awake=%s)",
            x_device_id,
            time.perf_counter() - t_start,
            len(pcm_bytes),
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
