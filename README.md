# ESP32-S3 AI Voice Server (Railway + Gemini + Edge-TTS)

Backend FastAPI nhận âm thanh WAV từ ESP32-S3 (`INMP441`), xử lý hội thoại trực tiếp bằng **Google Gemini**, tổng hợp giọng tiếng Việt bằng **Edge-TTS**, chuyển đổi sang **PCM 16kHz 16-bit mono** bằng **FFmpeg** và trả về để ESP32 phát trực tiếp ra loa **MAX98357A**.

---

## Bước 1: Lấy Gemini API Key
1. Truy cập https://aistudio.google.com/apikey
2. Nhấn **Create API key** và sao chép key lại.

## Bước 2: Deploy lên Railway

### Cách A: Deploy qua GitHub (khuyên dùng)
1. Push thư mục `railway_server` lên một repo GitHub của bạn.
2. Vào https://railway.com → **New Project** → **Deploy from GitHub repo** → chọn repo vừa tạo.
   - *(Nếu bạn push cả thư mục cha lên GitHub, vào **Settings → Source → Root Directory** nhập `railway_server`).*
3. Vào tab **Variables** của service → thêm biến:
   - `GEMINI_API_KEY` = `<API key bạn vừa lấy>`
   - *(Tùy chọn)* `TTS_VOICE` = `vi-VN-HoaiMyNeural` (giọng nữ) hoặc `vi-VN-NamMinhNeural` (giọng nam)
4. Vào tab **Settings → Networking → Public Networking** → nhấn **Generate Domain** để lấy link dạng:
   `https://ten-app-cua-ban.up.railway.app`

### Cách B: Deploy trực tiếp bằng Railway CLI (không cần GitHub)
Chạy trong thư mục `railway_server`:
```powershell
npm i -g @railway/cli
railway login
railway init
railway variables set GEMINI_API_KEY="YOUR_KEY"
railway up
railway domain
```

## Bước 3: Kiểm tra server trước khi nạp ESP32
Mở trình duyệt truy cập 2 link sau:
1. `https://ten-app-cua-ban.up.railway.app/` → Thấy `"gemini_configured": true` là cấu hình key chuẩn.
2. `https://ten-app-cua-ban.up.railway.app/test-tts?text=Xin+chao+ban` → Trình duyệt sẽ phát giọng tiếng Việt từ Edge-TTS.

## Bước 4: Nạp code cho ESP32-S3
1. Mở file `Main.ino.ino` trong Arduino IDE.
2. Sửa 3 dòng đầu file:
   - `WIFI_SSID`
   - `WIFI_PASS`
   - `SERVER_URL` = `"https://ten-app-cua-ban.up.railway.app/chat"`
3. Chọn cấu hình trong **Tools**:
   - **Board**: `ESP32S3 Dev Module`
   - **PSRAM**: `OPI PSRAM` *(quan trọng cho ESP32-S3 N16R8 để thu âm tới 8 giây)*
   - **USB CDC On Boot**: `Enabled` *(nếu muốn xem Serial Monitor qua cổng USB)*
4. Nạp code và mở Serial Monitor (`115200 baud`). Khi nghe thấy 3 tiếng chuông tăng dần, bạn có thể nói trực tiếp với AI!

## Mẹo tinh chỉnh VAD (nếu cần)
- Nếu mic quá nhạy (tự kích hoạt khi có tiếng quạt/xe): tăng `VAD_MIN_THRESHOLD` (từ `550.0f` lên `800.0f`–`1200.0f`) trong `Main.ino.ino`.
- Nếu phải nói to mic mới nhận: giảm `VAD_MIN_THRESHOLD` xuống `350.0f` hoặc giữ `MIC_SHIFT` ở `14`.
- Nếu ESP32 tự reset khi loa nói to: giảm `SPEAKER_VOLUME` từ `0.55f` xuống `0.35f` (hoặc cấp chân `VIN` của MAX98357A bằng `5V` thay vì `3V3`).

