# Cheque OCR Engine (Sayadi & National ID) — v1.0.0

موتور سبک و آفلاین استخراج خودکار **شناسه ۱۶ رقمی صیادی** و **کد/شناسه ملی صاحب حساب** از تصویر چک‌های صیادی ایران.  
کل پایپ‌لاین با سه مدل سبک **YOLO11n** آموزش داده شده و برای اجرا روی **سرور CPU (بدون نیاز به GPU، PyTorch یا Ultralytics)** صرفاً بر پایه `ONNX Runtime` بسته‌بندی شده است.

---

## قابلیت‌های کلیدی

- **مستقل از جهت عکس:** تشخیص و اصلاح خودکار چرخش‌های `0° / 90° / 180° / 270°` (عکس‌های کج، عمودی یا اسکرین‌شات گوشی).
- **پشتیبانی از فارسی و انگلیسی:** تشخیص همزمان ارقام فارسی (`۰-۹`) و لاتین (`0-9`) در چاپگرهای مختلف بانکی.
- **مقاوم در برابر نویز واقعی چک:** مقابله با چاپگر سوزنی (Dot-Matrix)، لبه QR Code، حروف فارسی مجاور نام صاحب حساب، خط خودکار آبی/مشکی و نقش‌ونگار رنگی کاغذ چک.
- **اعتبارسنجی و تعمیر هوشمند:** بررسی طول ۱۶ رقمی شناسه صیادی، اعتبارسنجی چک‌سام کد ملی ۱۰ رقمی (با تکمیل خودکار صفرهای ابتدایی) و شناسه ملی ۱۱ رقمی اشخاص حقوقی، به همراه تعمیر تک‌رقمی با استفاده از کاندیدای دوم (`Top-2 Repair`).
- **گیت اطمینان (`needs_review`):** جلوگیری از ثبت خطاهای خاموش با پرچم‌گذاری خودکار موارد کم‌اطمینان برای بازبینی سریع کاربر.
- **بسیار سبک برای Production:** مجموع حجم سه مدل ONNX حدود **۲۶ مگابایت** با مصرف رم پایین و اجرای سریع روی CPU.

---

## معماری پایپ‌لاین

پردازش هر تصویر چک طی ۳ مرحله متوالی انجام می‌شود:

```text
Input Image (BGR)
   │
   ▼
[1] orient.onnx (YOLO11n-cls, 224x224)
    └── تشخیص زاویه (0 / 90 / 180 / 270) و صاف کردن تصویر چک
   │
   ▼
[2] fields.onnx (YOLO11n, 800x800) + Geometric Disambiguation + Ink Enhance Fallback
    └── استخراج کادرهای sayadi_id (نیمه بالایی) و national_id (نیمه پایینی)
   │
   ▼
[3] digits.onnx (YOLO11n, 416x416) + Adaptive Multi-Pass + Checksum Validation
    └── خواندن ارقام، فیلتر خط مرکزی (حذف شبا/سریال مجاور)، اعتبارسنجی و خروجی JSON
```

### مشخصات مدل‌های نسخه `v1.0.0`

| فایل مدل | معماری | سایز ورودی | حجم (ONNX) | وظیفه و کلاس‌ها | مدل مرجع آموزش |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `orient.onnx` | YOLO11n-cls | `224×224` | `5.9 MB` | تشخیص جهت (`0`, `90`, `180`, `270`) | `orient_yolo11n_cls-3/best.pt` |
| `fields.onnx` | YOLO11n | `800×800` | `10.1 MB` | مکان‌یابی `0: sayadi_id` و `1: national_id` | `fields_yolo11n_v2-2/best.pt` |
| `digits.onnx` | YOLO11n | `416×416` | `10.0 MB` | تشخیص ارقام فارسی و انگلیسی (`0` تا `9`) | `digit_yolo11n_v2/last.pt` |

> **نکته حیاتی:** فایل `models/config.json` شامل نگاشت دقیق اندیس خروجی کلاس‌های `orient.onnx` است (مثلاً `0 -> "0"`, `1 -> "180"`, `2 -> "270"`, `3 -> "90"`). هرگز ترتیب کلاس‌های چرخش را به‌صورت Hardcode فرض نکنید و همیشه از `config.json` بخوانید.

---

## ساختار پروژه

```text
cheque-ocr/
├── models/
│   ├── config.json          # سایز ورودی مدل‌ها و نگاشت کلاس‌های جهت (داخل Git)
│   ├── orient.onnx          # دانلود از Release v1.0.0
│   ├── fields.onnx          # دانلود از Release v1.0.0
│   └── digits.onnx          # دانلود از Release v1.0.0
├── src/
│   ├── cheque_engine.py     # موتور اصلی Inference (خالص با ONNX Runtime)
│   └── example_usage.py     # اسکریپت تست سریع خط فرمان
├── requirements.txt         # وابستگی‌های سبک سرور (بدون PyTorch)
├── checksums.sha256         # هش SHA-256 برای تایید سلامت فایل‌های مدل
└── README.md
```

---

## نصب و راه‌اندازی سریع (Quick Start)

### ۱. کلون ریپازیتوری و نصب وابستگی‌ها
نیازمندی سیستم: **Python 3.10+** (تست‌شده روی Python 3.11 و 3.13).

```bash
git clone <REPO_URL>
cd cheque-ocr

python -m venv .venv
source .venv/bin/activate      # در ویندوز: .venv\Scripts\activate

pip install -r requirements.txt
```

محتوای `requirements.txt` صرفاً شامل سه کتابخانه سبک زیر است (استفاده از `opencv-python-headless` برای جلوگیری از خطای `libGL` روی سرورهای لینوکس و Docker):
- `onnxruntime>=1.18.0,<2.0.0`
- `opencv-python-headless>=4.9.0`
- `numpy>=1.26.0,<2.3.0`

### ۲. دانلود فایل‌های مدل از بخش Releases
فایل‌های باینری مدل در تاریخچه Git ذخیره نشده‌اند. از صفحه **Release `v1.0.0`** سه فایل زیر را دانلود کرده و دقیقاً در پوشه `models/` قرار دهید:
- `orient.onnx`
- `fields.onnx`
- `digits.onnx`

### ۳. تایید سلامت فایل‌ها (اختیاری ولی پیشنهادی در CI/CD)
```bash
sha256sum --ignore-missing -c checksums.sha256
```

### ۴. تست ۱۰ ثانیه‌ای از خط فرمان
```bash
python src/example_usage.py /path/to/cheque_image.jpg
```

---

## نحوه استفاده در بک‌اند (Python / FastAPI)

### نکات مهم Production
1. **الگوی Singleton:** کلاس `ChequeOCREngine` را **فقط یک بار هنگام بالا آمدن سرویس** مقداردهی کنید (لود شدن ۳ سشن ONNX حدود ۳۰۰ تا ۵۰۰ میلی‌ثانیه طول می‌کشد). هرگز داخل Endpoint به ازای هر درخواست، شیء جدید نسازید.
2. **تنظیم `num_threads`:**
   - اگر سرویس با **۱ Worker** اجرا می‌شود: `num_threads=4` (یا معادل تعداد هسته CPU).
   - اگر با چند Worker (مثلاً `uvicorn --workers 4`) اجرا می‌شود: `num_threads=1` یا `2` بگذارید تا تداخل Thread (CPU Contention) رخ ندهد.
3. **Thread-Safety:** متد `engine.process(img_bgr)` وضعیت داخلی مدل را تغییر نمی‌دهد و `onnxruntime.InferenceSession.run()` برای فراخوانی همزمان امن (Thread-Safe) است.
4. **فرمت ورودی:** تصویر باید آرایه `numpy.ndarray` با کانال رنگی **BGR** (استاندارد OpenCV) باشد. اگر تصویر خیلی بزرگ است (مثلاً دوربین ۴۸ مگاپیکسلی)، نیازی به کاهش رزولوشن شدید نیست، ولی حفظ عرض بین `1200px` تا `2200px` بهترین تعادل سرعت و دقت را می‌دهد.

### نمونه کد آماده FastAPI

```python
from contextlib import asynccontextmanager
import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from src.cheque_engine import ChequeOCREngine

engine: ChequeOCREngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    engine = ChequeOCREngine(models_dir="models", num_threads=4)
    yield
    engine = None


app = FastAPI(title="Cheque OCR Service", lifespan=lifespan)


@app.post("/v1/ocr/cheque")
async def parse_cheque(file: UploadFile = File(...)):
    raw_bytes = await file.read()
    np_arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.")

    # min_digit_conf قابل تنظیم است (پیش‌فرض: 0.65)
    result = engine.process(img_bgr, min_digit_conf=0.65)
    return result
```

### نمونه Dockerfile سبک (CPU)

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY models/ ./models/
COPY src/ ./src/

# در صورت دانلود خودکار مدل‌ها از Release هنگام Build، فایل‌های .onnx را در /app/models قرار دهید
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
```

---

## قرارداد خروجی (Output JSON Schema) و منطق UI/UX

خروجی متد `engine.process(img_bgr, min_digit_conf=0.65)` ساختاری به شکل زیر دارد:

```json
{
  "rotation": "90",
  "sayadi_id": {
    "value": "7961050053202344",
    "valid": true,
    "min_conf": 0.78,
    "needs_review": false
  },
  "national_id": {
    "value": "0420362789",
    "valid": true,
    "min_conf": 0.82,
    "repaired": false,
    "needs_review": false
  },
  "latency_ms": 487.5
}
```

### توضیح فیلدها و رفتار پیشنهادی در کلاینت

| فیلد | نوع | توضیح |
| :--- | :---: | :--- |
| `rotation` | `string` | زاویه تشخیص‌داده‌شده تصویر ورودی (`"0"`, `"90"`, `"180"`, `"270"`). |
| `value` | `string \| null` | مقدار عددی استخراج‌شده با ارقام انگلیسی (در صورت عدم تشخیص: `null`). برای کد ملی‌های ۸ یا ۹ رقمی، صفرهای ابتدایی به‌صورت خودکار اضافه می‌شوند (`zfill(10)`). |
| `valid` | `boolean` | برای `sayadi_id`: دقیقاً ۱۶ رقمی بودن. برای `national_id`: پاس شدن الگوریتم چک‌سام کد ملی ۱۰ رقمی یا شناسه ملی ۱۱ رقمی حقوقی. |
| `min_conf` | `float` | کمترین ضریب اطمینان در میان تک‌تک ارقام خوانده‌شده (`0.0` تا `1.0`). |
| `repaired` | `boolean` | (فقط در `national_id`) اگر `true` باشد یعنی یک رقم مشکوک با کاندیدای دوم و اعتبارسنجی چک‌سام اصلاح شده است. |
| `needs_review` | `boolean` | پرچم تصمیم‌گیری UI: اگر `valid == false` یا `min_conf < min_digit_conf` (یا در کد ملی `repaired == true`) باشد، مقدار `true` می‌گیرد. |
| `latency_ms` | `float` | زمان کل پردازش روی CPU بر حسب میلی‌ثانیه. |

**قانون پیشنهادی برای اپلیکیشن / فرانت‌اند:**
- **`valid == true` و `needs_review == false`:** مقدار به‌صورت خودکار در فرم ثبت شود (تایید سبز).
- **`valid == true` و `needs_review == true`:** مقدار در فیلد قرار بگیرد اما با **کادر زرد/هشدار** از کاربر خواسته شود قبل از ثبت نهایی یک نگاه سریع به آن بیندازد (زیرا حداقل یک رقم اطمینان زیر `0.65` داشته است).
- **`valid == false` یا `value == null`:** درخواست ورود دستی یا عکس‌برداری مجدد با نور بهتر از کاربر.

---

## گزارش ارزیابی و عملکرد (Benchmark)

ارزیابی End-to-End موتور خالص ONNX روی مجموعه تست واقعی شامل **۲۸ تصویر چک از بانک‌های مختلف ایران** (ملت، تجارت، صادرات، سپه و... با چرخش‌های مختلف، اسکرین‌شات گوشی، خط خودکار و چاپ سوزنی) انجام شده است:

| متریک | نتیجه | توضیحات |
| :--- | :---: | :--- |
| تشخیص جهت (`orient.onnx`) | **100%** (`28/28`) | بدون خطای چرخش |
| اعتبار ساختاری شناسه صیادی (`16 digits`) | **100%** (`28/28`) | شامل ارقام فارسی و انگلیسی |
| اعتبار چک‌سام کد/شناسه ملی | **96.4%** (`27/28`) | ۱ مورد عدم تشخیص روی امضای پررنگ بانک سپه |
| پوشش خطاهای سخت با گیت `needs_review` | **100%** | تمام موارد واقعاً خطادار با `needs_review=true` شکار شدند (`8/28` مورد پرچم‌گذاری شد) |
| میانگین زمان اجرا (CPU 2-Thread Xeon) | **~500–600 ms** | روی سرور ۴ هسته‌ای مدرن حدود **200–300 ms** به ازای هر چک |

---

## محدودیت‌های شناخته‌شده و مسیر بهبود (Active Learning)

در نسخه `v1.0.0` مدل ارقام به‌طور کامل روی دیتای مصنوعی (Synthetic) آموزش دیده و هیچ رقم واقعی برچسب‌گذاری‌شده‌ای ندیده است. سه مورد خاص زیر ممکن است نیاز به بازبینی کاربر (`needs_review: true`) داشته باشند:
1. **فونت صفرِ تخت/پهن در برخی چاپگرهای قدیمی (به‌خصوص برخی چک‌های بانک صادرات):** ممکن است صفرهای کشیده با خط تیره اشتباه گرفته شوند (با `min_conf` پایین پرچم‌گذاری می‌شود).
2. **امضا یا خط خودکار ضخیمِ مشکی روی اعداد:** فیلتر داخلی `_ink_enhance` جوهر آبی/قرمز را به‌خوبی تضعیف می‌کند، اما جوهر مشکی ضخیم روی بدنه رقم همچنان می‌تواند باعث خطا شود.
3. **چاپ سوزنی بسیار محو همراه با امضا:** ممکن است کادر کد ملی پیدا نشود (`value: null`).

**پیشنهاد برای تیم بک‌اند (بهبود به بالای ۹۹٪ در نسخه `v1.1`):**  
در صورتی که مجوز سیاست حریم خصوصی پروژه اجازه می‌دهد، صرفاً **برش کوچکِ (Crop) فیلدهایی که کاربر مقدار آن‌ها را اصلاح کرده** همراه با عدد تاییدشده (بدون ذخیره کل تصویر چک) لاگ شود. با جمع‌آوری ۱۰۰ تا ۲۰۰ برش واقعی از کیس‌های سخت، فاین‌تیون مدل ارقام این سه محدودیت را به‌صورت دائمی برطرف خواهد کرد.

---

## یادداشت برای تیم موبایل (اجرای آفلاین On-Device)

در فایل پیوست `source_weights_pt_v1.0.0.zip` در بخش Releases، وزن‌های اصلی PyTorch (`.pt`) هر سه مدل قرار داده شده‌اند. در صورت نیاز به اجرای مدل‌ها روی گوشی (Flutter / Android / iOS):

- **گزینه ۱ (سریع‌ترین):** استفاده مستقیم از همین ۳ فایل `.onnx` با پکیج `onnxruntime` در Android/iOS/Flutter و پورت کردن منطق پس‌پردازش `src/cheque_engine.py`.
- **گزینه ۲ (TFLite / CoreML):** تبدیل مستقیم فایل‌های `.pt` با دستور Ultralytics:

```bash
# مثال تبدیل برای Android / Flutter (TFLite FP16)
yolo export model=orient_best.pt format=tflite imgsz=224 half=True
yolo export model=fields_best.pt format=tflite imgsz=800 half=True
yolo export model=digits_last.pt format=tflite imgsz=416 half=True

# مثال تبدیل برای iOS (CoreML)
yolo export model=digits_last.pt format=coreml imgsz=416 nms=False
```

> **معماری پیشنهادی هیبرید (موبایل + سرور):** اجرای پیش‌تست روی گوشی؛ در صورتی که `valid == true` و `min_conf >= 0.75` بود تایید آنی در کلاینت، و در غیر این صورت ارسال تصویر به API سرور یا نمایش کادر بازبینی به کاربر.