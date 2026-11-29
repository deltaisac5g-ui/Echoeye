# فتح EchoEye في Visual Studio Code

1. فك ضغط ZIP.
2. افتح المجلد الرئيسي في VS Code عبر File → Open Folder.
3. افتح Terminal ونفّذ أوامر إنشاء البيئة وتثبيت requirements الموجودة في `README.md` (قسم التشغيل السريع).
4. من Command Palette اختر Python: Select Interpreter ثم `.venv`.
5. من Terminal → Run Task شغّل `EchoEye | S8 unit tests` أو `EchoEye | S8 real IQ L2 (OS-CFAR)`.

ملفات `iq.h5` و`iq_L1/L2/L3.h5` موجودة بالفعل في `data/processed/`. لو اتغيبوا (مثلًا ZIP بدون الملفات الكبيرة) ولّدهم: `run_all.bat` أو `python src/echoeye/channel/synthesis.py const_v` ثم `python src/echoeye/realism/pipeline.py`.
