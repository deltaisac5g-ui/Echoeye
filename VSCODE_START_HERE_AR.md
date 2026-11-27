# فتح EchoEye في Visual Studio Code

1. فك ضغط ZIP.
2. افتح المجلد الرئيسي في VS Code عبر File → Open Folder.
3. افتح Terminal ونفّذ أوامر إنشاء البيئة وتثبيت requirements الموجودة في `REPORT_S8_AR.md`.
4. من Command Palette اختر Python: Select Interpreter ثم `.venv`.
5. من Terminal → Run Task شغّل `EchoEye | S8 unit tests` أو `EchoEye | S8 real IQ L2 (OS-CFAR)`.

ملفات L1/L2/L3 موجودة بالفعل في `data/processed/`. ملف L0 `iq.h5` غير مرفق في هذه الحزمة، ولذلك اختبارات S5/S6/S7 المعتمدة عليه لن تعمل قبل توليده/توفيره.
