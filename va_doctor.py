"""Checks that everything the tool needs is installed, and says how to fix what is missing.

    python va.py doctor            check
    python va.py doctor --install  also install the missing Python libraries (pip)

Uses only the standard library, so it runs even when nothing else is installed yet.
"""
from __future__ import annotations

import importlib
import os
import subprocess
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import va_env  # noqa: E402

WIN = sys.platform.startswith("win")

# module to import, pip name, needed for what, required?
LIBS = [
    ("numpy", "numpy", "всё", True),
    ("scipy", "scipy", "разбор звука", True),
    ("soundfile", "soundfile", "чтение звука", True),
    ("librosa", "librosa", "поиск ударов в музыке", True),
    ("cv2", "opencv-python", "кадры, склейки, эффекты", True),
    ("mediapipe", "mediapipe", "огонь, лучи, обводка вокруг человека (без него работает всё остальное)", False),
    ("PIL", "pillow", "анимированный текст (fx add text)", False),
    ("onnxruntime", "onnxruntime", "поиск кадров по описанию (find \"...\"); без него find ищет по фильтрам", False),
]


def _py_cmd():
    """How the user should call this Python in a terminal."""
    exe = sys.executable or "python"
    return f'"{exe}"' if " " in exe else exe


def check(install=False):
    fixes = []
    ok_all = True
    print("Проверка video-agent\n")

    v = sys.version_info
    pyline = f"Python {v.major}.{v.minor}.{v.micro} ({sys.executable})"
    if v < (3, 9):
        print(f"[!!] {pyline}: слишком старый, нужен 3.10, 3.11 или 3.12")
        fixes.append("Поставь Python 3.12 с python.org (при установке отметь галочку «Add python.exe to PATH»), "
                     "или в терминале: winget install Python.Python.3.12")
        ok_all = False
    elif v >= (3, 13):
        print(f"[ok] {pyline}")
    else:
        print(f"[ok] {pyline}")

    missing = []
    for mod, pip_name, what, required in LIBS:
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, "__version__", "")
            print(f"[ok] {pip_name} {ver}")
        except Exception as e:  # ImportError, or a broken install
            mark = "[!!]" if required else "[--]"
            print(f"{mark} {pip_name}: не установлен ({what}). {type(e).__name__}: {str(e)[:80]}")
            missing.append((pip_name, required))
            if required:
                ok_all = False

    if missing and install:
        names = [n for n, _ in missing]
        print(f"\nСтавлю: {' '.join(names)} ...")
        req = os.path.join(HERE, "requirements.txt")
        cmd = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "-r", req]
        r = subprocess.run(cmd)
        if r.returncode != 0 and any(n == "mediapipe" for n in names):
            print("\nВсё сразу не встало, пробую без mediapipe ...")
            base = [n for n in names if n != "mediapipe"]
            if base:
                r = subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check"] + base)
        print("\nПроверяю ещё раз:\n")
        return check(install=False)
    if missing:
        names = " ".join(n for n, _ in missing)
        fixes.append(f"Поставь библиотеки: {_py_cmd()} -m pip install -r \"{os.path.join(HERE, 'requirements.txt')}\""
                     f"  (или: {_py_cmd()} \"{os.path.join(HERE, 'va.py')}\" doctor --install). Не хватает: {names}")
        if any(n == "mediapipe" for n, _ in missing) and v >= (3, 13):
            fixes.append("Если mediapipe не встанет на твой Python: для огня и обводки поставь Python 3.12 рядом "
                         "(winget install Python.Python.3.12) и запускай через py -3.12")

    found = va_env.setup()
    ff = va_env.find("ffmpeg")
    fp = va_env.find("ffprobe")
    if ff and fp:
        try:
            out = subprocess.run([ff, "-version"], capture_output=True, text=True, timeout=20).stdout.split("\n")[0]
        except Exception as e:
            out = f"не запускается: {e}"
        print(f"[ok] ffmpeg: {out[:70]} ({ff})")
    else:
        ok_all = False
        print("[!!] ffmpeg / ffprobe: не найдены")
        if WIN:
            fixes.append("Поставь ffmpeg: открой «Терминал» (или PowerShell) и введи  winget install Gyan.FFmpeg  "
                         "Потом закрой и снова открой приложение Claude, чтобы оно увидело ffmpeg. "
                         "Без winget: скачай архив «ffmpeg-release-essentials.zip» с gyan.dev, распакуй в C:\\ffmpeg "
                         "(внутри должна быть папка bin с ffmpeg.exe)")
        elif sys.platform == "darwin":
            fixes.append("Поставь ffmpeg: brew install ffmpeg")
        else:
            fixes.append("Поставь ffmpeg: sudo apt install ffmpeg")

    models = [os.path.join(d, "selfie_multiclass_256x256.tflite") for d in
              (os.environ.get("VA_MODELS") or "", os.path.join(HERE, "models"),
               os.path.join(os.path.expanduser("~"), ".video-agent", "models")) if d]
    if any(os.path.exists(m) for m in models):
        print("[ok] модель вырезки человека скачана")
    else:
        print("[--] модель вырезки человека скачается сама при первом огне или обводке (16 МБ)")

    try:
        test = os.path.join(HERE, ".write_test")
        with open(test, "w") as f:
            f.write("ok")
        os.remove(test)
    except Exception:
        print(f"[--] папка инструмента только для чтения ({HERE}); модель скачается в папку .video-agent у тебя дома")

    print()
    if ok_all:
        print("Всё готово, можно монтировать.")
        if fixes:
            print("\nНеобязательно:")
            for i, f in enumerate(fixes, 1):
                print(f"  {i}. {f}")
        return 0
    print("Что сделать:")
    for i, f in enumerate(fixes, 1):
        print(f"  {i}. {f}")
    if WIN:
        print("\nЕсли PowerShell пишет, что выполнение сценариев отключено: ничего включать не надо. "
              "Здесь нет .ps1, всё запускается через python или setup.bat (двойной щелчок).")
    return 1


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    return check(install="--install" in argv)


if __name__ == "__main__":
    sys.exit(main())
