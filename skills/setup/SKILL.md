---
name: setup
description: Проверяет и ставит всё, что нужно плагину video-agent (Python, ffmpeg, библиотеки), и простыми словами говорит, что сделать, если чего-то нет. Используй, когда человек ставит плагин впервые или что-то не запускается.
---

# Установка video-agent

1. Найди Python: пробуй `py -3 --version`, `python --version`, `python3 --version` и бери первую команду,
   которая печатает «Python 3.». Это PY. На Windows `python`, который открывает Microsoft Store, не считается.
2. Запусти `$PY "${CLAUDE_PLUGIN_ROOT}/va.py" doctor` и перескажи итог человеку по-русски, коротко.
3. Не хватает библиотек: скажи, что поставишь их (около 300 МБ, пару минут), и запусти
   `$PY "${CLAUDE_PLUGIN_ROOT}/va.py" doctor --install`.
4. Нет Python: python.org, Python 3.12, галочка «Add python.exe to PATH» при установке, потом перезапустить
   приложение Claude. Или в «Терминале» Windows: `winget install Python.Python.3.12`.
5. Нет ffmpeg: в «Терминале» Windows `winget install Gyan.FFmpeg`, потом перезапустить приложение Claude.
   Без winget: архив ffmpeg-release-essentials.zip с gyan.dev, распаковать в `C:\ffmpeg`
   (внутри должна быть папка `bin` с `ffmpeg.exe`). Инструмент найдёт его сам.
6. PowerShell пишет «выполнение сценариев отключено»: ничего не меняй в политике. Плагину это не мешает,
   он не использует .ps1. Ещё один способ поставить всё без Claude: двойной щелчок по
   `${CLAUDE_PLUGIN_ROOT}/setup.bat`.
7. Когда `doctor` пишет «Всё готово», скажи: «Готово. Чтобы смонтировать эдит, напиши /video-agent:edit».
