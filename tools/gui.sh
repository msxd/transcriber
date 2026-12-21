#!/usr/bin/env bash
set -euo pipefail
umask 077
command -v python3 >/dev/null || { echo "Установите python3 и python3-venv." >&2; exit 1; }
python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' || {
    echo "Нужен Python 3.10 или новее." >&2; exit 1;
}
if [[ -z ${QT_QPA_PLATFORM:-} ]]; then
    if [[ -n ${WAYLAND_DISPLAY:-} ]]; then
        export QT_QPA_PLATFORM='wayland;xcb'
    elif [[ -z ${DISPLAY:-} ]]; then
        echo "Графический сеанс недоступен. Запустите из WSL с WSLg и проверьте DISPLAY или WAYLAND_DISPLAY." >&2
        exit 1
    fi
fi
gui_venv="$HOME/.local/share/video-transcriber/gui-venv"
python="$gui_venv/bin/python"
if [[ ! -x $python ]] || ! "$python" -B -c 'from importlib.metadata import version; version("PySide6-Essentials")' 2>/dev/null; then
    case "${HF_HUB_OFFLINE:-}" in
        1|[Tt][Rr][Uu][Ee]|[Yy][Ee][Ss]|[Oo][Nn])
            echo "Автономный режим. Для окна сначала установите PySide6 Essentials в $gui_venv." >&2
            exit 1;;
    esac
    echo "Для окна нужен отдельный Python с PySide6 Essentials и shiboken6."
    echo "Ориентировочно 100 МБ + зависимости неизвестного размера. Модели сюда не входят."
    read -r -p "Создать или обновить $gui_venv и установить пакеты? [y/N] " answer || exit 0
    case "${answer,,}" in
        y|yes|д|да|1|+) ;;
        *) exit 0;;
    esac
    env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN python3 -m venv "$gui_venv" || {
        echo "Проверьте python3-venv и доступ к каталогу." >&2; exit 1;
    }
    env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN "$python" -m pip --disable-pip-version-check install \
        --only-binary=:all: 'PySide6-Essentials>=6.7,<7'
fi
"$python" -B -c 'from PySide6 import QtWidgets' || {
    echo "Ошибка загрузки Qt. Проверьте системные библиотеки WSLg по инструкции в README.md." >&2
    exit 1
}
exec "$python" -B -X utf8 "$(dirname -- "$0")/gui.py"
