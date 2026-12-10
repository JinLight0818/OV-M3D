#!/usr/bin/env bash
# OV-M3D iPhone USB-C tunnel helper.
#
# UNVERIFIED path: usbmuxd + iproxy forwarding to DroidCam's port on the phone.
# This has not been tested here because there is no iPhone or USB cable. The
# browser probe below is the first physical check. The script never runs sudo.
set -u

LOCAL_PORT="${1:-4747}"
DEVICE_PORT="${2:-4747}"
PROXY_PID=""

usage() {
    cat <<'EOF'
Хэрэглээ:
  scripts/iphone_usb.sh [local_port] [device_port]

Өгөгдмөл: 4747 4747
Жишээ:    scripts/iphone_usb.sh 4747 4747
EOF
}

# shellcheck disable=SC2329  # invoked by the EXIT/INT/TERM trap
cleanup() {
    if [ -n "$PROXY_PID" ] && kill -0 "$PROXY_PID" 2>/dev/null; then
        kill "$PROXY_PID" 2>/dev/null || true
        wait "$PROXY_PID" 2>/dev/null || true
    fi
    PROXY_PID=""
}
trap cleanup EXIT INT TERM

case "${1:-}" in
    -h|--help)
        usage
        exit 0
        ;;
esac

is_port() {
    case "$1" in
        ''|*[!0-9]*) return 1 ;;
    esac
    [ "$1" -ge 1 ] && [ "$1" -le 65535 ]
}

if ! is_port "$LOCAL_PORT" || ! is_port "$DEVICE_PORT"; then
    echo "Порт 1–65535 хоорондын бүхэл тоо байна." >&2
    usage >&2
    exit 2
fi

missing=()
command -v idevice_id >/dev/null 2>&1 || missing+=(libimobiledevice-utils)
command -v iproxy >/dev/null 2>&1 || missing+=(libusbmuxd-tools)
command -v curl >/dev/null 2>&1 || missing+=(curl)

if [ "${#missing[@]}" -gt 0 ]; then
    echo "Дутуу команд байна:"
    command -v idevice_id >/dev/null 2>&1 || echo "  - idevice_id"
    command -v iproxy >/dev/null 2>&1 || echo "  - iproxy"
    command -v curl >/dev/null 2>&1 || echo "  - curl"
    if ! command -v apt-cache >/dev/null 2>&1; then
        echo "apt-cache олдсонгүй; багцын нэрийг гараар шалгана уу." >&2
        exit 2
    fi
    for package in "${missing[@]}"; do
        if ! apt-cache show "$package" >/dev/null 2>&1; then
            echo "apt-cache дээр '$package' багц олдсонгүй. Суулгах командыг бүү таамаглаарай." >&2
            exit 2
        fi
    done
    echo
    echo "Ubuntu дээр дараах командыг ӨӨРӨӨ ажиллуулна уу (скрипт sudo ажиллуулахгүй):"
    echo "  sudo apt install ${missing[*]}"
    echo
    echo "Пакетуудыг apt-cache-аар шалгасан:"
    for package in "${missing[@]}"; do
        version=$(apt-cache show "$package" 2>/dev/null | awk '/^Version:/{print $2; exit}')
        echo "  $package ${version:-?}"
    done
    exit 2
fi

if command -v systemctl >/dev/null 2>&1; then
    service_state=$(systemctl is-active usbmuxd 2>/dev/null || true)
    echo "usbmuxd: ${service_state:-unknown}"
fi

devices=$(idevice_id -l 2>/dev/null || true)
if [ -z "$devices" ]; then
    cat >&2 <<'EOF'
iPhone олдсонгүй.
  1. iPhone-оо нээж, "Trust this computer" / "Энэ компьютерт итгэх" дарна уу.
  2. Кабелиа салгаж, дахин залгана уу.
  3. Дахин шалгана уу: idevice_id -l
  4. Хэрэв usbmuxd идэвхгүй бол: systemctl status usbmuxd
     (шаардлагатай бол зөвхөн хэрэглэгч өөрөө: sudo systemctl restart usbmuxd)
EOF
    exit 1
fi

echo "Илэрсэн iPhone:"
while IFS= read -r device; do
    echo "  $device"
done <<< "$devices"

if command -v ss >/dev/null 2>&1; then
    if ss -ltnH 2>/dev/null | awk '{print $4}' | grep -Eq "[:.]${LOCAL_PORT}$"; then
        echo "Локал порт ${LOCAL_PORT} аль хэдийн ашиглагдаж байна." >&2
        echo "Өөр порт өгнө үү: scripts/iphone_usb.sh 4748 ${DEVICE_PORT}" >&2
        exit 1
    fi
fi

echo "iproxy-г эхлүүлж байна: 127.0.0.1:${LOCAL_PORT} -> iPhone:${DEVICE_PORT}"
iproxy "$LOCAL_PORT" "$DEVICE_PORT" &
PROXY_PID=$!

sleep 0.7
if ! kill -0 "$PROXY_PID" 2>/dev/null; then
    echo "iproxy эхлэнгүй. Порт, usbmuxd эсвэл iPhone холболтыг шалгана уу." >&2
    PROXY_PID=""
    exit 1
fi

url="http://127.0.0.1:${LOCAL_PORT}/video"
probe_output=$(curl -sS -m 5 -I "$url" 2>&1)
probe_status=$?
if [ "$probe_status" -eq 0 ]; then
    status_line=$(printf '%s\n' "$probe_output" | head -n 1)
    echo "PROBE: OK — ${status_line}"
    if ! printf '%s\n' "$status_line" | grep -Eq 'HTTP/[0-9.]+ (2|3)[0-9][0-9]'; then
        echo "  Анхаар: HEAD хариу 2xx/3xx биш. DroidCam HEAD дэмжихгүй байж болно;"
        echo "  браузераар GET хийж видео урсаж байгаа эсэхийг шалгана уу."
    fi
else
    echo "PROBE: FAIL — curl exit ${probe_status}"
    echo "  Боломжит шалтгаан:"
    echo "  - iPhone дээр DroidCam нээлттэй биш эсвэл сервер 4747-д сонсохгүй байна;"
    echo "  - usbmuxd ажиллахгүй эсвэл Trust хийгдээгүй;"
    echo "  - iproxy зөв порт руу дамжуулаагүй эсвэл порт ашиглагдаж байна."
    echo "  Дараахыг шалгана уу: idevice_id -l; systemctl status usbmuxd"
    echo "  Браузераар нээх: ${url}"
fi

cat <<EOF

Апп-д тавих URL:
  ${url}

Одоо iproxy ажиллаж байна. Зогсоохдоо Ctrl-C дарна уу.
Энэ зам нь UNVERIFIED: iPhone + USB-C кабель дээр эхлээд браузераар
видео урсаж байгааг баталсны дараа л ажиллаж байна гэж үзнэ.
EOF

wait "$PROXY_PID"
proxy_status=$?
PROXY_PID=""
echo "iproxy зогслоо (exit ${proxy_status})."
exit "$proxy_status"
