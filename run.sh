#!/usr/bin/env bash
# Chalane ke liye:  bash run.sh
# Pehli baar bot token aur owner id puchega, baad me kuch nahi puchega.
# Purana venv use karna ho:  VENV=~/venv bash run.sh
# Libraries dobara install karni ho:  UPDATE_DEPS=1 bash run.sh
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"
VENV="${VENV:-$DIR/venv}"

# opencv ke liye system libs
if [ "$(id -u)" = "0" ] && ! ldconfig -p | grep -q "libGL.so.1"; then
  apt-get update -y && apt-get install -y libgl1 libglib2.0-0
fi

[ -d "$VENV" ] || python3 -m venv "$VENV"
source "$VENV/bin/activate"

if [ ! -f "$VENV/.deps_ok" ] || [ "${UPDATE_DEPS:-0}" = "1" ]; then
  echo "Libraries install ho rahi hain (pehli baar 5-10 min lag sakte hain)..."
  pip install -q --upgrade pip
  python -c "import torch, torchvision" 2>/dev/null || \
    pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cpu
  pip install -q -r requirements.txt
  pip uninstall -y -q opencv-python opencv-python-headless 2>/dev/null || true
  pip install -q --force-reinstall --no-deps "opencv-contrib-python==4.11.0.86"
  pip install -q "numpy==1.26.4"
  touch "$VENV/.deps_ok"
fi

# token + owner id (sirf pehli baar puchega)
python bot.py --setup

# purana bot band karke naya chalao
if [ -f bot.pid ] && kill -0 "$(cat bot.pid)" 2>/dev/null; then
  kill "$(cat bot.pid)" || true
  sleep 2
fi
nohup python -u bot.py > bot.log 2>&1 &
echo $! > bot.pid
echo "Bot chal gaya ✅   log dekhne ke liye:  tail -f bot.log"
