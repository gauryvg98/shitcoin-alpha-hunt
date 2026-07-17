#!/usr/bin/env bash
# One-time server setup for the pump-sniper paper bot.
# Tested on Ubuntu/Debian (x86_64 and ARM). Run as root (or with sudo).
set -euo pipefail

# 1. Dedicated unprivileged user
id sniper &>/dev/null || useradd --create-home --shell /bin/bash sniper

# 2. Build toolchain
apt-get update -qq
apt-get install -y -qq build-essential curl git
sudo -u sniper bash -c \
  'command -v cargo >/dev/null || curl --proto "=https" --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal'

# 3. Project (rsync/scp/git-clone the repo to /home/sniper/pump-sniper first,
#    then run this script; it just builds whatever is there)
cd /home/sniper/pump-sniper
sudo -u sniper bash -c 'source ~/.cargo/env && cargo build --release'
sudo -u sniper mkdir -p data

# 4. systemd service (auto-start on boot, auto-restart on crash)
cp deploy/pump-sniper.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now pump-sniper

echo "done. follow logs with: journalctl -u pump-sniper -f"
