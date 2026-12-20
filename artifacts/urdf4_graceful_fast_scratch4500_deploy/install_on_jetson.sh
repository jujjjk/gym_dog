#!/usr/bin/env bash
# 一键安装 URDF4 Graceful Fast Scratch 4500（2.0 m/s Real-ID + 反电动势对齐版）到 Jetson
# - 完整保留 Warm 800 与 2400 的全部代码、模型资源、launch 与快捷命令（绝不清除）
# - 独立快捷命令直接启动 urdf4_graceful_fast_scratch4500.launch.py，SPI 恢复失败直接报错不吞错
# - 统一生成标准 ~/bin/urdf4-teleop 读取 ~/urdf4-active-profile.json，不依赖文本替换
# - urdf4-use-model 校验 profile 的 model_id 与目标模型严格一致，杜绝历史残留错配
set -euo pipefail

JETSON_REPO="${JETSON_REPO:-$HOME/gym_dog-urdf4-lzc2}"
OVERLAY_TGZ="${1:-$(cd "$(dirname "$0")" && pwd)/urdf4_graceful_fast_scratch4500_jetson_overlay.tar.gz}"
BACKUP_DIR="$HOME/deploy_backups"
STAMP="$(date +%Y%m%d_%H%M%S)"

if [ ! -f "$OVERLAY_TGZ" ]; then
  echo "ERROR: overlay tarball not found: $OVERLAY_TGZ" >&2
  exit 1
fi
if [ ! -d "$JETSON_REPO/zhenji/mydog_ros2_ws" ]; then
  echo "ERROR: Jetson repo not found at $JETSON_REPO" >&2
  exit 1
fi

mkdir -p "$BACKUP_DIR" "$HOME/bin"
BACKUP_PATHS=(
  "zhenji/mydog_ros2_ws/src/mydog_policy/setup.py"
  "zhenji/mydog_ros2_ws/src/mydog_policy/launch"
)
if [ -d "$JETSON_REPO/zhenji/mydog_ros2_ws/src/mydog_policy/resource/urdf4_graceful_warm800" ]; then
  BACKUP_PATHS+=("zhenji/mydog_ros2_ws/src/mydog_policy/resource/urdf4_graceful_warm800")
fi
if [ -d "$JETSON_REPO/zhenji/mydog_ros2_ws/src/mydog_policy/resource/urdf4_graceful_fast_scratch4500" ]; then
  BACKUP_PATHS+=("zhenji/mydog_ros2_ws/src/mydog_policy/resource/urdf4_graceful_fast_scratch4500")
fi
tar -czf "$BACKUP_DIR/pre_scratch4500_${STAMP}.tar.gz" -C "$JETSON_REPO" "${BACKUP_PATHS[@]}"
if [ -f "$HOME/bin/urdf4-teleop" ]; then
  cp -a "$HOME/bin/urdf4-teleop" "$BACKUP_DIR/urdf4-teleop.pre_scratch4500_${STAMP}"
fi

tar -xzf "$OVERLAY_TGZ" -C "$JETSON_REPO"

set +u
source /opt/ros/humble/setup.bash
cd "$JETSON_REPO/zhenji/mydog_ros2_ws"
colcon build --packages-select mydog_policy --symlink-install
set -u

RES_BASE="$JETSON_REPO/zhenji/mydog_ros2_ws/src/mydog_policy/resource"
RES_DIR="$RES_BASE/urdf4_graceful_fast_scratch4500"
cp -f "$RES_DIR/motion_profile.real_rs01.json" "$HOME/urdf4-scratch4500-profile.json"
cp -f "$RES_DIR/motion_profile.real_rs01_full.json" "$HOME/urdf4-scratch4500-profile-full.json"

# 独立启动命令直接加载 urdf4_graceful_fast_scratch4500.launch.py；SPI 恢复失败立即报错中止，严禁吞错继续启动
{
  printf '#!/usr/bin/env bash\nset -eo pipefail\n'
  printf 'JETSON_REPO=%q\n' "$JETSON_REPO"
  cat <<'EOF'
export ROS_LOCALHOST_ONLY=1
export ROS_DOMAIN_ID=99
export PYTHONPATH="${JETSON_REPO}/zhenji/jetson_motor_service:${PYTHONPATH:-}"
if command -v systemctl >/dev/null 2>&1 && systemctl is-active --quiet lzc2-monitor 2>/dev/null; then
  sudo -n systemctl stop lzc2-monitor 2>/dev/null || true
fi
if [ -e /dev/spidev0.0 ] || [ -e /dev/spidev1.0 ]; then
  python3 -m closed_loop.bench --mode recover --speed-hz 10000000 --gap-us 50
fi
source /opt/ros/humble/setup.bash
source "${JETSON_REPO}/zhenji/mydog_ros2_ws/install/setup.bash"
PROFILE="${1:-$HOME/urdf4-scratch4500-profile.json}"
shift || true
exec ros2 launch mydog_policy urdf4_graceful_fast_scratch4500.launch.py enable_motion:=true profile:="$PROFILE" "$@"
EOF
} > "$HOME/bin/urdf4-scratch4500-stand"

cat <<'EOF' > "$HOME/bin/urdf4-scratch4500-stand-full"
#!/usr/bin/env bash
set -eo pipefail
exec "$HOME/bin/urdf4-scratch4500-stand" "${1:-$HOME/urdf4-scratch4500-profile-full.json}" "${@:2}"
EOF

{
  printf '#!/usr/bin/env bash\nset -e\n'
  printf 'JETSON_REPO=%q\n' "$JETSON_REPO"
  cat <<'EOF'
export ROS_LOCALHOST_ONLY=1
export ROS_DOMAIN_ID=99
source /opt/ros/humble/setup.bash
source "${JETSON_REPO}/zhenji/mydog_ros2_ws/install/setup.bash"
exec ros2 topic pub --once /mydog_urdf4_lzc2_motion/start_policy std_msgs/msg/Empty "{}"
EOF
} > "$HOME/bin/urdf4-scratch4500-start"

# 统一生成标准 ~/bin/urdf4-teleop（原文件已备份），无条件读取 ~/urdf4-active-profile.json，消除文本匹配替换风险
{
  printf '#!/usr/bin/env bash\nset -eo pipefail\n'
  printf 'DEPLOY="${URDF4_DEPLOY:-%s}"\n' "$JETSON_REPO"
  cat <<'EOF'
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-99}"
export ROS_LOCALHOST_ONLY=1
PROFILE="${URDF4_PROFILE:-$HOME/urdf4-active-profile.json}"
source /opt/ros/humble/setup.bash
source "$DEPLOY/zhenji/mydog_ros2_ws/install/setup.bash"
exec ros2 run mydog_policy mydog_urdf4_lzc2_teleop --profile "$PROFILE" "$@"
EOF
} > "$HOME/bin/urdf4-teleop"

# 升级 ~/bin/urdf4-use-model：严格校验 profile JSON 的 model_id 前缀与目标模型一致，
# 拒绝历史错配残留文件；并验证 ~/bin/urdf4-teleop 确实引用 ~/urdf4-active-profile.json。
{
  printf '#!/usr/bin/env bash\nset -euo pipefail\n'
  printf 'JETSON_REPO=%q\n' "$JETSON_REPO"
  cat <<'EOF'
RES_BASE="${JETSON_REPO}/zhenji/mydog_ros2_ws/src/mydog_policy/resource"
TARGET="${1:-}"

pick_verified_profile() {
  local expected_prefix="$1"
  shift
  python3 - "$expected_prefix" "$@" << 'PY'
import json, sys
from pathlib import Path

prefix = sys.argv[1]
cands = sys.argv[2:]
for raw in cands:
    p = Path(raw)
    if not p.is_file():
        continue
    try:
        mid = str(json.loads(p.read_text(encoding='utf-8')).get('model_id', ''))
    except Exception as exc:
        print(f"WARN: ignoring unreadable profile {p}: {exc}", file=sys.stderr)
        continue
    if mid.startswith(prefix):
        print(str(p))
        sys.exit(0)
    print(f"WARN: ignoring mismatched profile {p} (model_id='{mid}', expected prefix '{prefix}')", file=sys.stderr)

print(f"ERROR: no valid profile matching model_id prefix '{prefix}' (checked: {cands})", file=sys.stderr)
sys.exit(1)
PY
}

RUN_TARGET=""
PROFILE_TARGET=""
case "$TARGET" in
  scratch4500)
    RUN_TARGET="$HOME/bin/urdf4-scratch4500-stand"
    PROFILE_TARGET="$(pick_verified_profile "urdf4_blind_4500_" "$HOME/urdf4-scratch4500-profile.json" "$RES_BASE/urdf4_graceful_fast_scratch4500/motion_profile.real_rs01.json")"
    ;;
  scratch4500-full)
    RUN_TARGET="$HOME/bin/urdf4-scratch4500-stand-full"
    PROFILE_TARGET="$(pick_verified_profile "urdf4_blind_4500_" "$HOME/urdf4-scratch4500-profile-full.json" "$RES_BASE/urdf4_graceful_fast_scratch4500/motion_profile.real_rs01_full.json")"
    ;;
  warm800)
    RUN_TARGET="$HOME/bin/urdf4-warm800-stand"
    PROFILE_TARGET="$(pick_verified_profile "urdf4_blind_800_" "$HOME/urdf4-warm800-profile.json" "$RES_BASE/urdf4_graceful_warm800/motion_profile.real_rs01.json")"
    ;;
  warm800-full)
    RUN_TARGET="$HOME/bin/urdf4-warm800-stand-full"
    PROFILE_TARGET="$(pick_verified_profile "urdf4_blind_800_" "$HOME/urdf4-warm800-profile-full.json" "$RES_BASE/urdf4_graceful_warm800/motion_profile.real_rs01_full.json")"
    ;;
  2400)
    if [ -x "$HOME/bin/urdf4-2400-run" ]; then
      RUN_TARGET="$HOME/bin/urdf4-2400-run"
    elif [ -x "$HOME/bin/urdf4-2400-stand" ]; then
      RUN_TARGET="$HOME/bin/urdf4-2400-stand"
    else
      echo "ERROR: neither urdf4-2400-run nor urdf4-2400-stand found" >&2
      exit 1
    fi
    PROFILE_TARGET="$(pick_verified_profile "urdf4_blind_2400_" "$HOME/urdf4-2400-profile.json" "$RES_BASE/urdf4_graceful_2400/motion_profile.real_rs01.json")"
    ;;
  status|"")
    echo "Current LB+A target (~/bin/urdf4-run) -> $(readlink -f "$HOME/bin/urdf4-run" 2>/dev/null || echo 'missing')"
    echo "Current teleop profile (~/urdf4-active-profile.json) -> $(readlink -f "$HOME/urdf4-active-profile.json" 2>/dev/null || echo 'unset')"
    echo "Usage: urdf4-use-model <scratch4500|scratch4500-full|warm800|warm800-full|2400|status>"
    exit 0
    ;;
  *)
    echo "Unknown model '$TARGET'. Use: scratch4500 | scratch4500-full | warm800 | warm800-full | 2400 | status" >&2
    exit 1
    ;;
esac

if [ ! -x "$RUN_TARGET" ]; then
  echo "ERROR: launcher not executable: $RUN_TARGET" >&2
  exit 1
fi
if [ ! -f "$PROFILE_TARGET" ]; then
  echo "ERROR: profile not found: $PROFILE_TARGET" >&2
  exit 1
fi
if [ -f "$HOME/bin/urdf4-teleop" ] && ! grep -q "urdf4-active-profile.json" "$HOME/bin/urdf4-teleop"; then
  echo "ERROR: $HOME/bin/urdf4-teleop does not reference urdf4-active-profile.json; refusing partial switch" >&2
  exit 1
fi

ln -sfn "$RUN_TARGET" "$HOME/bin/urdf4-run"
ln -sfn "$PROFILE_TARGET" "$HOME/urdf4-active-profile.json"

if command -v systemctl >/dev/null 2>&1 && systemctl --user is-active urdf4-teleop.service >/dev/null 2>&1; then
  systemctl --user restart urdf4-teleop.service
fi

echo "Active LB+A model switched: ~/bin/urdf4-run -> $(readlink -f "$HOME/bin/urdf4-run")"
echo "Active teleop profile:      ~/urdf4-active-profile.json -> $(readlink -f "$HOME/urdf4-active-profile.json")"
EOF
} > "$HOME/bin/urdf4-use-model"

chmod +x \
  "$HOME/bin/urdf4-scratch4500-stand" \
  "$HOME/bin/urdf4-scratch4500-stand-full" \
  "$HOME/bin/urdf4-scratch4500-start" \
  "$HOME/bin/urdf4-teleop" \
  "$HOME/bin/urdf4-use-model"

# 默认切到 Scratch 4500 日常档（1.50 m/s），随时可用 urdf4-use-model warm800 切回 800
"$HOME/bin/urdf4-use-model" scratch4500

echo "DONE! Backup: $BACKUP_DIR/pre_scratch4500_${STAMP}.tar.gz"
echo "Commands: urdf4-scratch4500-stand | urdf4-scratch4500-stand-full | urdf4-scratch4500-start | urdf4-use-model <scratch4500|scratch4500-full|warm800|warm800-full|2400>"
