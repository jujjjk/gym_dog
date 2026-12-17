#!/usr/bin/env bash
# 一键安装 URDF4 Graceful Warm 800（Real-ID 真机对齐版）到 Jetson
# - 完整备份原配置（含已有 warm800 资源与 ~/bin/urdf4-run）
# - 安装 warm800 资源、launch、STAND_HOLD 静态零偏标定与离线快捷命令
# - 默认将手柄 LB+A (~/bin/urdf4-run) 切换到 warm800，并保留 urdf4-use-model 2400 一键回切
set -euo pipefail

JETSON_REPO="${JETSON_REPO:-$HOME/gym_dog-urdf4-lzc2}"
OVERLAY_TGZ="${1:-$(cd "$(dirname "$0")" && pwd)/urdf4_graceful_warm800_jetson_overlay.tar.gz}"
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
  "zhenji/mydog_ros2_ws/src/mydog_policy/mydog_policy/urdf4_lzc2_blind.py"
  "zhenji/mydog_ros2_ws/src/mydog_policy/resource/urdf4_graceful_2400"
)
if [ -d "$JETSON_REPO/zhenji/mydog_ros2_ws/src/mydog_policy/resource/urdf4_graceful_warm800" ]; then
  BACKUP_PATHS+=("zhenji/mydog_ros2_ws/src/mydog_policy/resource/urdf4_graceful_warm800")
fi
tar -czf "$BACKUP_DIR/pre_warm800_${STAMP}.tar.gz" -C "$JETSON_REPO" "${BACKUP_PATHS[@]}"
if [ -e "$HOME/bin/urdf4-run" ] && [ ! -L "$HOME/bin/urdf4-run" ]; then
  cp -a "$HOME/bin/urdf4-run" "$BACKUP_DIR/urdf4-run.pre_warm800_${STAMP}"
  if [ ! -e "$HOME/bin/urdf4-2400-stand" ]; then
    cp -a "$HOME/bin/urdf4-run" "$HOME/bin/urdf4-2400-stand"
  fi
fi

tar -xzf "$OVERLAY_TGZ" -C "$JETSON_REPO"

set +u
source /opt/ros/humble/setup.bash
cd "$JETSON_REPO/zhenji/mydog_ros2_ws"
colcon build --packages-select mydog_policy --symlink-install
set -u

# 生成纯离线快捷命令（使用实际 JETSON_REPO 路径，绝不硬编码）
cat <<EOF > "$HOME/bin/urdf4-warm800-stand"
#!/usr/bin/env bash
set -e
export ROS_LOCALHOST_ONLY=1
export ROS_DOMAIN_ID=99
source /opt/ros/humble/setup.bash
source "${JETSON_REPO}/zhenji/mydog_ros2_ws/install/setup.bash"
exec ros2 launch mydog_policy urdf4_graceful_warm800.launch.py enable_motion:=true "\$@"
EOF

cat <<EOF > "$HOME/bin/urdf4-warm800-stand-full"
#!/usr/bin/env bash
set -e
export ROS_LOCALHOST_ONLY=1
export ROS_DOMAIN_ID=99
source /opt/ros/humble/setup.bash
source "${JETSON_REPO}/zhenji/mydog_ros2_ws/install/setup.bash"
SHARE="\$(ros2 pkg prefix mydog_policy)/share/mydog_policy/models/urdf4_graceful_warm800"
exec ros2 launch mydog_policy urdf4_graceful_warm800.launch.py enable_motion:=true profile:="\$SHARE/motion_profile.real_rs01_full.json" "\$@"
EOF

# P0 修复：~/start_policy 是 ROS2 Topic (std_msgs/msg/Empty)，不是 Service！
cat <<EOF > "$HOME/bin/urdf4-warm800-start"
#!/usr/bin/env bash
set -e
export ROS_LOCALHOST_ONLY=1
export ROS_DOMAIN_ID=99
source /opt/ros/humble/setup.bash
source "${JETSON_REPO}/zhenji/mydog_ros2_ws/install/setup.bash"
exec ros2 topic pub --once /mydog_urdf4_lzc2_motion/start_policy std_msgs/msg/Empty "{}"
EOF

# P1 修复：明确绑定手柄 LB+A (~/bin/urdf4-run) 的模型切换器，默认切到 warm800 且随时可切回 2400
cat <<EOF > "$HOME/bin/urdf4-use-model"
#!/usr/bin/env bash
set -euo pipefail
TARGET="\${1:-}"
case "\$TARGET" in
  warm800)
    ln -sfn "\$HOME/bin/urdf4-warm800-stand" "\$HOME/bin/urdf4-run"
    ;;
  warm800-full)
    ln -sfn "\$HOME/bin/urdf4-warm800-stand-full" "\$HOME/bin/urdf4-run"
    ;;
  2400)
    if [ -x "\$HOME/bin/urdf4-2400-run" ]; then
      ln -sfn "\$HOME/bin/urdf4-2400-run" "\$HOME/bin/urdf4-run"
    elif [ -x "\$HOME/bin/urdf4-2400-stand" ]; then
      ln -sfn "\$HOME/bin/urdf4-2400-stand" "\$HOME/bin/urdf4-run"
    else
      echo "ERROR: neither urdf4-2400-run nor urdf4-2400-stand found" >&2
      exit 1
    fi
    ;;
  status|"")
    echo "Current LB+A target (~/bin/urdf4-run) -> \$(readlink -f "\$HOME/bin/urdf4-run" 2>/dev/null || echo 'missing')"
    echo "Usage: urdf4-use-model <warm800|warm800-full|2400|status>"
    exit 0
    ;;
  *)
    echo "Unknown model '\$TARGET'. Use: warm800 | warm800-full | 2400 | status" >&2
    exit 1
    ;;
esac
echo "Active LB+A model switched: ~/bin/urdf4-run -> \$(readlink -f "\$HOME/bin/urdf4-run")"
EOF

chmod +x \
  "$HOME/bin/urdf4-warm800-stand" \
  "$HOME/bin/urdf4-warm800-stand-full" \
  "$HOME/bin/urdf4-warm800-start" \
  "$HOME/bin/urdf4-use-model"

# 默认将手柄 LB+A 绑定至 Warm 800（保守限速）
"$HOME/bin/urdf4-use-model" warm800

echo "DONE! Backup: $BACKUP_DIR/pre_warm800_${STAMP}.tar.gz"
echo "Commands: urdf4-warm800-stand | urdf4-warm800-stand-full | urdf4-warm800-start | urdf4-use-model <warm800|warm800-full|2400>"
