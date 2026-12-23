import cv2
import time
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from cvzone.HandTrackingModule import HandDetector
from rustypot import Scs0009PyController


class HandGestureControlGUI:
    def __init__(self, serial_port="COM7", baudrate=1000000):
        """
        带GUI的手势控制器（v2 — 含防抖/限幅/同步写入/安全闭环）
        """
        print("正在初始化手势控制GUI...")

        # 机械手参数
        self.serial_port = serial_port
        self.baudrate = baudrate
        self.hand_controller = None

        # 摄像头参数
        self.cap = None
        self.camera_width = 1280
        self.camera_height = 720

        # 手势参数
        self.detector = None
        self.current_gesture = "等待检测"
        self.finger_count = 0
        self.last_gesture_time = time.time()
        self.gesture_cooldown = 0.5

        # ── 改进1: 运动平滑（增量式限幅） ──
        self.last_command_angles = {}   # servo_id → 上一次实际下发的角度(度)
        self.max_delta = 5              # 每帧最大角度变化量(度)
        self.target_action = None       # 当前目标动作（用于每帧平滑逼近目标）

        # ── 改进2: 手势防抖（帧间一致性投票） ──
        self.gesture_vote_count = 0
        self.gesture_vote_threshold = 3  # 需要连续 N 帧识别为同一手势才触发
        self.last_voted_gesture = None

        # ── 改进3: 安全闭环 ──
        self.safety_error_start_time = {}  # servo_id → 偏差首次超过阈值的时间
        self.safety_angle_threshold = 30   # 允许的最大角度偏差(度)
        self.safety_time_threshold = 1.0   # 偏差持续时间阈值(秒)
        self.safety_triggered = False      # 是否已触发紧急停止
        self.last_safety_check_time = 0
        self.safety_check_interval = 0.2   # 安全检查间隔(秒)，避免频繁读串口

        # GUI 现代深色配色 (BGR)
        self.colors = {
            "primary": (140, 230, 80),     # 翡翠绿
            "secondary": (255, 200, 70),   # 天青蓝
            "accent": (0, 190, 255),       # 琥珀橙
            "warning": (90, 90, 255),      # 珊瑚红
            "info": (245, 245, 245),       # 柔白
            "muted": (170, 175, 185),      # 次要灰
            "bg": (28, 30, 36),            # 深灰卡片底色
            "border": (65, 72, 86),        # 卡片细边框
        }

        # 中文字体缓存（解决 OpenCV putText 中文显示问号的问题）
        self.fonts = self._load_chinese_fonts()

        # 手指名称
        self.finger_names = ["大拇指", "食指", "中指", "无名指", "小指"]

        # 初始化系统
        self.initialize_system()

    # ═══════════════════════════════════════════════════════════════
    # 初始化
    # ═══════════════════════════════════════════════════════════════

    def initialize_system(self):
        """初始化系统组件（启动阶段的 time.sleep 保留，不影响主循环实时性）"""
        # 初始化机械手控制器
        try:
            self.hand_controller = Scs0009PyController(
                serial_port=self.serial_port,
                baudrate=self.baudrate,
                timeout=0.5,
            )
            print("✅ 机械手控制器初始化成功")

            # 启用所有舵机
            for servo_id in range(1, 9):
                self.hand_controller.write_torque_enable(servo_id, 1)
            time.sleep(0.5)
            print("✅ 所有舵机已启用")

            # 尝试读取当前位置，初始化 last_command_angles
            for servo_id in range(1, 9):
                try:
                    pos_rad = self.hand_controller.read_present_position(servo_id)
                    self.last_command_angles[servo_id] = np.rad2deg(pos_rad)
                except Exception:
                    self.last_command_angles[servo_id] = 0.0

            # 移动到初始张开位置
            self.target_action = "open"
            self.move_to_position("open")

        except Exception as e:
            print(f"❌ 机械手初始化失败: {e}")
            self.hand_controller = None

        # 初始化摄像头
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                print("❌ 无法打开摄像头")
                return

            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.camera_width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.camera_height)
            print("✅ 摄像头初始化成功")

        except Exception as e:
            print(f"❌ 摄像头初始化失败: {e}")
            self.cap = None

        # 初始化手势检测器
        try:
            self.detector = HandDetector(
                detectionCon=0.7,
                maxHands=1,
                minTrackCon=0.5
            )
            print("✅ 手势检测器初始化成功")
        except Exception as e:
            print(f"❌ 手势检测器初始化失败: {e}")
            self.detector = None

        print("✅ 系统初始化完成")

    # ═══════════════════════════════════════════════════════════════
    # 改进4: 串口通讯优化 — 批量同步写入
    # ═══════════════════════════════════════════════════════════════

    @staticmethod
    def _angle_rad_to_raw(angle_rad):
        """
        将弧度角度转换为 SCS 舵机原始值。
        SCS 协议: 0–4095 对应 0–360°，中点(0 rad)为 2048。
        """
        raw = int(2048 + angle_rad * 4096 / (2 * np.pi))
        return max(0, min(4095, raw))

    def move_to_position(self, gesture_name):
        """
        移动机械手到指定手势位置。

        改进点：
        - 增量限幅：每帧角度变化不超过 max_delta(5°)
        - 批量同步写入：优先使用 sync_write_raw_goal_position 一次发送 8 路指令
        """
        if self.hand_controller is None:
            return
        if self.safety_triggered:
            print("⚠️ 安全锁已触发，忽略移动指令")
            return

        # 手指中间位置
        middle_positions = {
            1: 3,  2: 0,    # 食指
            3: -5, 4: -8,   # 中指
            5: -2, 6: 5,    # 无名指
            7: -12, 8: 0    # 大拇指
        }

        # 手势角度偏移
        gesture_offsets = {
            "open": {
                1: -30, 2: 30,
                3: -30, 4: 30,
                5: -30, 6: 30,
                7: -30, 8: 30
            },
            "fist": {
                1: 60, 2: -60,
                3: 60, 4: -60,
                5: 60, 6: -60,
                7: 60, 8: -60
            },
            "point": {
                1: -20, 2: 40,
                3: 60, 4: -60,
                5: 60, 6: -60,
                7: 60, 8: -60
            },
            "victory": {
                1: -30, 2: 30,
                3: -30, 4: 30,
                5: 60, 6: -60,
                7: 60, 8: -60
            },
            "like": {
                1: 60, 2: -60,
                3: 60, 4: -60,
                5: 60, 6: -60,
                7: -30, 8: 30
            }
        }

        if gesture_name not in gesture_offsets:
            return

        offsets = gesture_offsets[gesture_name]
        target_angles_deg = {}

        # ── 第一遍：计算目标角度 + 增量限幅 ──
        needs_move = False
        for servo_id in range(1, 9):
            raw_target = middle_positions[servo_id] + offsets[servo_id]
            # 硬限位保护 ±90°
            raw_target = max(-90, min(90, raw_target))

            # 增量限幅
            prev_angle = self.last_command_angles.get(servo_id, raw_target)
            delta = raw_target - prev_angle
            if abs(delta) > self.max_delta:
                raw_target = prev_angle + (self.max_delta if delta > 0 else -self.max_delta)

            if abs(raw_target - prev_angle) > 0.1 or servo_id not in self.last_command_angles:
                needs_move = True

            target_angles_deg[servo_id] = raw_target

        if not needs_move:
            return

        try:
            # ── 第二遍：下发指令 ──
            # 先批量设置速度（紧密发送，无 sleep）
            for servo_id in range(1, 9):
                self.hand_controller.write_goal_speed(servo_id, 4)

            # 构建 ID 列表与目标弧度列表
            ids = list(range(1, 9))
            rad_values = [np.deg2rad(target_angles_deg[i]) for i in ids]

            # 优先使用 rustypot 原生弧度批量同步写入（避免手动 4096 换算与 SCS0009 0-1023 不匹配）
            try:
                self.hand_controller.sync_write_goal_position(ids, rad_values)
            except (AttributeError, Exception):
                for servo_id in range(1, 9):
                    self.hand_controller.write_goal_position(
                        servo_id, rad_values[servo_id - 1]
                    )

            # 记录最终下发的角度，供下次限幅和安全检查使用
            for servo_id in range(1, 9):
                self.last_command_angles[servo_id] = target_angles_deg[servo_id]

        except Exception as e:
            print(f"移动机械手时出错: {e}")

    # ═══════════════════════════════════════════════════════════════
    # 改进2: 手势防抖 — 帧间一致性投票
    # ═══════════════════════════════════════════════════════════════

    @staticmethod
    def _is_thumb_up(lm_list):
        """
        基于几何距离判断大拇指是否伸直（不依赖左右手标签，不受镜像翻转影响）。
        比较拇指指尖(4)与指节(3)到小指根部(17)的距离：
        伸直时指尖显著远离小指根部，弯曲内收时指尖靠近小指根部。
        """
        if not lm_list or len(lm_list) < 18:
            return 0
        tip = np.array(lm_list[4][:2], dtype=np.float32)
        ip = np.array(lm_list[3][:2], dtype=np.float32)
        pinky_mcp = np.array(lm_list[17][:2], dtype=np.float32)
        dist_tip = np.linalg.norm(tip - pinky_mcp)
        dist_ip = np.linalg.norm(ip - pinky_mcp)
        return 1 if dist_tip > dist_ip * 1.12 else 0

    @staticmethod
    def _classify_gesture(fingers):
        """根据手指状态列表返回手势名称（纯函数，无副作用）"""
        finger_count = sum(fingers)

        if finger_count == 0:
            return "握拳"
        elif finger_count == 1:
            if len(fingers) > 1 and fingers[1] == 1:
                return "食指指向"
            elif len(fingers) > 0 and fingers[0] == 1:
                return "点赞"
            else:
                return "单指手势"
        elif finger_count == 2:
            if len(fingers) > 2 and fingers[1] == 1 and fingers[2] == 1:
                return "胜利手势"
            else:
                return "双指手势"
        elif finger_count == 5:
            return "张开手"
        else:
            return f"{finger_count}指手势"

    @staticmethod
    def _gesture_to_action(gesture_name):
        """将中文手势名映射为 move_to_position 的 action key"""
        mapping = {
            "握拳": "fist",
            "张开手": "open",
            "食指指向": "point",
            "胜利手势": "victory",
            "点赞": "like",
        }
        return mapping.get(gesture_name)

    def process_gesture(self, fingers):
        """
        处理手势识别结果。

        改进点：
        - 帧间一致性投票：需连续 gesture_vote_threshold(3) 帧识别为同一手势才触发
        - 冷却时间使用时间戳，完全不阻塞主循环
        """
        current_time = time.time()

        # 冷却检查（基于时间戳的非阻塞判断，替代 time.sleep）
        if current_time - self.last_gesture_time < self.gesture_cooldown:
            return

        self.finger_count = sum(fingers)
        new_gesture = self._classify_gesture(fingers)

        # ── 帧间一致性投票 ──
        if new_gesture == self.last_voted_gesture:
            self.gesture_vote_count += 1
        else:
            self.gesture_vote_count = 1
            self.last_voted_gesture = new_gesture

        # 达到阈值 → 确认手势，切换目标动作（后续每帧平滑逼近）
        if self.gesture_vote_count >= self.gesture_vote_threshold:
            if new_gesture != self.current_gesture:
                self.current_gesture = new_gesture
                self.last_gesture_time = current_time

                action = self._gesture_to_action(new_gesture)
                if action:
                    self.target_action = action
                    self.move_to_position(action)

    # ═══════════════════════════════════════════════════════════════
    # 改进3: 安全闭环
    # ═══════════════════════════════════════════════════════════════

    def _check_safety(self):
        """
        安全闭环检查（在主循环中周期性调用）。

        - 读取舵机当前位置反馈
        - 若 |目标 − 实际| > 30° 且持续超过 1 秒 → 紧急停机
        - 使用 time.time() 时间戳，不阻塞
        """
        if self.hand_controller is None or self.safety_triggered:
            return

        current_time = time.time()
        # 节流：不每帧检查，降低串口负载
        if current_time - self.last_safety_check_time < self.safety_check_interval:
            return
        self.last_safety_check_time = current_time

        for servo_id in range(1, 9):
            try:
                present_rad = self.hand_controller.read_present_position(servo_id)
                present_deg = np.rad2deg(present_rad)

                target_deg = self.last_command_angles.get(servo_id)
                if target_deg is None:
                    continue

                deviation = abs(present_deg - target_deg)

                if deviation > self.safety_angle_threshold:
                    # 偏差超阈值 → 记录或累加时间
                    if servo_id not in self.safety_error_start_time:
                        self.safety_error_start_time[servo_id] = current_time
                    else:
                        elapsed = current_time - self.safety_error_start_time[servo_id]
                        if elapsed >= self.safety_time_threshold:
                            print(
                                f"⚠️ [安全警报] 舵机#{servo_id} 偏差 {deviation:.1f}° "
                                f"持续 {elapsed:.1f}s | "
                                f"目标:{target_deg:.1f}° 实际:{present_deg:.1f}°"
                            )
                            self._emergency_stop()
                            return
                else:
                    # 偏差在容许范围内，清除该舵机的错误计时
                    self.safety_error_start_time.pop(servo_id, None)

            except Exception:
                # 读取失败（舵机离线/超时等），静默跳过
                pass

    def _emergency_stop(self):
        """紧急停止：释放所有舵机扭矩，阻止后续运动指令"""
        if self.safety_triggered:
            return
        self.safety_triggered = True
        print("🛑 [紧急停止] 偏差超限，释放所有舵机扭矩！")
        print("   请检查机械手是否有物理卡阻或线路故障。")
        try:
            for servo_id in range(1, 9):
                self.hand_controller.write_torque_enable(servo_id, 0)
            print("✅ 所有舵机扭矩已释放")
        except Exception as e:
            print(f"紧急停止异常: {e}")

    # ═══════════════════════════════════════════════════════════════
    # GUI 绘制（现代深色半透明 HUD + Pillow 中文渲染）
    # ═══════════════════════════════════════════════════════════════

    @staticmethod
    def _load_chinese_fonts():
        """加载 Windows 系统自带中文字体，避免 cv2.putText 出现问号"""
        candidates_regular = [
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\Deng.ttf",
            r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\simsun.ttc",
        ]
        candidates_bold = [
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\Dengb.ttf",
            r"C:\Windows\Fonts\simhei.ttf",
        ]

        reg_path = next((p for p in candidates_regular if os.path.exists(p)), None)
        bold_path = next((p for p in candidates_bold if os.path.exists(p)), reg_path)

        def make_font(path, size):
            if path:
                try:
                    return ImageFont.truetype(path, size)
                except Exception:
                    pass
            return ImageFont.load_default()

        return {
            "title": make_font(bold_path, 26),
            "h2": make_font(bold_path, 19),
            "body": make_font(reg_path, 17),
            "small": make_font(reg_path, 14),
            "badge": make_font(bold_path, 15),
        }

    @staticmethod
    def _bgr_to_rgb(color):
        return (color[2], color[1], color[0])

    @staticmethod
    def _draw_panel(frame, x1, y1, x2, y2, bg_color, border_color=None, alpha=0.72):
        """绘制带半透明效果和细边框的矩形卡片"""
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), bg_color, -1)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        if border_color is not None:
            cv2.rectangle(frame, (x1, y1), (x2, y2), border_color, 1, cv2.LINE_AA)

    def render_hud(self, frame, fingers, fps):
        """单次 PIL 转换绘制全部中文 HUD，兼顾清晰度与流畅度"""
        height, width = frame.shape[:2]

        # ── 1. 先用 OpenCV 画所有半透明底板、进度条、指示灯 ──
        # 顶部信息条
        bar_h = 108
        self._draw_panel(frame, 0, 0, width, bar_h, self.colors["bg"], None, alpha=0.78)
        cv2.line(frame, (0, bar_h), (width, bar_h), self.colors["border"], 1)
        # 顶部细强调线
        accent_line = self.colors["warning"] if self.safety_triggered else self.colors["secondary"]
        cv2.line(frame, (0, 0), (width, 0), accent_line, 3)

        # 防抖投票进度条（分格绘制，清晰直观）
        vote_x, vote_y = 24, 74
        seg_w, seg_h, seg_gap = 38, 12, 6
        for i in range(self.gesture_vote_threshold):
            sx = vote_x + 86 + i * (seg_w + seg_gap)
            filled = i < self.gesture_vote_count
            color = self.colors["primary"] if filled else (58, 63, 74)
            cv2.rectangle(frame, (sx, vote_y), (sx + seg_w, vote_y + seg_h), color, -1)
            cv2.rectangle(frame, (sx, vote_y), (sx + seg_w, vote_y + seg_h), self.colors["border"], 1)

        # 右上角状态胶囊
        badge_w, badge_h = 186, 36
        bx1, by1 = width - badge_w - 24, 20
        bx2, by2 = width - 24, 20 + badge_h
        if self.safety_triggered:
            badge_border = self.colors["warning"]
            badge_dot = self.colors["warning"]
            status_text = "紧急停止 (已卸力)"
        elif self.hand_controller:
            badge_border = self.colors["primary"]
            badge_dot = self.colors["primary"]
            status_text = "机械手已连接"
        else:
            badge_border = self.colors["accent"]
            badge_dot = self.colors["accent"]
            status_text = "仅视觉模式"
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (42, 46, 56), -1)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), badge_border, 1, cv2.LINE_AA)
        cv2.circle(frame, (bx1 + 18, (by1 + by2) // 2), 6, badge_dot, -1, cv2.LINE_AA)

        # 右侧手指状态卡片
        if fingers is not None:
            fx1, fy1 = width - 236, 130
            fx2, fy2 = width - 20, 130 + 210
            self._draw_panel(frame, fx1, fy1, fx2, fy2, self.colors["bg"], self.colors["border"], alpha=0.76)
            cv2.line(frame, (fx1 + 14, fy1 + 42), (fx2 - 14, fy1 + 42), self.colors["border"], 1)

            for i in range(len(self.finger_names)):
                y_row = fy1 + 60 + i * 29
                active = i < len(fingers) and fingers[i] == 1
                dot_color = self.colors["primary"] if active else (75, 80, 92)
                # 状态条 + 圆点
                cv2.rectangle(frame, (fx2 - 86, y_row + 2), (fx2 - 22, y_row + 14), (48, 52, 62), -1)
                if active:
                    cv2.rectangle(frame, (fx2 - 86, y_row + 2), (fx2 - 22, y_row + 14), dot_color, -1)
                cv2.circle(frame, (fx1 + 22, y_row + 8), 5, dot_color, -1, cv2.LINE_AA)

        # 左下角手势与快捷键卡片
        gx1, gy1 = 20, height - 205
        gx2, gy2 = 305, height - 20
        self._draw_panel(frame, gx1, gy1, gx2, gy2, self.colors["bg"], self.colors["border"], alpha=0.76)
        cv2.line(frame, (gx1 + 14, gy1 + 40), (gx2 - 14, gy1 + 40), self.colors["border"], 1)

        # 右下角 FPS 胶囊
        fps_x1, fps_y1 = width - 118, height - 52
        fps_x2, fps_y2 = width - 20, height - 20
        self._draw_panel(frame, fps_x1, fps_y1, fps_x2, fps_y2, self.colors["bg"], self.colors["border"], alpha=0.78)

        # ── 2. 一次性转 PIL 绘制所有清晰中文 ──
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        draw = ImageDraw.Draw(img)

        c_primary = self._bgr_to_rgb(self.colors["primary"])
        c_secondary = self._bgr_to_rgb(self.colors["secondary"])
        c_accent = self._bgr_to_rgb(self.colors["accent"])
        c_warning = self._bgr_to_rgb(self.colors["warning"])
        c_info = self._bgr_to_rgb(self.colors["info"])
        c_muted = self._bgr_to_rgb(self.colors["muted"])

        # 顶部标题与状态
        draw.text((24, 16), "AmazingHand 手势控制系统", font=self.fonts["title"], fill=c_info)
        draw.text((24, 49), f"当前手势：", font=self.fonts["body"], fill=c_muted)
        draw.text((108, 49), f"{self.current_gesture}", font=self.fonts["h2"], fill=c_secondary)
        draw.text((260, 49), f"伸直手指：{self.finger_count} / 5", font=self.fonts["body"], fill=c_info)
        draw.text((24, 70), "防抖确认：", font=self.fonts["small"], fill=c_muted)
        vote_text_x = vote_x + 86 + self.gesture_vote_threshold * (seg_w + seg_gap) + 8
        draw.text(
            (vote_text_x, 70),
            f"{self.gesture_vote_count}/{self.gesture_vote_threshold}",
            font=self.fonts["small"],
            fill=c_primary if self.gesture_vote_count >= self.gesture_vote_threshold else c_muted,
        )

        # 右上角状态文字与提示
        badge_text_color = c_warning if self.safety_triggered else (c_primary if self.hand_controller else c_accent)
        draw.text((bx1 + 32, by1 + 8), status_text, font=self.fonts["badge"], fill=badge_text_color)
        draw.text((width - 270, 68), "Q 退出   |   R 解除急停", font=self.fonts["small"], fill=c_muted)

        # 右侧手指状态文字
        if fingers is not None:
            draw.text((fx1 + 16, fy1 + 12), "手指检测状态", font=self.fonts["h2"], fill=c_secondary)
            for i, finger_name in enumerate(self.finger_names):
                y_row = fy1 + 56 + i * 29
                active = i < len(fingers) and fingers[i] == 1
                draw.text((fx1 + 36, y_row), finger_name, font=self.fonts["body"], fill=c_info)
                draw.text(
                    (fx1 + 98, y_row + 1),
                    "伸直" if active else "弯曲",
                    font=self.fonts["small"],
                    fill=c_primary if active else c_muted,
                )

        # 左下角手势与快捷键
        draw.text((gx1 + 16, gy1 + 10), "手势与手动按键", font=self.fonts["h2"], fill=c_secondary)
        guide_items = [
            ("F", "握拳", "机械手握拳"),
            ("O", "张开手", "机械手张开"),
            ("P", "食指指向", "食指伸直"),
            ("V", "胜利手势", "比出 V 字"),
            ("-", "点赞", "竖起大拇指"),
        ]
        for i, (key_label, gesture_label, desc) in enumerate(guide_items):
            y_row = gy1 + 50 + i * 26
            draw.text((gx1 + 18, y_row), f"[{key_label}]", font=self.fonts["small"], fill=c_accent)
            draw.text((gx1 + 54, y_row), gesture_label, font=self.fonts["small"], fill=c_info)
            draw.text((gx1 + 148, y_row), f"→  {desc}", font=self.fonts["small"], fill=c_primary)

        # 右下角 FPS
        draw.text((fps_x1 + 18, fps_y1 + 6), f"FPS: {fps}", font=self.fonts["body"], fill=c_secondary)

        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    def draw_info_panel(self, frame):
        """兼容保留"""
        return frame

    def draw_finger_status(self, frame, fingers):
        """兼容保留"""
        return frame

    def draw_gesture_guide(self, frame):
        """兼容保留"""
        return frame

    def get_finger_status(self):
        """获取模拟的手指状态（用于显示）"""
        if self.current_gesture == "握拳":
            return [0, 0, 0, 0, 0]
        elif self.current_gesture == "张开手":
            return [1, 1, 1, 1, 1]
        elif self.current_gesture == "食指指向":
            return [0, 1, 0, 0, 0]
        elif self.current_gesture == "胜利手势":
            return [0, 1, 1, 0, 0]
        elif self.current_gesture == "点赞":
            return [1, 0, 0, 0, 0]
        else:
            if self.finger_count == 0:
                return [0, 0, 0, 0, 0]
            elif self.finger_count == 5:
                return [1, 1, 1, 1, 1]
            else:
                status = [0, 0, 0, 0, 0]
                for i in range(min(self.finger_count, 5)):
                    status[i] = 1
                return status

    # ═══════════════════════════════════════════════════════════════
    # 改进1: 主循环 — 完全非阻塞
    # ═══════════════════════════════════════════════════════════════

    def run(self):
        """
        运行主程序。

        主循环中不含任何 time.sleep() 调用：
        - 手势冷却 → time.time() 时间戳判断
        - 安全检查 → time.time() 节流判断
        - 所有运动指令 → 即时下发，不等待完成
        """
        if self.cap is None:
            print("❌ 摄像头未初始化，无法运行")
            return

        if self.detector is None:
            print("❌ 手势检测器未初始化，无法运行")
            return

        print("\n" + "=" * 60)
        print("手势控制机械手系统 v2 - 已启动")
        print("=" * 60)
        print("操作说明:")
        print("  1. 将手放入摄像头画面中")
        print("  2. 尝试不同的手势（需保持 3 帧以上确认）")
        print("  3. 观察机械手的平滑响应")
        print("  4. 按 'Q' 键退出 | 按 'R' 键解除安全锁")
        print("=" * 60)
        print("新增特性: 帧间防抖 | 增量限幅 | 同步写入 | 安全闭环")
        print("=" * 60)

        frame_count = 0
        fps = 0
        last_fps_time = time.time()
        # 上一帧检测到手标志（用于日志节流）
        hand_was_detected = False

        # 主循环 ── 全程无 time.sleep()
        while True:
            # FPS 统计
            frame_count += 1
            current_time = time.time()
            if current_time - last_fps_time >= 1.0:
                fps = frame_count
                frame_count = 0
                last_fps_time = current_time

            # 读取摄像头帧
            success, frame = self.cap.read()
            if not success:
                print("无法读取摄像头帧")
                break

            # 水平翻转（镜像效果）
            frame = cv2.flip(frame, 1)

            # MediaPipe 手部检测
            hands, frame = self.detector.findHands(frame, draw=True)

            detected_fingers = None
            if hands:
                if not hand_was_detected:
                    hand_was_detected = True

                hand = hands[0]
                lmList = hand["lmList"]

                # cvzone 内置手指状态，大拇指改用镜像无关的几何距离判断
                fingers = self.detector.fingersUp(hand)
                if fingers and lmList:
                    fingers[0] = self._is_thumb_up(lmList)
                detected_fingers = fingers

                # 手势识别 + 防抖投票 + 动作触发
                self.process_gesture(fingers)

                # 绘制手部骨架
                if lmList:
                    connections = [
                        [0, 1, 2, 3, 4],
                        [0, 5, 6, 7, 8],
                        [0, 9, 10, 11, 12],
                        [0, 13, 14, 15, 16],
                        [0, 17, 18, 19, 20]
                    ]
                    for connection in connections:
                        for i in range(len(connection) - 1):
                            pt1 = tuple(lmList[connection[i]][:2])
                            pt2 = tuple(lmList[connection[i + 1]][:2])
                            cv2.line(frame, pt1, pt2, self.colors["primary"], 2)

                    for point in lmList:
                        x, y = int(point[0]), int(point[1])
                        cv2.circle(frame, (x, y), 6, (0, 255, 255), -1)
                        cv2.circle(frame, (x, y), 8, (255, 0, 0), 2)
            else:
                if hand_was_detected:
                    hand_was_detected = False
                self.current_gesture = "等待检测"
                self.finger_count = 0
                # 手部丢失时重置投票
                self.gesture_vote_count = 0
                self.last_voted_gesture = None

            # 若当前有目标动作，每帧继续平滑逼近（解决 max_delta=5° 只动一步就停的问题）
            if self.target_action and not self.safety_triggered:
                self.move_to_position(self.target_action)

            # 安全闭环检查（时间戳节流，不阻塞）
            self._check_safety()

            # 统一绘制现代深色中文 HUD
            frame = self.render_hud(frame, detected_fingers, fps)

            # 图像显示（窗口标题用英文避免 Windows OpenCV 标题乱码）
            cv2.imshow("AmazingHand Gesture Control v2", frame)

            # 按键处理
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == ord('Q'):
                print("\n用户请求退出程序")
                break
            elif key == ord('r') or key == ord('R'):
                # 手动解除安全锁
                if self.safety_triggered:
                    self.safety_triggered = False
                    self.safety_error_start_time.clear()
                    print("🔓 安全锁已手动解除，重新启用舵机...")
                    try:
                        for servo_id in range(1, 9):
                            self.hand_controller.write_torque_enable(servo_id, 1)
                        print("✅ 舵机已重新启用")
                    except Exception as e:
                        print(f"重新启用舵机失败: {e}")
            elif key == ord('o') or key == ord('O'):
                self.target_action = "open"
                self.move_to_position("open")
                self.current_gesture = "张开手(手动)"
            elif key == ord('f') or key == ord('F'):
                self.target_action = "fist"
                self.move_to_position("fist")
                self.current_gesture = "握拳(手动)"
            elif key == ord('v') or key == ord('V'):
                self.target_action = "victory"
                self.move_to_position("victory")
                self.current_gesture = "胜利手势(手动)"
            elif key == ord('p') or key == ord('P'):
                self.target_action = "point"
                self.move_to_position("point")
                self.current_gesture = "食指指向(手动)"

        # 清理资源
        self.cleanup()

    def cleanup(self):
        """清理资源（关闭阶段的 time.sleep 保留，不影响实时性）"""
        print("\n正在清理资源...")

        if self.cap:
            self.cap.release()
            print("✅ 摄像头已释放")

        cv2.destroyAllWindows()

        if self.hand_controller:
            self.move_to_position("open")
            time.sleep(1)

            try:
                for servo_id in range(1, 9):
                    self.hand_controller.write_torque_enable(servo_id, 0)
                print("✅ 所有舵机已禁用")
            except Exception as e:
                print(f"⚠️ 禁用舵机时出错: {e}")

        print("✅ 程序已安全退出")


def check_dependencies():
    """检查必要的依赖"""
    try:
        import cv2
        import numpy as np
        from cvzone.HandTrackingModule import HandDetector
        print("✅ 所有依赖已安装")
        return True
    except ImportError as e:
        print(f"❌ 缺少依赖: {e}")
        print("\n请运行以下命令安装:")
        print("pip install opencv-python")
        print("pip install cvzone")
        print("pip install numpy")
        return False


def main():
    """主函数"""
    print("=" * 60)
    print("手势控制机械手系统 v2")
    print("=" * 60)

    if not check_dependencies():
        return

    try:
        controller = HandGestureControlGUI(serial_port="COM7")
        controller.run()

    except KeyboardInterrupt:
        print("\n程序被用户中断")
    except Exception as e:
        print(f"\n❌ 程序运行出错: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("\n程序结束")


if __name__ == "__main__":
    main()
