"""
AmazingHand v3 — 基于视觉关键点的 4 指 8 自由度连续无级跟随控制系统

核心链路：
  USB 摄像头 -> MediaPipe 21 点 -> 向量点积关节夹角 -> 线性归一化
             -> 死区 + 一阶低通滤波 (EMA) -> 舵机角度插值映射
             -> ±90° 硬限位 / ±5° 增量限幅 -> Sync Write 同步下发
             -> 0.2s 节流位置回读安全闭环

快捷键：
  [ / ]  在线调节一阶低通滤波系数 alpha (0.05 ~ 1.00)
  R      解除急停安全锁并恢复舵机扭矩
  Q      安全退出并释放舵机扭矩
"""

import os
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from cvzone.HandTrackingModule import HandDetector
from rustypot import Scs0009PyController


# ═══════════════════════════════════════════════════════════════
# 核心几何与滤波函数
# ═══════════════════════════════════════════════════════════════

def compute_joint_angle(p_a, p_b, p_c):
    """计算以 p_b 为顶点的 ∠ABC 平面夹角（度，范围 0 ~ 180）。"""
    a = np.array(p_a[:2], dtype=np.float32)
    b = np.array(p_b[:2], dtype=np.float32)
    c = np.array(p_c[:2], dtype=np.float32)

    v1 = a - b
    v2 = c - b

    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)

    if norm1 < 1e-6 or norm2 < 1e-6:
        return 180.0

    cos_angle = np.dot(v1, v2) / (norm1 * norm2)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)

    return float(np.degrees(np.arccos(cos_angle)))


def normalize_bend(angle_deg, angle_open, angle_fist):
    """将关节夹角线性归一化为弯曲度 t（0.0 = 完全张开，1.0 = 完全握拳）。"""
    span = angle_open - angle_fist
    if abs(span) < 1e-6:
        return 0.0

    t = (angle_open - angle_deg) / span
    return float(np.clip(t, 0.0, 1.0))


def low_pass_filter(prev_val, raw_val, alpha=0.3):
    """带死区的一阶低通滤波（EMA，死区阈值 4%）。"""
    if abs(raw_val - prev_val) < 0.04:
        return float(prev_val)

    filtered = alpha * raw_val + (1.0 - alpha) * prev_val
    return float(filtered)


# ═══════════════════════════════════════════════════════════════
# 硬件参数与控制主类
# ═══════════════════════════════════════════════════════════════

# 4 根手指的配置（对应 AmazingHand 右手 ID 1~8）
FINGER_CONFIGS = [
    {
        "name": "食指",
        "key": "index",
        "landmarks": (5, 6, 8),      # 指根 - 中节 - 指尖
        "angle_open": 170.0,
        "angle_fist": 65.0,
        "servos": (1, 2),            # (Motor 1 右, Motor 2 左)
    },
    {
        "name": "中指",
        "key": "middle",
        "landmarks": (9, 10, 12),
        "angle_open": 170.0,
        "angle_fist": 65.0,
        "servos": (3, 4),
    },
    {
        "name": "无名指",
        "key": "ring",
        "landmarks": (13, 14, 16),
        "angle_open": 170.0,
        "angle_fist": 65.0,
        "servos": (5, 6),
    },
    {
        "name": "大拇指",
        "key": "thumb",
        "landmarks": (2, 3, 4),
        "angle_open": 168.0,
        "angle_fist": 115.0,         # 拇指活动范围比四指小，可按实测微调
        "servos": (7, 8),
    },
]

# 每颗舵机的标定中位偏置与张开/握拳角度偏置（复用 main (1).py）
MIDDLE_POSITIONS = {
    1: 3,   2: 0,    # 食指
    3: -5,  4: -8,   # 中指
    5: -2,  6: 5,    # 无名指
    7: -12, 8: 0,    # 大拇指
}
OPEN_OFFSETS = {1: -30, 2: 30,  3: -30, 4: 30,  5: -30, 6: 30,  7: -30, 8: 30}
FIST_OFFSETS = {1: 60,  2: -60, 3: 60,  4: -60, 5: 60,  6: -60, 7: 60,  8: -60}


class ContinuousHandController:
    def __init__(self, serial_port="COM7", baudrate=1000000):
        self.serial_port = serial_port
        self.baudrate = baudrate
        self.hand_controller = None
        self.cap = None
        self.detector = None

        # 滤波与平滑参数
        self.alpha = 0.30
        self.max_delta = 5.0                 # 每帧最大角度变化(度)
        self.filtered_bends = {cfg["key"]: 0.0 for cfg in FINGER_CONFIGS}
        self.raw_angles = {cfg["key"]: 180.0 for cfg in FINGER_CONFIGS}
        self.raw_bends = {cfg["key"]: 0.0 for cfg in FINGER_CONFIGS}
        self.last_command_angles = {}

        # 安全闭环参数
        self.safety_error_start_time = {}
        self.safety_angle_threshold = 30.0
        self.safety_time_threshold = 1.0
        self.safety_triggered = False
        self.last_safety_check_time = 0.0
        self.safety_check_interval = 0.2

        # 配色 (BGR)
        self.colors = {
            "primary": (140, 230, 80),
            "secondary": (255, 200, 70),
            "accent": (0, 190, 255),
            "warning": (90, 90, 255),
            "info": (245, 245, 245),
            "muted": (170, 175, 185),
            "bg": (28, 30, 36),
            "border": (65, 72, 86),
        }
        self.fonts = self._load_chinese_fonts()
        self._init_hardware()

    @staticmethod
    def _load_chinese_fonts():
        reg_candidates = [
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\Deng.ttf",
            r"C:\Windows\Fonts\simhei.ttf",
        ]
        bold_candidates = [
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\Dengb.ttf",
            r"C:\Windows\Fonts\simhei.ttf",
        ]
        reg = next((p for p in reg_candidates if os.path.exists(p)), None)
        bold = next((p for p in bold_candidates if os.path.exists(p)), reg)

        def make(path, size):
            if path:
                try:
                    return ImageFont.truetype(path, size)
                except Exception:
                    pass
            return ImageFont.load_default()

        return {
            "title": make(bold, 24),
            "h2": make(bold, 18),
            "body": make(reg, 16),
            "small": make(reg, 14),
            "badge": make(bold, 15),
        }

    @staticmethod
    def _bgr_to_rgb(c):
        return (c[2], c[1], c[0])

    @staticmethod
    def _draw_panel(frame, x1, y1, x2, y2, bg, border=None, alpha=0.76):
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), bg, -1)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        if border is not None:
            cv2.rectangle(frame, (x1, y1), (x2, y2), border, 1, cv2.LINE_AA)

    def _init_hardware(self):
        # 机械手（未连接时自动进入纯视觉预览模式）
        try:
            self.hand_controller = Scs0009PyController(
                serial_port=self.serial_port,
                baudrate=self.baudrate,
                timeout=0.5,
            )
            for sid in range(1, 9):
                self.hand_controller.write_torque_enable(sid, 1)
                self.hand_controller.write_goal_speed(sid, 4)
            time.sleep(0.3)
            for sid in range(1, 9):
                try:
                    self.last_command_angles[sid] = float(
                        np.rad2deg(self.hand_controller.read_present_position(sid))
                    )
                except Exception:
                    self.last_command_angles[sid] = 0.0
            print(f"✅ 机械手已连接 ({self.serial_port})")
        except Exception as e:
            print(f"⚠️ 未连接机械手，进入纯视觉预览模式: {e}")
            self.hand_controller = None

        # 摄像头
        self.cap = cv2.VideoCapture(0)
        if self.cap.isOpened():
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            print("✅ 摄像头已打开")
        else:
            print("❌ 无法打开摄像头")

        # 手部关键点检测器
        self.detector = HandDetector(detectionCon=0.7, maxHands=1, minTrackCon=0.5)

    def update_from_landmarks(self, lm_list):
        """从 21 个关键点计算 4 根手指的弯曲度，并经过低通滤波"""
        for cfg in FINGER_CONFIGS:
            i_a, i_b, i_c = cfg["landmarks"]
            angle = compute_joint_angle(lm_list[i_a], lm_list[i_b], lm_list[i_c])
            bend = normalize_bend(angle, cfg["angle_open"], cfg["angle_fist"])
            key = cfg["key"]
            self.raw_angles[key] = angle
            self.raw_bends[key] = bend
            self.filtered_bends[key] = low_pass_filter(
                self.filtered_bends[key], bend, self.alpha
            )

    def send_targets(self):
        """线性插值算出 8 路舵机角度 → 硬限位 ±90° → 增量限幅 ±5°/帧 → Sync Write"""
        if self.hand_controller is None or self.safety_triggered:
            return

        target_deg = {}
        needs_move = False
        for cfg in FINGER_CONFIGS:
            t = self.filtered_bends[cfg["key"]]
            for sid in cfg["servos"]:
                offset = OPEN_OFFSETS[sid] + t * (FIST_OFFSETS[sid] - OPEN_OFFSETS[sid])
                goal = float(np.clip(MIDDLE_POSITIONS[sid] + offset, -90.0, 90.0))

                prev = self.last_command_angles.get(sid, goal)
                delta = goal - prev
                if abs(delta) > self.max_delta:
                    goal = prev + (self.max_delta if delta > 0 else -self.max_delta)

                if abs(goal - prev) > 0.2 or sid not in self.last_command_angles:
                    needs_move = True
                target_deg[sid] = goal

        if not needs_move:
            return

        ids = list(range(1, 9))
        rad_values = [float(np.deg2rad(target_deg[i])) for i in ids]
        try:
            try:
                self.hand_controller.sync_write_goal_position(ids, rad_values)
            except Exception:
                for sid in ids:
                    self.hand_controller.write_goal_position(sid, rad_values[sid - 1])
            for sid in ids:
                self.last_command_angles[sid] = target_deg[sid]
        except Exception as e:
            print(f"发送指令失败: {e}")

    def _check_safety(self):
        if self.hand_controller is None or self.safety_triggered:
            return
        now = time.time()
        if now - self.last_safety_check_time < self.safety_check_interval:
            return
        self.last_safety_check_time = now

        for sid in range(1, 9):
            try:
                present_deg = float(np.rad2deg(self.hand_controller.read_present_position(sid)))
                target_deg = self.last_command_angles.get(sid)
                if target_deg is None:
                    continue
                if abs(present_deg - target_deg) > self.safety_angle_threshold:
                    start = self.safety_error_start_time.setdefault(sid, now)
                    if now - start >= self.safety_time_threshold:
                        self._emergency_stop(sid, abs(present_deg - target_deg))
                        return
                else:
                    self.safety_error_start_time.pop(sid, None)
            except Exception:
                pass

    def _emergency_stop(self, sid, deviation):
        self.safety_triggered = True
        print(f"🛑 [急停] 舵机#{sid} 偏差 {deviation:.1f}° 超时，释放全部扭矩")
        try:
            for i in range(1, 9):
                self.hand_controller.write_torque_enable(i, 0)
        except Exception:
            pass

    def render_hud(self, frame, hand_detected, fps):
        h, w = frame.shape[:2]

        # 顶部栏
        self._draw_panel(frame, 0, 0, w, 78, self.colors["bg"], None, alpha=0.80)
        cv2.line(frame, (0, 78), (w, 78), self.colors["border"], 1)
        accent = self.colors["warning"] if self.safety_triggered else self.colors["secondary"]
        cv2.line(frame, (0, 0), (w, 0), accent, 3)

        # 右侧 4 指弯曲度卡片
        px1, py1, px2, py2 = w - 310, 102, w - 20, 316
        self._draw_panel(frame, px1, py1, px2, py2, self.colors["bg"], self.colors["border"], alpha=0.78)
        cv2.line(frame, (px1 + 14, py1 + 40), (px2 - 14, py1 + 40), self.colors["border"], 1)

        bar_x1, bar_w, bar_h = px1 + 142, 132, 14
        for idx, cfg in enumerate(FINGER_CONFIGS):
            y = py1 + 60 + idx * 38
            val = self.filtered_bends[cfg["key"]]
            cv2.rectangle(frame, (bar_x1, y + 3), (bar_x1 + bar_w, y + 3 + bar_h), (48, 52, 62), -1)
            fill_w = int(bar_w * np.clip(val, 0.0, 1.0))
            if fill_w > 0:
                color = self.colors["primary"] if val < 0.7 else self.colors["accent"]
                cv2.rectangle(frame, (bar_x1, y + 3), (bar_x1 + fill_w, y + 3 + bar_h), color, -1)
            cv2.rectangle(frame, (bar_x1, y + 3), (bar_x1 + bar_w, y + 3 + bar_h), self.colors["border"], 1)

        # 左下角操作提示胶囊
        self._draw_panel(frame, 20, h - 52, 415, h - 18, self.colors["bg"], self.colors["border"], alpha=0.78)
        # 右下角 FPS 胶囊
        self._draw_panel(frame, w - 118, h - 52, w - 20, h - 18, self.colors["bg"], self.colors["border"], alpha=0.78)

        # PIL 中文渲染
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)

        c_pri = self._bgr_to_rgb(self.colors["primary"])
        c_sec = self._bgr_to_rgb(self.colors["secondary"])
        c_acc = self._bgr_to_rgb(self.colors["accent"])
        c_warn = self._bgr_to_rgb(self.colors["warning"])
        c_info = self._bgr_to_rgb(self.colors["info"])
        c_muted = self._bgr_to_rgb(self.colors["muted"])

        draw.text((22, 16), "AmazingHand v3 — 连续无级跟随", font=self.fonts["title"], fill=c_info)
        draw.text(
            (22, 48),
            f"低通滤波 alpha = {self.alpha:.2f}    |    "
            + ("已检测到手部" if hand_detected else "请将手放入画面"),
            font=self.fonts["small"],
            fill=c_pri if hand_detected else c_muted,
        )

        if self.safety_triggered:
            status_txt, status_col = "紧急停止 (已卸力)", c_warn
        elif self.hand_controller:
            status_txt, status_col = "机械手已连接", c_pri
        else:
            status_txt, status_col = "纯视觉预览模式", c_acc
        draw.text((w - 190, 26), status_txt, font=self.fonts["badge"], fill=status_col)

        draw.text((px1 + 16, py1 + 10), "实时手指弯曲度（滤波后）", font=self.fonts["h2"], fill=c_sec)
        for idx, cfg in enumerate(FINGER_CONFIGS):
            y = py1 + 52 + idx * 38
            key = cfg["key"]
            ang = self.raw_angles[key]
            pct = int(round(self.filtered_bends[key] * 100))
            draw.text((px1 + 16, y), cfg["name"], font=self.fonts["body"], fill=c_info)
            draw.text((px1 + 78, y + 2), f"{ang:5.0f}°", font=self.fonts["small"], fill=c_muted)
            draw.text((bar_x1 + bar_w - 36, y + 18), f"{pct:3d}%", font=self.fonts["small"], fill=c_sec)

        draw.text(
            (34, h - 44),
            "[ / ] 调整滤波 alpha   |   R 解除急停   |   Q 退出",
            font=self.fonts["small"],
            fill=c_muted,
        )
        draw.text((w - 100, h - 45), f"FPS: {fps}", font=self.fonts["body"], fill=c_sec)

        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    def run(self):
        if not self.cap or not self.cap.isOpened():
            return

        fps, count, t0 = 0, 0, time.time()
        while True:
            count += 1
            now = time.time()
            if now - t0 >= 1.0:
                fps, count, t0 = count, 0, now

            ok, frame = self.cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            hands, frame = self.detector.findHands(frame, draw=True)

            hand_detected = bool(hands)
            if hand_detected:
                self.update_from_landmarks(hands[0]["lmList"])

            self.send_targets()
            self._check_safety()

            frame = self.render_hud(frame, hand_detected, fps)
            cv2.imshow("AmazingHand v3 Continuous Control", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            elif key == ord("["):
                self.alpha = max(0.05, round(self.alpha - 0.05, 2))
            elif key == ord("]"):
                self.alpha = min(1.00, round(self.alpha + 0.05, 2))
            elif key in (ord("r"), ord("R")) and self.safety_triggered:
                self.safety_triggered = False
                self.safety_error_start_time.clear()
                if self.hand_controller:
                    for sid in range(1, 9):
                        self.hand_controller.write_torque_enable(sid, 1)

        self.cleanup()

    def cleanup(self):
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        if self.hand_controller:
            try:
                for sid in range(1, 9):
                    self.hand_controller.write_torque_enable(sid, 0)
            except Exception:
                pass


if __name__ == "__main__":
    ContinuousHandController(serial_port="COM7").run()
