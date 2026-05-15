import cv2
import time
import numpy as np
from cvzone.HandTrackingModule import HandDetector
from rustypot import Scs0009PyController


class HandGestureControlGUI:
    def __init__(self, serial_port="COM9", baudrate=1000000):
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

        # GUI颜色
        self.colors = {
            "primary": (0, 255, 0),      # 绿色
            "secondary": (255, 165, 0),  # 橙色
            "warning": (0, 0, 255),      # 红色
            "info": (255, 255, 255),     # 白色
            "bg": (40, 40, 40)           # 深灰色背景
        }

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
        for servo_id in range(1, 9):
            raw_target = middle_positions[servo_id] + offsets[servo_id]
            # 硬限位保护 ±90°
            raw_target = max(-90, min(90, raw_target))

            # 增量限幅
            prev_angle = self.last_command_angles.get(servo_id, raw_target)
            delta = raw_target - prev_angle
            if abs(delta) > self.max_delta:
                raw_target = prev_angle + (self.max_delta if delta > 0 else -self.max_delta)

            target_angles_deg[servo_id] = raw_target

        try:
            # ── 第二遍：下发指令 ──
            # 先批量设置速度（紧密发送，无 sleep）
            for servo_id in range(1, 9):
                self.hand_controller.write_goal_speed(servo_id, 4)

            # 构建 ID 列表与目标弧度列表
            ids = list(range(1, 9))
            rad_values = [np.deg2rad(target_angles_deg[i]) for i in ids]

            # 优先使用批量同步写入，失败则逐个写入
            try:
                raw_values = [self._angle_rad_to_raw(r) for r in rad_values]
                self.hand_controller.sync_write_raw_goal_position(ids, raw_values)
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

        # 达到阈值 → 确认手势，执行动作
        if self.gesture_vote_count >= self.gesture_vote_threshold:
            if new_gesture != self.current_gesture:
                self.current_gesture = new_gesture
                self.last_gesture_time = current_time

                action = self._gesture_to_action(new_gesture)
                if action:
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
    # GUI 绘制（保持不变）
    # ═══════════════════════════════════════════════════════════════

    def draw_info_panel(self, frame):
        """绘制信息面板"""
        height, width = frame.shape[:2]

        overlay = frame.copy()
        panel_height = 150

        cv2.rectangle(overlay, (0, 0), (width, panel_height), self.colors["bg"], -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

        cv2.putText(frame, "手势控制机械手系统",
                    (20, 40), cv2.FONT_HERSHEY_DUPLEX, 1.2, self.colors["primary"], 2)

        cv2.putText(frame, f"当前手势: {self.current_gesture}",
                    (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.colors["secondary"], 2)

        cv2.putText(frame, f"伸直手指: {self.finger_count}",
                    (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.colors["info"], 2)

        # 帧间投票进度
        vote_bar = "█" * self.gesture_vote_count + "░" * (self.gesture_vote_threshold - self.gesture_vote_count)
        cv2.putText(frame, f"防抖投票: [{vote_bar}] {self.gesture_vote_count}/{self.gesture_vote_threshold}",
                    (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.55, self.colors["secondary"], 1)

        # 安全状态
        if self.safety_triggered:
            cv2.putText(frame, "!! 紧急停止 !!", (width - 300, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
        else:
            status_color = self.colors["primary"] if self.hand_controller else self.colors["warning"]
            status_text = "机械手: 已连接" if self.hand_controller else "机械手: 未连接"
            cv2.putText(frame, status_text, (width - 300, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

        cv2.putText(frame, "按 'Q' 退出  按 'R' 解除安全锁",
                    (width - 350, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.55, self.colors["warning"], 1)

        return frame

    def draw_finger_status(self, frame, fingers):
        """绘制手指状态详细显示"""
        height, width = frame.shape[:2]

        panel_x = width - 250
        panel_y = 200

        cv2.rectangle(frame, (panel_x - 10, panel_y - 30), (panel_x + 230, panel_y + 180),
                      self.colors["bg"], -1)
        cv2.rectangle(frame, (panel_x - 10, panel_y - 30), (panel_x + 230, panel_y + 180),
                      self.colors["primary"], 2)

        cv2.putText(frame, "手指状态", (panel_x, panel_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.colors["primary"], 2)

        for i, finger_name in enumerate(self.finger_names):
            y_pos = panel_y + 30 + (i * 25)

            cv2.putText(frame, finger_name, (panel_x, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors["info"], 1)

            status_text = "伸直" if i < len(fingers) and fingers[i] == 1 else "弯曲"
            status_color = (
                self.colors["primary"] if i < len(fingers) and fingers[i] == 1
                else self.colors["warning"]
            )

            cv2.putText(frame, status_text, (panel_x + 100, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 1)

            icon_x = panel_x + 180
            if i < len(fingers):
                if fingers[i] == 1:
                    cv2.circle(frame, (icon_x, y_pos - 5), 8, (0, 255, 0), -1)
                else:
                    cv2.circle(frame, (icon_x, y_pos - 5), 8, (0, 0, 255), -1)

        return frame

    def draw_gesture_guide(self, frame):
        """绘制手势操作指南"""
        height, width = frame.shape[:2]

        panel_x = 20
        panel_y = height - 220

        cv2.rectangle(frame, (panel_x - 10, panel_y - 10), (panel_x + 350, panel_y + 200),
                      self.colors["bg"], -1)
        cv2.rectangle(frame, (panel_x - 10, panel_y - 10), (panel_x + 350, panel_y + 200),
                      self.colors["secondary"], 2)

        cv2.putText(frame, "手势操作指南", (panel_x, panel_y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.colors["secondary"], 2)

        gestures_info = [
            ("✊ 握拳", "机械手握拳"),
            ("🖐 张开手", "机械手张开"),
            ("☝ 食指伸直", "机械手食指指向"),
            ("✌ 胜利手势", "机械手做出V字"),
            ("👍 大拇指", "机械手点赞")
        ]

        for i, (gesture, action) in enumerate(gestures_info):
            y_pos = panel_y + 50 + (i * 30)
            cv2.putText(frame, gesture, (panel_x, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors["info"], 1)
            cv2.putText(frame, f"→ {action}", (panel_x + 120, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors["primary"], 1)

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

            if hands:
                if not hand_was_detected:
                    hand_was_detected = True

                hand = hands[0]
                lmList = hand["lmList"]

                # cvzone 内置手指状态（基于关键点几何关系）
                fingers = self.detector.fingersUp(hand)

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

                frame = self.draw_finger_status(frame, fingers)

            else:
                if hand_was_detected:
                    hand_was_detected = False
                self.current_gesture = "等待检测"
                self.finger_count = 0
                # 手部丢失时重置投票
                self.gesture_vote_count = 0
                self.last_voted_gesture = None

            # 安全闭环检查（时间戳节流，不阻塞）
            self._check_safety()

            # GUI 叠加层
            frame = self.draw_info_panel(frame)
            frame = self.draw_gesture_guide(frame)

            # FPS 显示
            cv2.putText(frame, f"FPS: {fps}",
                        (self.camera_width - 100, self.camera_height - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors["secondary"], 2)

            # 图像显示
            cv2.imshow("手势控制机械手系统 v2", frame)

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
                self.move_to_position("open")
                self.current_gesture = "张开手(手动)"
            elif key == ord('f') or key == ord('F'):
                self.move_to_position("fist")
                self.current_gesture = "握拳(手动)"
            elif key == ord('v') or key == ord('V'):
                self.move_to_position("victory")
                self.current_gesture = "胜利手势(手动)"
            elif key == ord('p') or key == ord('P'):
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
        controller = HandGestureControlGUI(serial_port="COM9")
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
