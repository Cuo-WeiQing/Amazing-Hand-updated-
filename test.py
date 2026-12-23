import cv2
import time
import numpy as np
from cvzone.HandTrackingModule import HandDetector
from rustypot import Scs0009PyController


class SimpleHandGestureController:
    def __init__(self, serial_port="com7", baudrate=1000000):
        """
        简化版手势控制器 v2 — 含非阻塞/防抖/限幅/同步写入/安全闭环
        """
        print("正在初始化简化版手势控制器 v2...")
        self.target_gesture = None
        # ── 机械手控制器 ──
        try:
            self.hand_controller = Scs0009PyController(
                serial_port=serial_port,
                baudrate=baudrate,
                timeout=0.5,
            )
            print(f"✅ 机械手控制器初始化成功 (端口: {serial_port})")
        except Exception as e:
            print(f"❌ 机械手控制器初始化失败: {e}")
            raise

        # ── 手部检测器 ──
        try:
            self.detector = HandDetector(
                detectionCon=0.7,
                maxHands=1,
                minTrackCon=0.5
            )
            print("✅ 手部检测器初始化成功")
        except Exception as e:
            print(f"❌ 手部检测器初始化失败: {e}")
            raise

        # ── 动作状态（非阻塞） ──
        self.target_gesture = None
        self.last_gesture = None
        self.gesture_cooldown = 0.5              # 手势冷却时间(秒)
        self.last_gesture_time = time.time()
        self.action_pending = False               # 是否有动作正在执行
        self.action_start_time = 0                # 动作开始时间戳
        self.action_duration = 0.5                # 动作预计耗时(秒)，用于非阻塞等待

        # ── 改进1: 运动平滑（增量式限幅） ──
        self.last_command_angles = {}
        self.max_delta = 5  # 度/帧

        # ── 改进2: 手势防抖（帧间一致性投票） ──
        self.gesture_vote_count = 0
        self.gesture_vote_threshold = 3
        self.last_voted_gesture = None

        # ── 改进3: 安全闭环 ──
        self.safety_error_start_time = {}
        self.safety_angle_threshold = 30
        self.safety_time_threshold = 1.0
        self.safety_triggered = False
        self.last_safety_check_time = 0
        self.safety_check_interval = 0.2

        # 启用所有手指舵机
        self._enable_all_fingers()

    # ═══════════════════════════════════════════════════════════════
    # 初始化
    # ═══════════════════════════════════════════════════════════════

    def _enable_all_fingers(self):
        """启用所有手指舵机"""
        print("启用所有手指舵机...")
        try:
            for servo_id in range(1, 9):
                self.hand_controller.write_torque_enable(servo_id, 1)
            time.sleep(0.5)
            print("✅ 所有舵机已启用")

            # 读取当前位置初始化 last_command_angles
            for servo_id in range(1, 9):
                try:
                    pos_rad = self.hand_controller.read_present_position(servo_id)
                    self.last_command_angles[servo_id] = np.rad2deg(pos_rad)
                except Exception:
                    self.last_command_angles[servo_id] = 0.0

        except Exception as e:
            print(f"⚠️ 启用舵机时出错: {e}")

    # ═══════════════════════════════════════════════════════════════
    # 改进4: 串口批量同步写入
    # ═══════════════════════════════════════════════════════════════

    @staticmethod
    def _angle_rad_to_raw(angle_rad):
        """弧度 → SCS 原始值 (0–4095 对应 0–360°)"""
        raw = int(2048 + angle_rad * 4096 / (2 * np.pi))
        return max(0, min(4095, raw))

    def calculate_finger_angles(self, gesture_name):
        """根据手势计算手指目标角度（含增量限幅）"""
        middle_positions = {
            1: 3,  2: 0,
            3: -5, 4: -8,
            5: -2, 6: 5,
            7: -12, 8: 0
        }

        gesture_angles = {
            "open":    {1: -30, 2: 30,  3: -30, 4: 30,  5: -30, 6: 30,  7: -30, 8: 30},
            "fist":    {1: 60,  2: -60, 3: 60,  4: -60, 5: 60,  6: -60, 7: 60,  8: -60},
            "victory": {1: -30, 2: 30,  3: -30, 4: 30,  5: 60,  6: -60, 7: 60,  8: -60},
            "like":    {1: 60,  2: -60, 3: 60,  4: -60, 5: 60,  6: -60, 7: -30, 8: 30},
            "ok":      {1: 15,  2: 30,  3: 60,  4: -60, 5: 60,  6: -60, 7: 0,   8: -45},
            "scissors":{1: -30, 2: 30,  3: -30, 4: 30,  5: 60,  6: -60, 7: 60,  8: -60},
            "point":   {1: -20, 2: 40,  3: 60,  4: -60, 5: 60,  6: -60, 7: 60,  8: -60},
        }

        if gesture_name not in gesture_angles:
            gesture_name = "open"

        offsets = gesture_angles[gesture_name]
        angles = {}

        for servo_id in range(1, 9):
            raw_target = middle_positions[servo_id] + offsets[servo_id]
            raw_target = max(-90, min(90, raw_target))

            # ── 增量限幅 ──
            prev_angle = self.last_command_angles.get(servo_id, raw_target)
            delta = raw_target - prev_angle
            if abs(delta) > self.max_delta:
                raw_target = prev_angle + (self.max_delta if delta > 0 else -self.max_delta)

            angles[servo_id] = raw_target

        return angles

    def move_hand_to_gesture(self, gesture_name):
        """
        移动机械手到指定手势（非阻塞版本）。

        原代码: time.sleep(1) 阻塞主循环
        改进后:
        - 角度增量限幅保护
        - 批量同步写入，减少手指间延迟
        - 不等待动作完成即返回（move_to_position 同理）
        """
        current_time = time.time()


        if self.safety_triggered:
            print("⚠️ 安全锁已触发，忽略移动指令")
            return

        
        
        # 计算限幅后的目标角度
        angles = self.calculate_finger_angles(gesture_name)
        if all(abs(angles[i] - self.last_command_angles.get(i, 0)) < 0.1 for i in range(1, 9)):
            return
        
        try:
            # 批量设置速度
            for servo_id in range(1, 9):
                self.hand_controller.write_goal_speed(servo_id, 4)

            # 批量同步写入位置
            ids = list(range(1, 9))
            rad_values = [np.deg2rad(angles[i]) for i in ids]

            try:
                self.hand_controller.sync_write_goal_position(ids, rad_values)
            except (AttributeError, Exception):
                for servo_id in range(1, 9):
                    self.hand_controller.write_goal_position(
                        servo_id, rad_values[servo_id - 1]
                    )

            # 记录最终下发的角度
            for servo_id in range(1, 9):
                self.last_command_angles[servo_id] = angles[servo_id]

        except Exception as e:
            print(f"移动机械手时出错: {e}")

    # ═══════════════════════════════════════════════════════════════
    # 手势识别
    # ═══════════════════════════════════════════════════════════════

    @staticmethod
    def count_fingers(lmList):
        """基于关键点几何关系计算伸直的手指"""
        if not lmList or len(lmList) < 21:
            return [0, 0, 0, 0, 0]

        tipIds = [4, 8, 12, 16, 20]
        fingers = []

        # 拇指：基于 x 坐标（水平方向判断）
        tip = np.array(lmList[4][:2], dtype=np.float32)
        ip = np.array(lmList[3][:2], dtype=np.float32)
        pinky_mcp = np.array(lmList[17][:2], dtype=np.float32)
        dist_tip = np.linalg.norm(tip - pinky_mcp)
        dist_ip = np.linalg.norm(ip - pinky_mcp)
        fingers.append(1 if dist_tip > dist_ip * 1.12 else 0)
        # 其余四指：基于 y 坐标（垂直方向判断）
        for id in range(1, 5):
            if lmList[tipIds[id]][1] < lmList[tipIds[id] - 2][1]:
                fingers.append(1)
            else:
                fingers.append(0)

        return fingers

    @staticmethod
    def recognize_gesture(fingers):
        """根据手指状态返回手势名称（纯函数）"""
        total_fingers = sum(fingers)

        if total_fingers == 0:
            return "fist"
        elif total_fingers == 1:
            if fingers[1] == 1:
                return "point"
            elif fingers[0] == 1:
                return "like"
        elif total_fingers == 2:
            if fingers[1] == 1 and fingers[2] == 1:
                return "victory"
            elif fingers[0] == 1 and fingers[1] == 1:
                return "scissors"
        elif total_fingers == 3:
            if fingers[0] == 0 and fingers[1] == 0:
                return "three"
        elif total_fingers == 4:
            return "four"
        elif total_fingers == 5:
            return "open"

        return "unknown"

    # ═══════════════════════════════════════════════════════════════
    # 改进5: 安全闭环
    # ═══════════════════════════════════════════════════════════════

    def _check_safety(self):
        """
        安全闭环检查（周期性调用，时间戳节流）。

        若 |目标角度 − 实际角度| > 30° 且持续超过 1 秒 → 紧急停机
        """
        if self.target_gesture is not None:
             self.move_hand_to_gesture(self.target_gesture)
        if self.hand_controller is None or self.safety_triggered:
            return
        
        current_time = time.time()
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
                    self.safety_error_start_time.pop(servo_id, None)

            except Exception:
                pass

    def _emergency_stop(self):
        """紧急停止：释放所有舵机扭矩"""
        if self.safety_triggered:
            return
        self.safety_triggered = True
        print("🛑 [紧急停止] 偏差超限，释放所有舵机扭矩！")
        try:
            for servo_id in range(1, 9):
                self.hand_controller.write_torque_enable(servo_id, 0)
            print("✅ 所有舵机扭矩已释放")
        except Exception as e:
            print(f"紧急停止异常: {e}")

    # ═══════════════════════════════════════════════════════════════
    # 改进1: 主循环 — 完全非阻塞
    # ═══════════════════════════════════════════════════════════════

    def run(self):
        """运行手势识别（主循环不含任何 time.sleep）"""
        print("\n" + "=" * 50)
        print("手势识别控制程序 v2")
        print("=" * 50)
        print("支持的手势:")
        print("  - 握拳 (0根手指伸直)")
        print("  - 点赞 (拇指伸直)")
        print("  - 食指指向 (食指伸直)")
        print("  - 胜利手势 (食指+中指伸直)")
        print("  - 剪刀手 (拇指+食指伸直)")
        print("  - 张开手 (5根手指伸直)")
        print("按 'q' 退出 | 按 'r' 解除安全锁")
        print("=" * 50)

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ 无法打开摄像头")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        print("✅ 摄像头已打开，开始手势识别...")

        hand_was_detected = False

        # ── 主循环（全程无 time.sleep） ──
        while True:
            success, img = cap.read()
            if not success:
                print("无法读取摄像头帧")
                break

            img = cv2.flip(img, 1)

            # MediaPipe 手部检测
            hands, img = self.detector.findHands(img, draw=True, flipType=False)

            gesture_name = "unknown"

            if hands:
                if not hand_was_detected:
                    hand_was_detected = True

                hand = hands[0]
                lmList = hand["lmList"]

                # 手指状态
                fingers = self.count_fingers(lmList)
                total_fingers = sum(fingers)

                # 手势分类
                gesture_name = self.recognize_gesture(fingers)

                # ── 帧间一致性投票 ──
                if gesture_name == self.last_voted_gesture:
                    self.gesture_vote_count += 1
                else:
                    self.gesture_vote_count = 1
                    self.last_voted_gesture = gesture_name

                # 投票通过 → 触发动作（非阻塞）
                if self.gesture_vote_count >= self.gesture_vote_threshold:
                
                    if gesture_name != self.last_gesture:
                        self.last_gesture = gesture_name       
                        self.target_gesture = gesture_name     


                
                print(f"执行手势: {gesture_name}")

                # HUD 信息
                vote_bar = "█" * self.gesture_vote_count + "░" * (self.gesture_vote_threshold - self.gesture_vote_count)
                cv2.putText(img, f'Gesture: {gesture_name}', (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(img, f'Fingers: {total_fingers}', (10, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(img, f'Vote: [{vote_bar}]', (10, 140),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 2)
                cv2.putText(img, 'Press Q to quit', (10, img.shape[0] - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            else:
                if hand_was_detected:
                    hand_was_detected = False
                self.gesture_vote_count = 0
                self.last_voted_gesture = None
                cv2.putText(img, 'No hand detected', (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            if self.target_gesture and not self.safety_triggered:
                self.move_hand_to_gesture(self.target_gesture)
            # 安全闭环检查
            self._check_safety()

            # 安全状态显示
            if self.safety_triggered:
                cv2.putText(img, '!! EMERGENCY STOP !!', (10, 170),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)

            cv2.imshow("Hand Gesture Control v2", img)

            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                print("\n用户请求退出程序")
                break
            elif key == ord('r'):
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

        # 清理
        cap.release()
        cv2.destroyAllWindows()

        self.move_hand_to_gesture("open")
        time.sleep(1)

        try:
            for servo_id in range(1, 9):
                self.hand_controller.write_torque_enable(servo_id, 0)
            print("✅ 所有舵机已禁用")
        except Exception:
            pass

        print("程序已安全退出")


def check_dependencies():
    """检查依赖"""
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
    print("手势控制机械手程序 v2")
    print("=" * 50)

    if not check_dependencies():
        return

    try:
        controller = SimpleHandGestureController(serial_port="com7")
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
