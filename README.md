# AmazingHand — 视觉手势控制仿生机械手（v1 → v3）

基于开源 **Pollen Robotics AmazingHand（4 指 8 自由度）** 硬件平台开发的 PC 端视觉控制与实机联调工程，涵盖 **离散手势控制（v1/v2）** 到 **连续手指弯曲无级跟随（v3）** 的完整演进。

![AmazingHand v3 连续无级跟随演示](demo_v3.gif)

---

## 项目亮点

* **v3 连续无级跟随（`continuous_hand.py`）**
  * 利用 MediaPipe 21 点关键点构造相邻关节向量，通过**向量点积**实时计算 4 根手指的平面弯曲角（几何不变量，不受旋转/距离影响）。
  * 将关节夹角线性归一化为弯曲度 `t ∈ [0, 1]`，并复用标定偏置线性插值（Lerp）映射至 8 路舵机目标角。
  * 引入**死区（4%）+ 一阶低通滤波（EMA）**抑制暗光与关键点抖动，支持运行中通过 **`[` / `]`** 键实时调节滤波系数 `alpha`。
  * 内置 **Pillow 单次转换中文 HUD**，实时显示各指弯曲角度、百分比进度条、连接/急停状态与 FPS。
* **v2 工程化离散手势控制（`main (1).py` / `test.py`）**
  * **非阻塞主循环**：以时间戳节流替代 `time.sleep()`，避免视觉帧堆积与画面卡顿。
  * **防抖与状态机解耦**：连续 3 帧投票防误触；引入 `target_action / target_gesture` 状态机，将“手势切换事件”与“逐帧步进控制”解耦。
  * **运动保护**：`±90°` 硬限位 + `±5°/帧` 增量限幅，到位自动跳过串口写入，减少机械冲击与总线占用。
  * **总线同步与安全闭环**：基于 1 Mbps 半双工 TTL 总线调用 `rustypot` 原生 `sync_write_goal_position` 单帧下发 8 路弧度指令；每 `0.2s` 节流回读位置反馈，偏差 `>30°` 持续 `1s` 自动触发急停卸力，支持按 `R` 键手动复位。

---

## 版本演进

| 版本 | 入口脚本 | 控制方式 | 核心特性 |
|---|---|---|---|
| **Official Basic** | `AmazingHand_Demo.py` | 固定动作序列 | 验证 8 路舵机接线与中位标定 |
| **v1** | （历史版本） | 离散手势查表 | 基础 OpenCV + MediaPipe 手势识别，含 `time.sleep()` 阻塞 |
| **v2** | `main (1).py` / `test.py` | 离散手势查表 | 非阻塞主循环、3 帧投票、增量限幅、状态机解耦、`Sync Write`、急停闭环、中文 HUD |
| **v3** | `continuous_hand.py` | **连续弯曲无级跟随** | **向量点积关节角、线性插值映射、EMA 一阶低通滤波、在线调参 `[ / ]`、实时中文 HUD** |

---

## 系统架构

### 硬件连接（右手 4 指 8 自由度）

```text
USB 摄像头 ──► PC (Python / OpenCV / MediaPipe)
                    │
                    ▼  USB-TTL 半双工串口 (1,000,000 bps)
             Feetech SCS0009 总线舵机 × 8
             ├─ 食指 (Finger 1): ID 1 (右), ID 2 (左)
             ├─ 中指 (Finger 2): ID 3 (右), ID 4 (左)
             ├─ 无名指 (Finger 3): ID 5 (右), ID 6 (左)
             └─ 大拇指 (Finger 4): ID 7 (右), ID 8 (左)
```

> 8 颗舵机需使用**外接 5V 电源**供电，避免仅靠 USB 供电导致压降复位或通信超时。

### v3 控制链路

```text
Camera.read() → MediaPipe 21 点 → 向量点积算夹角 → 归一化 [0, 1]
                                                        │
GUI 渲染 (Pillow 中文 HUD) ◄── 0.2s 位置回读急停 ◄── Sync Write (8路) ◄── ±90°限位 / ±5°限幅 ◄── EMA 低通滤波
```

---

## 实机联调与踩坑记录

以下问题均在实机联调中发现并修复：

1. **SCS0009 分辨率换算越界**
   * 原先手写的 `_angle_rad_to_raw` 误按 STS 系列（`0–4095`，中点 `2048`）换算，而 SCS0009 实际为 `0–1023`（上限 `1003`）。
   * **修复**：改用 `rustypot` 原生弧度批量接口 `sync_write_goal_position(ids, rad_values)`，由库层统一完成协议换算。
2. **增量限幅与状态机耦合导致动作只走一步**
   * 原逻辑仅在手势切换当帧调用一次移动函数，在 `max_delta = 5°/帧` 限制下会停滞在半路。
   * **修复**：拆分为“事件更新目标状态”与“主循环每帧持续逼近”，全部舵机到位后自动停发，避免无效占用总线。
3. **镜像翻转下大拇指判据反向**
   * `cvzone.fingersUp()` 仅比较拇指指尖与指节的 X 坐标，画面水平翻转后左右手标签反转导致识别反向。
   * **修复**：v2 中改用指尖 `4` / 指节 `3` 到小指根部 `17` 的欧氏距离比值；v3 中统一升级为**向量点积关节夹角**，旋转与镜像无关。
4. **OpenCV 原生绘制中文显示 `???`**
   * `cv2.putText()` 仅支持 ASCII 字符。
   * **修复**：改用 Pillow 加载系统微软雅黑字体，每帧仅做一次 BGR ↔ RGB 转换完成全部 HUD 文本渲染。
5. **`test.py` 字典漏配 `"point"`**
   * `recognize_gesture()` 返回 `"point"` 但 `gesture_angles` 缺失对应键值，触发兜底回到 `"open"`。已补齐映射。

---

## 快速开始

### 1. 安装依赖（推荐 Python 3.12 虚拟环境）

```powershell
python -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install rustypot "numpy<2.1" "opencv-python<4.13" "cvzone==1.6.1" "mediapipe==0.10.21"
```

### 2. 配置串口并运行

先在舵机调试软件（FD）中确认 `COM` 号并**关闭串口占用**，修改脚本中的 `serial_port`（当前为 `"COM7"`）：

```powershell
# v3 连续无级跟随（推荐，未接机械手时自动进入纯视觉预览模式）
.\.venv312\Scripts\python.exe continuous_hand.py

# v2 离散手势控制（带中文 HUD）
.\.venv312\Scripts\python.exe "main (1).py"

# 硬件基础测试（单指 / 整手）
.\.venv312\Scripts\python.exe AmazingHand_FingerTest.py
.\.venv312\Scripts\python.exe AmazingHand_Demo.py
```

### 3. 快捷键说明

| 按键 | `continuous_hand.py` (v3) | `main (1).py` (v2) |
|---|---|---|
| `[` / `]` | 降低 / 提高滤波系数 `alpha`（`0.05 ~ 1.00`） | — |
| `O` / `F` / `V` / `P` | — | 手动触发 张开 / 握拳 / 胜利 / 指点 |
| `R` | 解除急停安全锁并恢复扭矩 | 解除急停安全锁并恢复扭矩 |
| `Q` | 安全退出并释放舵机扭矩 | 安全退出并释放舵机扭矩 |

---

## 文件说明

```text
.
├── continuous_hand.py                 # v3 连续手指弯曲无级跟随主程序
├── main (1).py                        # v2 离散手势控制主程序（含中文 HUD）
├── test.py                            # v2 简化版离散手势控制器
├── AmazingHand_Demo.py                # 官方基础动作演示
├── AmazingHand_FingerTest.py          # 单指测试脚本
├── AmazingHand_Hand_FingerMiddlePos.py# 中位标定脚本
├── demo_v3.gif                        # v3 实机演示动图
└── README.md
```

---

## 方案边界与致谢

* **硬件与底层库致谢**：机械结构与基础示例来自 [Pollen Robotics — AmazingHand](https://github.com/pollen-robotics/AmazingHand)（Apache 2.0 / CC BY 4.0），舵机通信基于 `rustypot`，手部关键点检测基于 Google MediaPipe / `cvzone`。
* **方案定位**：本仓库聚焦于**轻量 PC 端实时控制与工程可靠性迭代**（屈伸无级跟随 + 限幅平滑 + 安全闭环）；若需连续 3D 指尖空间追踪与物理逆运动学求解，请参考上游仓库的 `Demo/`（`dora-rs + MuJoCo + Mink QP + Rust`）。
