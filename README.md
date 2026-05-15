# Amazing Hand — 手势控制仿生机械手

基于 **Python + MediaPipe + Feetech SCS 总线舵机** 的实时手势识别与仿生机械手控制系统。通过摄像头捕捉手部 21 个关键点，将手势映射为 5 指 8 关节舵机的同步运动指令。

---

## 硬件架构

```
 USB 摄像头 ──► Python/PC (MediaPipe 推理)
                      │
                      ▼  USB-TTL 串口 (1 Mbps)
               SCS0009 总线舵机 ×8
               ├─ 食指: ID 1, 2
               ├─ 中指: ID 3, 4
               ├─ 无名指: ID 5, 6
               └─ 大拇指: ID 7, 8
```

| 组件 | 规格 |
|------|------|
| 舵机 | Feetech SCS0009 串行总线舵机 |
| 通讯 | 半双工 TTL UART，波特率 1,000,000 bps |
| 检测模型 | Google MediaPipe Hand Landmark (21 点) |
| 推理封装 | cvzone HandTrackingModule |

---

## 软件架构

```
┌─────────────────────────────────────────────────────┐
│                    主循环 (~30 FPS)                   │
│                                                      │
│  Camera.read() ──► MediaPipe 推理 ──► 手势分类        │
│       │                                    │          │
│       │                          ┌─────────▼────────┐│
│       │                          │ 帧间一致性投票 ×3  ││
│       │                          └─────────┬────────┘│
│       │                                    │          │
│       │                          ┌─────────▼────────┐│
│       │                          │ 增量限幅 (±5°/帧) ││
│       │                          └─────────┬────────┘│
│       │                                    │          │
│       │                          ┌─────────▼────────┐│
│       │                          │ sync_write 批量   ││
│       │                          │ 8路舵机同步下发    ││
│       │                          └─────────┬────────┘│
│       │                                    │          │
│       │                          ┌─────────▼────────┐│
│  GUI 渲染 ◄─── 安全闭环检查 ◄────│ read_present_pos   ││
│       │                          │ 偏差 >30°→紧急停机 ││
│       └──────────────────────────┴───────────────────┘│
└─────────────────────────────────────────────────────┘
```

---

## 🔧 核心技术优化 (v2)

以下为本项目在原始 Demo 基础上的 5 项关键工程改进：

### 1. 非阻塞主循环

> **问题：** 原始代码在动作执行时使用 `time.sleep(1)` 阻塞主循环，导致摄像头帧堆积、手势响应断续。
>
> **改进：** 所有延时判断改用 `time.time()` 时间戳差值实现。主循环的每一帧仅做一轮"检测→判断→下发→绘制"，不等待舵机动作完成即返回。手势冷却、安全巡检均基于时间戳节流，零阻塞。

**关键代码：** `process_gesture()` 中的冷却判断、`_check_safety()` 中 0.2s 节流、`run()` 主循环完全不含 `time.sleep()`。

### 2. 帧间一致性防抖

> **问题：** MediaPipe 输出的关键点存在帧间抖动，单帧误判会直接传递给机械手，造成手指抽搐。
>
> **改进：** 引入**连续帧投票机制**。同一手势需连续被识别 `gesture_vote_threshold`（默认 3）帧才会触发动作。中间任何一帧出现不同分类则计数器重置。手部从画面消失时投票立即清零。

```
帧 N:   握拳 → vote=1
帧 N+1: 握拳 → vote=2
帧 N+2: 握拳 → vote=3 → ✅ 触发握拳动作
帧 N+3: 张开手 → vote=1（重置）
```

**关键代码：** `process_gesture()` 中的 `gesture_vote_count` 累加/重置逻辑。

### 3. 增量式限幅平滑

> **问题：** 手势切换时目标角度瞬间跳变（如 0°→60°），舵机以最大速度追赶，产生机械冲击和齿轮磨损。
>
> **改进：** 每帧角度变化量被钳制在 `max_delta`（默认 5°）以内。从张开手到握拳约需 12 帧（~400ms）平滑过渡，避免位置突变。

```
目标: 0° → 60°
帧 1:  +5° → 5°
帧 2:  +5° → 10°
...
帧 12: +5° → 60°（到达）
```

**关键代码：** `move_to_position()` 第一遍循环中的 `delta` 计算与截断；`calculate_finger_angles()` 同步实现。

### 4. 同步批量串口写入

> **问题：** 原代码逐个伺服发送指令（`write_goal_position` × 8），每个舵机之间还有 `sleep(0.0002)` 和 `sleep(0.005)` 间隔，导致五根手指运动不同步。
>
> **改进：** 优先使用 `sync_write_raw_goal_position()` 将 8 个舵机的目标位置打包为一条广播帧一次发送。若底层库不支持则自动退化为紧密连续的单点写入（无 sleep）。同时预先批量下发速度指令，减少协议开销。

**关键代码：** `move_to_position()` 中的 `sync_write_raw_goal_position` 调用与 fallback 逻辑；`_angle_rad_to_raw()` 弧度→SCS 原始值转换。

### 5. 偏差安全闭环

> **问题：** 原代码完全开环控制——只写目标位置，不回读实际位置。舵机堵转、卡死、掉线等情况完全无感知。
>
> **改进：** 每 0.2s 轮询 8 路舵机当前位置（`read_present_position`），与最后一次下发的目标角度做差。若任一舵机偏差超过 30° 且持续超过 1.0 秒，触发**紧急停机**：释放全部舵机扭矩、终端报警、GUI 红色警告。按 `R` 键手动解除安全锁。

**关键代码：** `_check_safety()` 周期性偏差检测；`_emergency_stop()` 扭矩释放；`run()` 中的 `R` 键解除逻辑。

---

## 文件说明

| 文件 | 说明 |
|------|------|
| `main (1).py` | **主程序 (v2)** — 带完整 GUI 面板的手势控制器，含全部 5 项优化 |
| `test.py` | **简化版控制器 (v2)** — 无 GUI 面板的轻量版，同样含全部 5 项优化 |
| `AmazingHand_Demo.py` | 原始右手动作编排 Demo（单线程阻塞版，含开合/胜利/剪刀等预设动作） |
| `AmazingHand_Demo_Both.py` | 原始双手动作编排 Demo（支持左右手独立控制） |
| `AmazingHand_FingerTest.py` | 单指舵机开合测试工具（用于标定关节极限角度） |
| `AmazingHand_Hand_FingerMiddlePos.py` | 舵机物理中位标定工具 |
| `sole finger.py` | 最简舵机控制示例 |
| `pyproject.toml` | Python 项目配置 |

---

## 快速开始

### 环境要求

- Python 3.9 ~ 3.12
- Windows / macOS / Linux
- USB 摄像头
- Feetech SCS0009 舵机 + USB-TTL 转换器

### 安装依赖

```bash
pip install opencv-python cvzone numpy
pip install rustypot  # Feetech SCS 舵机 Python 驱动（需从厂商获取 .whl）
```

### 连接硬件

1. 将 SCS0009 舵机按 ID 1~8 连接到 TTL 总线
2. USB-TTL 转换器插入 PC，确认串口号（默认 `COM9`）
3. 使用 Feetech Debug Tool 确认所有舵机 ID 已正确配置

### 运行

```bash
# 完整 GUI 版本
python "main (1).py"

# 简化版本  
python test.py
```

**操作键：**

| 按键 | 功能 |
|------|------|
| `Q` | 退出程序 |
| `R` | 解除安全锁（紧急停机后重新启用舵机） |
| `O` | 手动张开手 |
| `F` | 手动握拳 |
| `V` | 手动胜利手势 |
| `P` | 手动食指指向 |

### 可调参数

在 `__init__` 顶部修改以适配不同硬件：

```python
self.max_delta = 5                # 每帧最大角度变化(度) — 越大越快，越小越平滑
self.gesture_vote_threshold = 3   # 防抖确认帧数 — 越大越稳定，越小越灵敏
self.gesture_cooldown = 0.5       # 手势切换冷却(秒)
self.safety_angle_threshold = 30  # 安全偏差阈值(度)
self.safety_time_threshold = 1.0  # 安全偏差容忍时间(秒)
self.serial_port = "COM9"         # 串口号
self.baudrate = 1000000           # 波特率
```

---

## 参考

- [Feetech SCS 舵机串行总线教程](https://www.robot-maker.com/forum/tutorials/article/168-brancher-et-controler-le-servomoteur-feetech-sts3032-360/)
- [Feetech Debug Tool (ID 配置)](https://github.com/Robot-Maker-SAS/FeetechServo/tree/main/feetech%20debug%20tool%20master/FD1.9.8.2)
