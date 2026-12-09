# tennistrack：单机位半场网球 tracking（离线 Python）

一部手机、240fps 慢动作、三脚架放在本方底线后面（≤1.6 m 高），离线输出：

- 每一拍的**击球时刻和出手速度**（km/h，带误差估计），发球单独标出
- **落点**坐标和**界内/出界**（本方半场置信度高；对面半场透过球网看，置信度低）
- 过网高度、每段飞行的 3D 轨迹
- 标注后的视频 `overlay.mp4`、俯视小地图 `minimap.png`、`report.json`、`track.csv`

两部手机同步、TrackNet、手机端实时都还没做（路线图第 3、4 步）。

## 安装

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt          # numpy scipy opencv-python
# 另需 ffmpeg / ffprobe（brew install ffmpeg）
```

## 用法（真实视频）

```bash
# 0) 可选但推荐：内参。用同一个 240fps 模式拍棋盘格 15–30 张不同角度，抽帧后：
python -m tennistrack intrinsics --images 'calib/*.png' --pattern 9x6 --square 0.025

# 1) 从比赛视频里取一帧，点球场关键点（s 跳过看不见的点，u 撤销，q 结束）
python -m tennistrack grab-frame match.mov --frame 0 --out frame.png
python -m tennistrack click-court frame.png --out clicks.json

# 2) 标定（没有 --intrinsics 时会同时估焦距）。检查 camera.check.png 里红线是否压在场地线上
python -m tennistrack calibrate --clicks clicks.json [--intrinsics intrinsics.json] \
       --check-image frame.png --out camera.json

# 3) 跑
python -m tennistrack run match.mov --camera camera.json --out out/
cat out/summary.txt
```

只要三脚架不动，`camera.json` 可以一直复用。调参数时加 `--reuse-detections` 跳过最慢的检测步骤。

### 更好看的输出

```bash
# 可选：用 WASB 预训练模型（GPU）检测球，替换 out/detections.json 后加 --reuse-detections 重跑
python tools/wasb_detect.py match.mov out/
# 转播风格视频：彗尾轨迹、出手速度、落点 IN/OUT、小地图、回合面板（保留原声）
python -m tennistrack broadcast match.mov --camera camera.json --report out/report.json \
    --out out/broadcast.mp4 --start-s 15 --duration-s 30 --side-names Left,Right
# 训练报告（单个 HTML，浅色/深色）：落点图、速度、回合长度、深度、明细表
python -m tennistrack dashboard out/report.json --out out/dashboard.html --side-names Left,Right
```

### 拍摄要点

- **用原始慢动作文件**（隔空投送选"所有照片数据"/Image Capture 导出原片）。如果导出的是已经放慢的 30fps 版本，加 `--time-scale 0.125`。报告里每段的 `g_free_fit` 是把重力当自由参数拟合出来的值，时间尺度错了会差几十倍，一眼能看出来。
- 快门尽量快（光线足时 1/1000 s 或更快），关防抖，锁定曝光和对焦。
- **本方底线要完整在画面里，且离画面底边留一点空间**。底线附近的落地如果出了画面，只能外推（报告里会标 `extrapolated`）。三脚架离底线 3 m 时，底线刚好在画面底边，建议 4–5 m 或稍微低头。
- 声音打开：击球声用来校正击球时刻（按声速扣除距离延迟），也能找回被身体挡住的击球。

## 原理（每一步对应的模块）

| 步骤 | 模块 | 说明 |
|---|---|---|
| 时间戳 | `timestamps.py` | ffprobe 读每帧 pts；把 timescale 量化抖动（240fps 存在 1/600 时基上会有 ±0.8 ms 抖动）吸附回采集时钟，保留真实的掉帧 |
| 标定 | `calibration.py`, `court.py` | 点击的场地关键点 + 球网顶点做 solvePnP；没有棋盘格内参时一维搜索焦距。世界坐标：原点网中心地面，+y 指向对面，+z 向上 |
| 检测 | `detection.py` | 对称帧差（短间隔 2 帧 + 长间隔 12 帧取并，远处迎面飞来的球每帧只动 <1 px，短间隔会自己抵消）∩ 黄绿色 HSV，再按面积/形状过滤。`TrackNetDetector` 是同一接口的 ONNX 适配器 |
| 2D 跟踪 | `tracking.py` | 匀加速 Kalman + 马氏距离门控 + 匈牙利匹配，多条候选轨迹并行，按长度/颜色/运动速度选球 |
| 弧段切分 | `segmentation.py` | 用 3D 弹道外推逐块生长，预测对不上就是一次击球/落地；再从**所有原始候选点**里沿弧段补回被人头、球网挡掉的球；落地后在原地附近找新弧段 |
| 3D 拟合 | `fitting.py`, `physics.py` | 重力 + 二次阻力（Cd 0.55）+ Magnus 旋转项，RK4 积分，最小化重投影误差。单目的尺度靠重力确定 |
| 事件 | `analysis.py` | 前后两段弧在落地点联合拟合（落地时刻、落点由"球心降到球半径高度"解出来，不依赖图像拐点）；击球用速度方向反转判断，击球声按距离/声速修正时刻；最后一段落地出画面时外推 |
| 输出 | `pipeline.py`, `viz.py` | `report.json`、`summary.txt`、`track.csv`、`minimap.png`、`overlay.mp4` |

## 合成数据验证

没有真实视频之前，用 `synth.py` 渲染带真值的测试片：物理仿真的回合（阻力 + 上旋/切削、落地反弹），透过半透明球网看对面、两个会动的球员、运动模糊、球的影子、传感器噪声、H.264 压缩、变帧率（随机掉帧 + 1/600 时基）、带声速延迟的击球/落地声。标定也是模拟的：在真值相机上投影可见关键点、加 1 px 点击误差、**不给焦距**重新解。

```bash
python tools/run_synth_suite.py synth/           # 渲染 3 个场景并评测（约 5 分钟）
python -m tennistrack eval-synth synth/rally.mp4 synth/out_rally
```

见 `RESULTS.md`。

## 已知局限

- 单目测速对"沿视线方向飞、又没有落地点约束"的弧段最弱：对方在远端底线的击球，速度误差可到 10% 左右（报告里的 ± 会相应变大）。本方击出的球如果在对面落地被看到，就有落点约束，误差在几个百分点内。
- 对面半场的落点是透过球网看的，误差几十厘米，只做参考。
- 球员身上有黄绿色（衣服、球拍）时可能被当成球；可以用 `MotionColorDetector(roi_mask=...)` 只看场地区域，或换 TrackNet。
- 球的旋转用一个恒定 Magnus 向量近似，没有区分落地后旋转的变化。
- 目前只在合成数据上验证过，第一批真实视频之后需要调 HSV 阈值和帧差阈值。
