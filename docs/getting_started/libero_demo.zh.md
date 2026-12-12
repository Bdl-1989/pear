# 单机运行 PEAR 的 LIBERO 仿真

本指南使用 vLLM 运行 Qwen3.8-27B-PEAR，使用 MuJoCo 显示 LIBERO 仿真。模型每轮收到场景和腕部相机的图像，
选出一个动作，再由仿真执行。浏览器页面可以查看每一轮的输入、输出和执行结果。

## 1. 准备环境

在有 Linux 桌面和 NVIDIA GPU 的机器上运行。模型推理使用 GPU，LIBERO 的相机通过 Mesa 在 CPU 上渲染。
基础版 27B 已在 RTX PRO 5000 72 GB 上运行；单个 BF16 模型约占 52 GiB 磁盘，还需要为 Python 环境和缓存留出空间。

```bash
cd /home/teleop-rw8/source/pear
export WORK_DIR=/home/teleop-rw8/Projects/pear-work
mkdir -p -m 700 "$WORK_DIR"

nvidia-smi
df -h "$WORK_DIR"
```

把上面的两个路径换成你的仓库和工作目录。vLLM 环境使用 CUDA 13，需要兼容的 NVIDIA 驱动。
基础工具和安装环境的网络要求参见 [PEAR 安装说明](installation.md#requirements)。

## 2. 安装依赖

已有 `$WORK_DIR/envs/libero`、`$WORK_DIR/envs/mesa` 和 `$WORK_DIR/envs/server` 的工作目录可以跳过这一步。

```bash
bash scripts/install.sh libero
bash scripts/install.sh server
```

`libero` 安装 LIBERO、MuJoCo 和 Mesa，并渲染初始相机画面来检查安装。
`server` 安装 vLLM、PyTorch 和对应的 CUDA 依赖。这个单机演示只需要这两个安装目标。

## 3. 下载模型

下载 PEAR 后训练权重。如果文件已下载到下面的目录，可以直接启动。

```bash
HF_HUB_OFFLINE=0 "$WORK_DIR/envs/server/bin/hf" download \
  mit-han-lab/Qwen3.8-27B-PEAR \
  --local-dir "$WORK_DIR/models/Qwen3.8-27B-PEAR"
```

如果本机使用 Clash 的 HTTP 代理 `127.0.0.1:7897`，而当前 shell 中的 `socks://` 代理导致下载报错，
可用下面的命令仅为这次下载设置代理。

```bash
(
  unset ALL_PROXY all_proxy NO_PROXY no_proxy
  export HTTP_PROXY=http://127.0.0.1:7897
  export HTTPS_PROXY="$HTTP_PROXY"
  export http_proxy="$HTTP_PROXY" https_proxy="$HTTPS_PROXY"

  HF_HUB_OFFLINE=0 "$WORK_DIR/envs/server/bin/hf" download \
    mit-han-lab/Qwen3.8-27B-PEAR \
    --local-dir "$WORK_DIR/models/Qwen3.8-27B-PEAR"
)
```

如需下载基础版用于对比，运行 `bash scripts/download_model.sh`。模型会保存到 `$WORK_DIR/models/Qwen3.8-27B`。

## 4. 启动模型服务

在仓库根目录打开第一个终端，启动后训练模型。

```bash
export WORK_DIR=/home/teleop-rw8/Projects/pear-work
./server.sh pear
```

`./server.sh base` 启动基础版，也是省略参数时的默认选项。
`./server.sh /path/to/checkpoint` 可加载其他本地模型目录。
切换时在第一个终端按 `Ctrl+C` 停止当前服务，再用新参数启动。启动日志中的 `Serving checkpoint` 会打印所加载的目录。

首启加载权重和预热可能需要几分钟。可在另一个终端检查服务是否就绪。

```bash
curl --noproxy 127.0.0.1 -fsS http://127.0.0.1:18080/v1/models
```

接口中的模型 ID 为 `qwen3_8_27b`，可通过返回的 `root` 字段确认当前权重目录。
服务默认提供 32,768 token 的上下文，可用 `PEAR_MAX_MODEL_LEN` 调整。修改该值后需要重启服务。

## 5. 启动 MuJoCo 和逐步检查页面

在本机图形桌面的第二个终端，从仓库根目录运行。

```bash
export WORK_DIR=/home/teleop-rw8/Projects/pear-work
./viewer.sh
```

MuJoCo 会打开仿真窗口。默认运行 LIBERO Spatial 的任务 0，让机械臂把黑碗放到盘子上。
模型使用 PEAR 的连续动作格式，每轮可以同时指定平移、旋转和夹爪动作。平移单位为厘米，旋转单位为弧度。
夹爪的 `width` 为正时张开，为负时闭合，为零时保持当前位置指令。
在同一台机器上的浏览器打开 [LIBERO episode trace](http://127.0.0.1:8765/)，选择一轮即可查看：

- 模型输入，包括提示词、机械臂状态、历史动作，以及场景和腕部相机画面。
- 模型原始响应和所选动作，以及动作执行后的相机画面。
- 仿真结果，包括底层控制步数、执行后的位姿、奖励和任务是否成功。

可以用环境变量选择任务编号、模型动作上限和网页端口。

```bash
PEAR_LIBERO_TASK_ID=0 PEAR_LIBERO_TURNS=30 PEAR_TRACE_PORT=8765 ./viewer.sh
```

默认每次最多运行 30 个模型动作，关闭思考，每个动作最多生成 512 token。
只要上下文放得下，模型还会收到最近 4 轮的相机画面和回复。可以用 `PEAR_HISTORY_TURNS` 调整历史轮数，
用 `PEAR_MAX_ACTION_TOKENS` 调整每步输出上限。需要开启思考时，可以选择档位：

```bash
PEAR_REASONING_EFFORT=medium ./viewer.sh
```

思考档位为 `xhigh`、`medium`、`low`、`off`，各档默认输出上限依次为 8,192、4,096、2,048、512 token。
LIBERO Spatial 的 220 个底层仿真步预算独立于模型动作上限。
`Outcome: reached` 表示单个动作到达目标位姿，任务结果由 LIBERO 判定。
任务结束后，保留 MuJoCo 窗口即可继续浏览本次记录。关闭窗口会停止调试页面。
