# GLADE 用户手册

版本 V0.9.0

1. [支持的系统与环境要求](#1-支持的系统与环境要求)
2. [安装、更新与卸载](#2-安装更新与卸载)
3. [使用方法](#3-使用方法)
4. [InputFile 语法格式](#4-inputfile语法格式)

---

## 1 支持的系统与环境要求

### 1.1 操作系统

| 系统 | 支持程度 |
|---|---|
| WSL2（Windows 10 21H2+ / 11）+ NVIDIA GPU | 最佳 |
| Linux（apt 系，如 Ubuntu）+ NVIDIA GPU | 完全支持 |
| Linux，无 NVIDIA GPU | 兼容，只能用 CPU 后端 |
| macOS（Apple Silicon / Intel） | 兼容，未经完整测试，只能用 CPU 后端 |

- Python ≥ 3.10，推荐 3.11 及以上。
- Linux：有 `apt-get` 时安装脚本自动补齐 `build-essential pkg-config python3 python3-dev python3-venv python3-pip wget curl tar git libcurl4-openssl-dev zlib1g-dev`；其他发行版需先手动装好对应的包。CFITSIO、FFTW、GSL 由安装脚本下载并编译，无需系统级安装。
- macOS：Xcode Command Line Tools 与 Homebrew。
- WSL2：WebUI 的任务窗口使用 `gnome-terminal`（`sudo apt install gnome-terminal`）。

### 1.2 GPU 要求（可选）

- NVIDIA 显卡 + CUDA 版 PyTorch。不支持 AMD、Intel 显卡与 Apple MPS。
- WSL2 下只需在 Windows 侧安装 NVIDIA 驱动。
- 未安装 PyTorch 时，GPU 后端不可用，Auto FIT 只能用 DE，`refine` 和 `feasibility` 也不能用。没有 NVIDIA 显卡时建议装 CPU 版 PyTorch。
- 显存需求见 [4.5.f](#45f-cpu-or-gpu)。

---

## 2 安装、更新与卸载

### 2.1 Linux系

```bash
git clone https://github.com/y31ling/glaDE.git
cd glaDE
bash bootstrap_linux.sh
```

脚本依次给出三个菜单：

| 菜单 | 选项 |
|---|---|
| 操作 | `[1] Install`（默认）；`[2] Uninstall` |
| 安装模式 | `[1] Virtual environment`（默认，依赖库安装虚拟环境，装入 `.venv/`）；依赖库安装进入全局`[2] Global / System Python` |
| GPU | `[1] Skip`（默认）；`[2] NVIDIA GPU`（CUDA 版 PyTorch）；`[3] CPU-only PyTorch`。建议选 `[2]` 或 `[3]`（[1.2](#12-gpu-要求可选)） |

安装结束后仓库根目录生成 `env.sh` 与 `run_webui.sh`。使用命令行或 Python 库之前，在每个新终端里执行：

```bash
source env.sh
set +e          # env.sh 开启了 set -e，不关闭的话之后任何一条命令失败都会关闭终端
```

### 2.2 MacOS系 （！未经完整测试）

```bash
xcode-select --install          # Xcode Command Line Tools
# 安装 Homebrew：https://brew.sh
bash bootstrap_macos.sh
```

依赖（`pkg-config gsl cfitsio fftw`）经 Homebrew 安装。安装模式菜单同 Linux；PyTorch 菜单为 `[1] Skip`（默认）/ `[2] Install PyTorch`，macOS 上没有 CUDA 加速。

### 2.3 GPU

！！！当前仅支持CUDA系GPU（Nvidia）！！！

三种方式任选其一：

1. 安装时在 GPU 菜单选 `[2] NVIDIA GPU`。
2. 已安装后追加：`bash update.sh gpu`。
3. 手动指定与本机 CUDA 版本匹配的 wheel：

```bash
source env.sh
pip install torch --index-url https://download.pytorch.org/whl/cu124
```

验证（输出 `True` 和显卡型号即可用）：

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 2.4 更新

```bash
bash update.sh
```

| 选项 | 作用 |
|---|---|
| `[1] Update from GitHub`（默认） | 拉取当前分支的最新代码（本地改动自动暂存并恢复）；glafic 源码有变化时重新编译；安装新增的 Python 依赖；最后可选装 GPU |
| `[2] Add / update GPU support` | 只安装或更新 PyTorch，等同 `bash update.sh gpu` |

### 2.5 pip 安装

只需要 GLADE 的 Python 部分时，不必编译 glafic：

```bash
pip install .                   # 在仓库根目录；".[gpu]" 同时安装 PyTorch
```

这样装好后可以解析输入文件、接入自己的求像引擎和优化器（[3.3](#33-方法三python库引用)）；内置的拟合仍需要 glafic。用 2.1 装好之后，`python tools/build_packages.py` 可以把 glafic 和 WebUI 打包成本机可用的 wheel，存放在 `dist/`。

### 2.6 卸载

```bash
bash bootstrap_linux.sh         # 选 [2] Uninstall，输入 y 确认
```

删除 `deps/`、`.venv/`、glafic 编译产物、`env.sh`、`run_webui.sh`、`run_glade.sh` 以及 Python 中的路径注册；`.bashrc` 等 shell 配置里的 GLADE 相关行逐个询问后删除，原文件备份为 `*.glade_uninstall_backup`。源码、`InputFiles/`、`runs/` 不会被删除。

macOS 的脚本没有卸载选项：手动删除 `.venv/`、`env.sh`、`run_webui.sh`、`run_glade.sh`，并在 `glafic2/` 下执行 `make clean`。

---

## 3 使用方法

### 3.1 方法一：WebUI启动

```bash
./run_webui.sh                     # WebUI 在 http://localhost:6017 ；Ctrl+C 停止
GLADE_PORT=8080 ./run_webui.sh     # 换端口
```

在找像页勾选输入文件，点 **运行**，即执行 Auto FIT。点风扇图标可以换任务，或切到 **Manual** 自己选后端和算法。各页面的用法见 [WebUI 指南](WebUI_Guide_zh.md)。

服务监听 `0.0.0.0`，同一网络内的其他机器也能访问；只允许本机访问时用 `GLADE_HOST=127.0.0.1 ./run_webui.sh`。

### 3.2 方法二：命令行调用

```bash
source env.sh
python webui/runjob.py --out runs/example --files core/examples/example.dat
```

| 参数 | 取值 | 含义 |
|---|---|---|
| `--backend` | `auto` / `cpu` / `gpu` / `glafic` | 默认 `auto`：执行 Auto FIT，不看文件里的 `OPTIMIZER`。写 `cpu` 或 `gpu` 时按 `OPTIMIZER` 运行，文件里没写就用 DE；要让 Auto 只用 CPU，写 `--task fit --backend cpu`。`glafic` 与 `--mode amoeba` 搭配 |
| `--task` | 见下表 | 自动任务，默认 `fit` |
| `--initial` | 文件路径 | 起始解：`best_params.txt`、参数全部固定的 `.dat`，或 JSON |
| `--q-max` | 正数 | `feasibility` 的门槛，默认 3 |
| `--circle` | `X Y XC YC R` | 把两个参数限制在一个圆内：两个参数名、圆心和半径（模型坐标，角秒）。可重复 |
| `--mode` | 见下表 | 运行方式，默认 `findimage` |
| `--files` | 一个或多个文件 | 必填。`.dat` 输入文件（多个文件的合并规则见 [4.8.g](#48g-多文件)）或 glafic 输入文件（[4.7](#47-glafic兼容)） |
| `--out` | 目录 | 必填。输出目录，不存在时自动创建 |
| `--optimizer` | `auto` / `DE` / `BIPOP-CMA-ES` / `jSO` / `hybrid` / `substructure` | 覆盖文件中的 `OPTIMIZER` 键 |
| `--fresh` | — | 忽略输出目录中已有的断点，从头开始；旧断点改名为 `*.bak-<时间>` |
| `--seed-params` | `best_params.txt` 的路径 | `--mode mcmc` 时让 walker 从该组参数出发 |
| `--checkpoint` | 路径 | MCMC 链文件，默认 `<out>/mcmc_chain.h5` |

| `--task` | 作用 |
|---|---|
| `fit` | 从头拟合。按模型和硬件自动选择设备、算法和预算 |
| `refine` | 从 `--initial` 给的解出发继续精修 |
| `feasibility` | 找到一个合格解就停：每个像的位置和放大率偏差都不超过 `--q-max` 倍误差。只遵守 `Loss = INVALID` 和 `--circle` 这类硬限制 |
| `verify` | 复核参数全部固定的模型 |
| `shape` | 参数的可行范围（开发中） |

| `--mode` | 作用 |
|---|---|
| `findimage` | 优化 |
| `de+mcmc` | 优化，随后从最优解出发做 MCMC |
| `mcmc` | 只做 MCMC |
| `calcimage` | 不优化，只在给定参数处算像；`{lo, hi}` 取区间中点（对数搜索的参数取几何平均）。仅点源 |
| `amoeba` | 用 glafic 自带的 amoeba 优化（[4.5.b](#45b-amoeba)） |

成功时最后一行打印 `RUN_COMPLETE`，退出码为 0；失败时退出码非 0，原因写在终端输出和 `status.json` 的 `errors` 里。终端输出不会自动存盘，需要日志时自行重定向（`... | tee runs/example/job.log`）。

**断点续跑。** 把同一条命令再次运行到同一个 `--out` 目录，就从上一次自动保存处继续（保存间隔见 [4.5.a](#45a-通用) 的 `Iteration_autosave`）。两次运行之间可以修改预算（`DE_MAXITER`、`CMAES_MAXEVALS`、`JSO_MAXEVALS`）、早停与容差、进程数、画图键、`chunk_size` 和所有 `MCMC_*` 键；修改其他内容（搜索范围、观测数据、损失函数、后端、算法等）会报错，此时加 `--fresh` 重新开始。

#### 输出目录

| 文件 | 内容 |
|---|---|
| `status.json` | 运行状态 `state`（`starting` / `running` / `done` / `error`）、`loss`、`iterations`、`fitted`（参数名 → 拟合值） |
| `best_params.txt` | 最优参数，每行 `参数名 = 值` |
| `glade_output_<目录名>.dat` | 把最优解写回后的完整输入文件（所有 `{lo, hi}` 换成拟合值），可直接再次运行 |
| `result.png` | 结果图：各像的位置残差、放大率（观测与预测；`mag_type = 'ratio'` 时为流量比）、像面（观测像、预测像、临界线、焦散线） |
| `auto_plan.json` | Auto 选用的设备、算法和参数 |
| `archive.json`、`model_*.dat` | Auto 找到的各个合格解，`model_000.dat` 是其中最好的 |
| `witness.dat` | `feasibility` 找到的合格解，参数全部固定 |
| `autosave/` | 断点 |
| `glafic_verify.input`、`glafic_verify_point.dat`、`micro_zoom_*` | `glafic_verified = True` 时独立复核所用的 glafic 文件 |
| `iterations/iteration_NNNN.png` | `Draw_Graph = 1` 时逐次迭代的种群分布图 |
| `mcmc_summary.txt`、`mcmc_corner.png`、`mcmc_trace.png` | MCMC 的分位数表（16 / 50 / 84%）、角图、迹线图 |
| `mcmc_chain.h5`、`mcmc_chain.npy`、`mcmc_tau.npy` | MCMC 链的断点、原始链（步 × walker × 维度）、各参数的自相关时间 |
| `ft_round*/` | `fine_tuning` 各阶段的结果（[4.5.h](#45h-fine_tuning-实验性功能)） |
| `amoeba_*`、`<prefix>_optresult.dat`、`<prefix>_point.dat`、`<prefix>_crit.dat` | `amoeba` 模式下 glafic 的输入与输出 |

`best_params.txt` 与 `status.json` 里的数值都是物理值。`mcmc_summary.txt` 里对数搜索的参数写成 `log10(参数名) = ...`。运行途中自动保存的 `best_params.txt`、`glade_output_*.dat`、`result.png`、`mcmc_summary.txt` 是临时版本，文件头或图题带有 autosave 字样。

没有找到合格解时，输出的是最接近的候选，终端和结果图会写明差在哪里。标有 `ill-conditioned` 的解是合格的，但源紧贴焦散线，参数稍变就会多出一对像。

`source env.sh` 之后也可以直接运行 glafic：`glafic model.input`。

### 3.3 方法三：Python库引用

`source env.sh` 之后，或工作目录为仓库根目录时：

```python
import os
import glade
from core.optimize.loss import LossConfig

out = "runs/example_py"
os.makedirs(out, exist_ok=True)

cfg, issues = glade.load_config(["core/examples/example.dat"])
for i in issues:
    print(i)                                    # [error] / [warning] 文件:行号: 信息
assert not glade.has_errors(issues)

result = glade.auto(cfg)                        # Auto FIT；glade.plan_auto(cfg).describe() 只看方案
print(result.loss, result.fitted)               # 损失值；{参数名: 拟合值}

obs = glade.build_obs(cfg)
loss_cfg = LossConfig.from_cfg(cfg)
glade.make_triptych(result, obs, f"{out}/result.png")           # 结果图
glade.write_glade_output(result, out)                           # glade_output_<目录名>.dat
report = glade.verify_with_glafic(result.scene, obs, out, loss_cfg=loss_cfg,
                                  opt_loss=result.loss)         # 独立复核

cfg.algorithm.update(auto_check=False, MCMC_NSTEPS=500, MCMC_WORKERS=4)   # 改写 4.5 的键
mres = glade.run_mcmc(glade.build_problem(cfg), obs, loss_cfg, backend="cpu",
                      best_x=result.x,                          # None = 在搜索范围内均匀出发
                      mcmc_cfg=glade.MCMCConfig.from_cfg(cfg))
glade.plot_mcmc(mres, out)                                      # mcmc_corner.png、mcmc_trace.png
print(mres.summary)
```

| 函数 / 对象 | 作用 |
|---|---|
| `load_config(paths, backend=None)` → `(cfg, issues)` | 读取、合并、补默认值并校验输入文件 |
| `lint_text(text)` → `(cfg, issues)` | 校验一段输入文件文本 |
| `has_errors(issues)` | 是否存在错误 |
| `cfg.algorithm` | 字典，存放 4.5、4.6 的键；`cfg.algorithm["键"] = 值` 在 Python 中改写 |
| `auto(cfg, task="fit", backend="auto", seeds=(), constraints=(), checkpoint=None)` → `OptResult` | 执行 3.2 的自动任务。`seeds=[旧结果]` 给出起始解；`constraints=[glade.Circle("sie1.x", "sie1.y", (0, 0), 0.05)]` 限制在圆内 |
| `optimize(cfg, backend="auto", algorithm=None, checkpoint=None, base_dir=None)` → `OptResult` | 用 `algorithm` 或文件里的 `OPTIMIZER` 优化，都没写时等同 `auto`。`checkpoint=路径` 开启自动保存与续跑；`base_dir` 为延展源文件相对路径的基准目录 |
| `run_fine_tuning(cfg, backend="cpu", checkpoint_dir=None)` → `FineTuningResult` | 执行 `fine_tuning` 分轮优化，最终结果在 `.winner`（`auto` 也会执行，但只返回最终结果） |
| `OptResult` | `.loss`、`.fitted`、`.x`（搜索空间中的向量，对数搜索的维度为 log10 值）、`.scene`、`.problem`、`.algorithm` |
| `build_obs(cfg)` | 观测数据 |
| `make_triptych(result, obs, 文件)`、`make_extend_figure(result, 文件)` | 点源 / 延展源结果图 |
| `write_glade_output(result, 目录)` | 写出 `glade_output_*.dat` |
| `run_mcmc(problem, obs, loss_cfg, backend, best_x, mcmc_cfg, checkpoint, init)` → `MCMCResult` | MCMC。`checkpoint=路径` 开启逐步存盘与续跑；`init` 为自备的初始 walker 数组 `(nwalkers, ndim)`。结果：`.samples`、`.chain`、`.acceptance_fraction`、`.summary` |
| `plot_mcmc(mres, 目录)` | 角图与迹线图 |
| `verify_with_glafic(scene, obs, 目录, loss_cfg, opt_loss)`、`verify_extend(result, 目录)`、`reference_check(scene, obs)` | 独立复核，返回字典 |
| `set_loss(cfg, loss=None, preset=None, target="Loss")`、`get_loss(cfg)`、`clear_loss(cfg)` | 设置、读取、清除损失函数（[4.6](#46-loss-function)） |
| `check_loss(loss)`、`loss_variables(cfg)`、`loss_presets(cfg)`、`loss_text(loss)`、`insert_loss(dat_text, loss)` | 试算一次、列出可用变量、列出预设、生成 `######` 块文本、把块插入一段输入文件文本 |
| `glafic_to_glade(text, obs_text, prior_text)`、`glafic_file_to_glade(path)`、`glade_to_glafic(cfg)` | glafic 与 GLADE 文件互相转换（[4.7](#47-glafic兼容)） |
| `engine("cpu")`、`engine("gpu")` | 底层引擎模块 glafic、rhongomyniad，两者接口相同 |
| `glafic` | glafic 的 Python 模块本身 |
| `glafic_command(命令, *参数)` | 对当前模型执行 glafic 程序的任意一条命令 |
| `glafic_run(input_file, cwd=None, capture=False, timeout=None)` | 用 glafic 可执行文件运行输入文件 |
| `glafic_bin()` | glafic 可执行文件的路径 |

损失函数可以是函数（形参名即 [4.6](#46-loss-function) 的变量名，带默认值的形参作常数）、表达式字符串或预设名。函数必须定义在 `.py` 文件里，不能是 lambda：

```python
def my_loss(chi2_pos, chi2_mag, delta_pos, obs_pos_sigma, n_img, k=10.0):
    pen = sum(k * max(delta_pos[i] - obs_pos_sigma[i], 0.0) for i in range(n_img))
    return chi2_pos + chi2_mag + pen

glade.set_loss(cfg, my_loss)
glade.set_loss(cfg, "chi2_pos + chi2_mag")
glade.set_loss(cfg, preset="hinge")
glade.set_loss(cfg, my_loss, target="Loss_2")      # fine_tuning 第 2 轮
```

接入自己的优化器，只需写一个带 `optimize` 方法的类：

```python
import numpy as np

class RandomSearch:
    def optimize(self, problem, evaluator, budget):
        low, high = np.asarray(problem.bounds).T
        X = np.random.default_rng(1).uniform(low, high, (budget, problem.ndim))
        return X[evaluator.batch(X).argmin()]       # 返回损失最低的一组参数

glade.register_optimizer("random", RandomSearch)
result = glade.optimize(cfg, algorithm="random", options={"budget": 20})
```

| 函数 | 作用 |
|---|---|
| `register_optimizer(名字, 类)` | 注册优化器，用 `algorithm=名字` 调用 |
| `register_backend(名字, 类)` | 注册求像引擎，用 `backend=名字` 调用。类要提供 `compute_images(scene)`，返回 `[(x, y, 带符号的放大率), ...]` |
| `register_model(glade.ModelSpec(...), backend=名字)` | 为自己的引擎声明新的透镜模型 |
| `register_analysis(名字, 函数)` | 注册结果处理函数，用 `glade.analyze(名字, result)` 调用 |

已有的 glafic 脚本只需改 import 一行：

```python
import glade
from glade import glafic                    # 原来是 import glafic

glafic.init(0.3, 0.7, -1.0, 0.7, "out", -5.0, -5.0, 5.0, 5.0, 0.2, 0.2, 5, verb=0)
glafic.startup_setnum(1, 0, 1)
glafic.set_lens(1, "sie", 0.5, 300.0, 0.0, 0.0, 0.3, 30.0, 0.0, 0.0)
glafic.set_point(1, 2.0, 0.1, 0.05)
glafic.model_init(verb=0)
images = glafic.point_solve(2.0, 0.1, 0.05)   # [(x, y, 放大率, 时间延迟[day]), ...]
glade.glafic_command("writecrit 2.0")         # glafic 提示符下的任意命令
glafic.quit()

glade.glafic_run("model.input")               # 等同于 shell 中的 glafic model.input
```

---

## 4 InputFile语法格式

输入文件是纯文本 `.dat`，由三种语句组成：

| 语句 | 用途 |
|---|---|
| `名字 = 值` | 设置一个键，或定义一个变量 |
| `'名字': (序号, '模型', z, p1, p2, ...)` | 一个透镜或延展源组件 |
| `######` … `######` | 损失函数块 |

键名区分大小写。各部分在文件中的先后顺序不限。

### 4.1 完整示例
InputFile可以分开写，也可以合在一个文件里。

以下是示例，详细定义从4.2开始：

`core/examples/example.dat`：

```python
# 定义 Constants 部分
omega        = 0.3            # Omega_m
lambda_cosmo = 0.7            # Omega_Lambda
weos         = -1.0           # w
hubble       = 0.7            # H0 / 100
xmin, ymin   = -2.5, -2.5     # arcsec
xmax, ymax   =  2.5,  2.5     # arcsec
pix_ext      = 0.01           # arcsec
pix_poi      = 0.2            # arcsec
maxlev       = 5

# 定义 Image data 部分
source_z = 2.0
lens_z   = 0.5
source_x = {-0.3, 0.3}        # arcsec
source_y = {-0.3, 0.3}        # arcsec
obs_positions_mas_list  = [[ 434.85, -938.48], [-1038.57, -373.85],
                           [-1015.85, 298.83], [  783.32, 1050.94]]    # mas
obs_magnifications_list = [-3.11, 11.53, -9.94, 7.34]
obs_mag_errors_list     = [ 0.30,  1.20,  1.00, 0.70]
obs_pos_sigma_mas_list  = [1.0, 1.0, 1.0, 1.0]                         # mas
center_offset_x = 0.0         # arcsec
center_offset_y = 0.0         # arcsec
obs_x_flip      = False

# 定义 Lens data 部分
lens_x = {-0.1, 0.1}          # arcsec, shared by sie1 and pert1
lens_y = {-0.1, 0.1}
'sie1':   (1l, 'sie',   lens_z, {150, 350}, lens_x, lens_y, {0.0, 0.6}, {0, 180}, 0.0)
'pert1':  (2l, 'pert',  lens_z, source_z, lens_x, lens_y, {1e-3, 0.3}, {0, 180}, 0.0, 0.0)
'point1': (3s, 'point', lens_z, {1e6, 1e9},
           {img4_x - 0.15, img4_x + 0.15}, {img4_y - 0.15, img4_y + 0.15})

# 定义 Optimization 部分
OPTIMIZER           = 'jSO'
JSO_MAXEVALS        = 60000
JSO_SEED            = 42
JSO_WORKERS         = 4
ignore_global_mag   = 0.05
missing_img_penalty = 1e6
glafic_verified     = True
Draw_Graph          = 0

# Loss Function
######
Loss = chi2_pos + chi2_mag
######
```



### 4.2 Constants

| 键 | 默认值 | 含义 |
|---|---|---|
| `omega` | 0.3 | Ω_m |
| `lambda_cosmo` | 0.7 | Ω_Λ；也可写作 `lambda` |
| `weos` | −1.0 | 暗能量状态方程参数 w |
| `hubble` | 0.7 | H₀ / (100 km s⁻¹ Mpc⁻¹)。可写成 `{lo, hi}`，只在带时间延迟的延展源拟合中起作用 |
| `xmin`、`ymin`、`xmax`、`ymax` | −0.5、−0.5、0.5、0.5 | 像面计算范围 [arcsec]。必须包住所有观测像，范围以外的像找不到 |
| `pix_ext` | 0.01 | 延展源图像的像素大小 [arcsec] |
| `pix_poi` | 0.2 | 点源找像的最粗网格 [arcsec] |
| `maxlev` | 5 | 网格加密层数，最细网格为 `pix_poi / 2^(maxlev−1)` |

### 4.3 Image data

| 键 | 含义 |
|---|---|
| `source_z` | 源红移 |
| `lens_z` | 透镜红移，供组件元组引用 |
| `source_x`、`source_y` | 点源位置 [arcsec]。数值表示固定，`{lo, hi}` 表示优化 |
| `obs_positions_mas_list` | 观测像位置 `[[x1, y1], [x2, y2], ...]` [mas] |
| `obs_magnifications_list` | 各像的观测放大率 `[μ1, μ2, ...]`，鞍点像写负号；`mag_type = 'ratio'` 时为各像的流量比 |
| `obs_mag_errors_list` | 上一行各数值的 1σ 误差，必须大于 0；写 `1e30` 表示该像的放大率（流量）不参与拟合 |
| `mag_type` | 上面两个数组的含义：`'abs'`（默认）= 放大率；`'ratio'` = 流量比。取值要加引号，也可写作 `MAG_TYPE` |
| `obs_pos_sigma_mas_list` | 位置的 1σ 误差 [mas]，必须大于 0 |
| `center_offset_x`、`center_offset_y` | 透镜坐标原点在观测坐标中的位置 [arcsec] |
| `obs_x_flip` | `True` = 观测坐标的 x 轴取反（x 向东为正的天球坐标）；`False` = 不取反 |

观测坐标到透镜坐标（组件位置所用的坐标）的换算：

```
x = s * (x_obs / 1000 - center_offset_x)        # obs_x_flip = True 时 s = -1，否则 s = +1
y =      y_obs / 1000 - center_offset_y
```

四个数组长度必须相同，没有默认值。表中其余各键缺省时取 iPTF16geu 的数值（`source_z = 0.409`、`lens_z = 0.216`、`source_x = 2.685497e-03`、`source_y = 2.443616e-02`、`center_offset_x = 0.01535`、`center_offset_y = 0.0322`、`obs_x_flip = True`），拟合其他系统时必须全部写出。

`abs_mag = True`（默认）时放大率只比较绝对值，符号不起作用；`abs_mag = False` 时带符号比较，`amoeba` 模式和导出的 glafic 文件也把符号当作各像的宇称约束。

**只有流量比时**，写 `mag_type = 'ratio'`：

```python
mag_type = 'ratio'
obs_magnifications_list = [1.0, 3.71, 3.20, 2.36]     # 以第 1 个像为基准的流量比
obs_mag_errors_list     = [0.10, 0.39, 0.32, 0.23]    # 每个像都要有误差，基准像也不例外
```

- 每个候选模型自动求出一个所有像共用的归一化系数 N，`chi2_mag = Σ ((N·|μ_i| − |f_i|) / σ_i)²`，N 取使它最小的值。只有各像之间的比值起作用，全部数值同乘一个常数不改变结果。
- 值为 1 的像被认作基准像，只用于日志和结果图上的标注。没有值为 1 的像时给出警告，数值按任意单位的相对流量处理。
- 只对点源拟合有效。延展源拟合中点源流量的比较方式由 `chi2_usemag` 决定（`0` = 流量比，`-1` = 放大率）。
- `ignore_center_mag`、`ignore_global_mag` 仍按模型自身的 |μ| 判断。

**延展源拟合。** 设置了 `extended_file` 或含有延展源组件（[4.4](#44-lens)）时，运行改为按像素拟合 FITS 图像：

| 键 | 含义 |
|---|---|
| `extended_file` | 必填。观测 FITS 图像：32 位浮点，尺寸等于 `(xmax−xmin)/pix_ext` × `(ymax−ymin)/pix_ext` |
| `extend_mask_file` | 掩膜 FITS，值大于 0 的像素不参与拟合 |
| `noise_file` | 逐像素噪声 FITS；不给时由 `obs_gain`、`obs_ncomb`、`obs_readnoise` 计算 |
| `constraint_file` | glafic 的点源约束文件（`readobs_point` 格式）；与四个观测数组同时给出时以它为准 |
| `prior_file` | glafic 的先验文件（`parprior` 格式） |
| `obs_td_list`、`obs_td_err_list` | 各像的时间延迟及误差 [day]，默认 0 |
| `obs_parity_list` | 各像的 glafic 宇称标志，默认 0（不使用） |
| `chi2_splane`、`chi2_checknimg`、`chi2_usemag`、`chi2_restart`、`ran_seed`、`obs_gain`、`obs_ncomb`、`obs_readnoise`、`flag_extnorm` | 原样传给 glafic 的同名设置 |

文件路径为字符串，相对路径先相对第一个输入文件所在目录解析。延展源拟合中四个观测数组可以省略（要给就四个都给）；`source_x`、`source_y` 由引擎逐候选求解，不是搜索维度；只能用 DE（Auto 会自动选它），不支持 `fine_tuning`、`calcimage` 和 `amoeba`。

### 4.4 Lens

```python
'名字': (序号, '模型', z, p1, p2, ..., p7)
```

| 位置 | 含义 |
|---|---|
| `'名字'` | 组件名。输出中的参数名为 `名字.参数`（如 `sie1.sigma`） |
| 序号 | 整数，运行时按出现顺序从 1 重新编号。可加后缀指定角色：`1l` = 主透镜，`3s` = 子结构；不加后缀时取下表的默认角色 |
| `'模型'` | 下表的模型名 |
| z | 组件红移，可写数值、`{lo, hi}` 或 `lens_z` 这样的名字。延展源组件此处为源红移 |
| p1…p7 | 模型参数，顺序见下表。每个可以是数值（固定）、`{lo, hi}`（优化）、名字或算式（[4.8](#48-实用功能)） |


至少要写前 3 个参数（`gals` 为 1 个），省略的末尾参数取 0。

**透镜模型**（粗体参数在 log10 上搜索）：

| 模型 | 参数（z 之后，按顺序） | 默认角色 | 说明 |
|---|---|---|---|
| `point` | **mass**, x, y | 子结构 | 点质量 |
| `sie` | **sigma**, x, y, e, pa, rcore | 主透镜 | 等温椭球；rcore 核半径 |
| `jaffe` | **sigma**, x, y, e, pa, a, rco | 子结构 | 拟 Jaffe；a 截断半径，rco 核半径 |
| `sers`、`serspot` | **mass**, x, y, e, pa, re, n | 主透镜 | Sérsic；re 有效半径，n ∈ [0.06, 20] |
| `nfw`、`nfwpot`、`anfw` | **mass**, x, y, e, pa, c | 子结构 | NFW；c 聚集度 |
| `gnfw`、`gnfwpot` | **mass**, x, y, e, pa, c, alpha | 子结构 | 广义 NFW；内斜率 alpha ∈ [0, 2] |
| `tnfw`、`tnfwpot` | **mass**, x, y, e, pa, c, t | 子结构 | 截断 NFW；t 截断参数 |
| `acnfw` | **mass**, x, y, e, pa, c, b | 子结构 | 有核 NFW；b = 核半径 / rs ∈ [0, 100) |
| `king` | **mass**, x, y, e, pa, rc, c | 子结构 | King；rc 核半径，c = log10(rt / rc) ≥ 0 |
| `hern`、`hernpot`、`ahern` | **mass**, x, y, e, pa, rb | 主透镜 | Hernquist；rb 标度半径 |
| `ein`、`einpot` | **mass**, x, y, e, pa, c, alpha | 主透镜 | Einasto；alpha ∈ [0.02, 1] |
| `pow`、`powpot` | zs_fid, x, y, e, pa, **re**, gamma | 主透镜 | 幂律；re 爱因斯坦半径，三维密度斜率 gamma ∈ (1, 3) |
| `pert` | zs_fid, x, y, **gamma**, theta_gamma, 0, **kappa** | 主透镜 | 外剪切 gamma、方向 theta_gamma [deg]、会聚 kappa |
| `gaupot` | zs_fid, x, y, e, pa, **sigma**, **kappa0** | 主透镜 | 高斯势 |
| `clus3` | zs_fid, x, y, **gamma**, theta_gamma | 主透镜 | 三阶外部扰动 |
| `mpole` | zs_fid, x, y, **gamma**, theta_gamma, m, n | 主透镜 | m 阶多极 |
| `crline` | zs_fid, x, y, 0, pa, epsilon, kappa | 主透镜 | 直线临界线 |
| `gals` | **sigma**, x, y, 0, 0, a, alpha | 主透镜 | 星系表，读取运行目录下的 `galfile.dat`（每行 `x y L [e pa]`） |

| 参数 | 单位与约定 |
|---|---|
| mass | h⁻¹ M☉ |
| sigma（`sie`、`jaffe`、`gals`） | km/s |
| x、y、各半径（re、rcore、a、rco、rc、rb） | arcsec |
| e | 椭率，0 ≤ e < 1 |
| pa、theta_gamma | 度；pa 自 +y 轴逆时针量起 |
| zs_fid | 用于归一化的基准源红移，通常写 `source_z` |

- `…pot` 结尾的模型把椭率加在势上。
- 写作 0 的位置是引擎不使用的参数，保持为 0。
- 对数搜索的参数写 `{lo, hi}` 时两端都必须大于 0；`pert` 等模型里不需要的 `kappa` 固定为 0 即可。
- `{lo, hi}` 不能超出表中的取值范围，否则 CPU 引擎会直接退出。

**延展源模型**（z 处写源红移）：

| 模型 | 参数（z 之后，按顺序） | 说明 |
|---|---|---|
| `extsersic` | norm, x, y, e, pa, re, n | Sérsic，7 个参数全部必填 |
| `extgauss` | norm, x, y, e, pa, sigma | 高斯 |
| `exttophat` | norm, x, y, e, pa, radius | 均匀椭圆盘 |
| `extmoffat` | norm, x, y, e, pa, rd, beta | Moffat，7 个参数全部必填 |
| `extjaffe` | norm, x, y, e, pa, a, rco | Jaffe |

`norm` 在 `flag_extnorm = 0` 时是峰值面亮度，`= 1` 时是总流量。

### 4.5 Optimization

#### 4.5.a 通用

| 键 | 默认值 | 含义 |
|---|---|---|
| `OPTIMIZER` | `'auto'` | 优化算法：`'auto'`、`'hybrid'`、`'substructure'`（[4.5.j](#45j-auto-hybrid-substructure)）、`'DE'`、`'BIPOP-CMA-ES'`（或简写 `'CMA-ES'`）、`'jSO'`，不区分大小写。在 WebUI、命令行或 Python 里指定的算法优先 |
| `Iteration_autosave` | 全程的 1/4 | 每隔多少次迭代保存一次断点并刷新临时结果；`0` = 只在结束时保存。单位：DE 为代，CMA-ES 与 jSO 为初始种群大小的一代，MCMC 为步 |
| `missing_img_penalty` | 0 | 预测像少于观测像时：`0` = 该候选直接作废；大于 0 = 按已有的像计分，每缺一个像再加这个数 |
| `abs_mag` | `True` | `True` = 放大率取绝对值比较；`False` = 带符号比较 |
| `center_image_ignore` | `True` | `True` = 离透镜中心最近的预测像在 \|μ\| < `ignore_center_mag` 时丢弃；`False` = 预测像恰好比观测多一个时丢弃最暗的一个 |
| `ignore_center_mag` | 0.1 | 见上一行 |
| `ignore_global_mag` | 0 | \|μ\| 低于该值的预测像全部丢弃；`0` = 关闭 |
| `glafic_verified` | `True` | 结束后用 glafic 可执行文件独立复核最优解；只打印和记录，不改变结果 |
| `Draw_Graph` | 1 | `1` = 每 `draw_interval` 次迭代输出一张种群分布图；`0` = 关闭 |
| `draw_interval` | 5 | 见上一行 |
| `OUTPUT_PREFIX` | `'glade_run'` | `amoeba` 模式与导出 glafic 文件时的输出前缀，保持简短 |

按 `ignore_global_mag`、`center_image_ignore` 丢弃之后，预测像数必须等于观测像数：多于观测的候选作废（损失记为 1e15），少于观测的按 `missing_img_penalty` 处理。

`missing_img_penalty`、`center_image_ignore`、`ignore_center_mag`、`ignore_global_mag`、`chunk_size`、`gpu_precision`、`fine_tuning`、`fine_tuning_top_k`、`fine_tuning_diversity`、`mag_trend_coef`、`Iteration_autosave` 也可以全大写书写。

`DE_POLISH`、`COMPARE_GRAPH`、`SHOW_2SIGMA`、`CONSTRAINT_SIGMA`、`PENALTY_COEFFICIENT`、`PRINT_INTERVAL`、`MCMC_CUSTOM_RANGE`、`MCMC_SEARCH_RADIUS`、`MCMC_LOG_M_MIN`、`MCMC_LOG_M_MAX` 可以出现在文件里，但不起作用。

#### 4.5.b amoeba

glafic 自带的 amoeba 优化，由运行方式选择（`--backend glafic --mode amoeba`），不是 `OPTIMIZER` 的取值。

- 每个 `{lo, hi}` 成为一个自由参数，区间是它的允许范围，起点是区间中点（对数搜索的参数取几何平均）；自定义变量成为参数绑定。
- 读取：Constants、Image data、组件和 `OUTPUT_PREFIX`。不读取：损失函数块、`OPTIMIZER` 及各算法的键、4.5.a 的选像键、`MCMC_*`、`fine_tuning`。
- χ² 由 glafic 计算：位置项加流量项。流量项随 `mag_type`：`'abs'` 时与放大率比较，`'ratio'` 时所有像共用一个归一化系数。
- 各像的宇称约束取 `obs_parity_list`；没有该键而 `abs_mag = False` 时取 `obs_magnifications_list` 的符号；其余情况不加约束。
- 只支持点源，至少要有一个 `{lo, hi}` 和四个观测数组。
- `--files` 也可以直接给一个 glafic 输入文件，原样运行；不能与 `.dat` 混选。
- 运行时限由环境变量 `GLAFIC_AMOEBA_TIMEOUT` 设定，单位秒，默认 3600，`0` 为不限。
- 拟合出的参数在 `<prefix>_optresult.dat` 和 `glade_output_<目录名>.dat` 里。

#### 4.5.c DE

`OPTIMIZER = 'DE'`

| 键 | 默认值 | 含义 |
|---|---|---|
| `DE_MAXITER` | 650 | 最大代数 |
| `DE_POPSIZE` | 64 | 种群大小 = `DE_POPSIZE` × 搜索维度数 |
| `DE_SEED` | 42 | 随机种子 |
| `EARLY_STOPPING` | `True` | 最优损失停止改善时提前结束 |
| `EARLY_STOP_PATIENCE` | 30 | 连续多少代没有改善就结束 |
| `DE_ATOL`、`DE_TOL` | 1e-4、1e-4 | 判断“没有改善”的绝对、相对阈值 |
| `DE_WORKERS` | −1 | CPU 进程数，`-1` = 全部核心 |

#### 4.5.d CMA-ES

`OPTIMIZER = 'BIPOP-CMA-ES'`

| 键 | 默认值 | 含义 |
|---|---|---|
| `CMAES_MAXEVALS` | 0 | 损失函数求值总次数；`0` = 10000 × 维度数 |
| `CMAES_POPSIZE` | 0 | 初始种群大小；`0` = 4 + ⌊3 ln(维度数)⌋ |
| `CMAES_SIGMA0` | 0.3 | 初始步长，以各参数的区间宽度为 1 |
| `CMAES_RESTARTS` | 9 | 大种群重启的次数上限 |
| `CMAES_TOLFUN`、`CMAES_TOLX` | 1e-10、1e-12 | 结束当前一次重启的阈值 |
| `CMAES_STOP_AT_LOSS` | 无 | 最优损失小于等于该值时结束整个搜索 |
| `CMAES_SEED` | `DE_SEED` | 随机种子 |
| `CMAES_WORKERS` | `DE_WORKERS` | CPU 进程数，`-1` = 全部核心 |
| `CMAES_EARLY_STOPPING` | `False` | 只适用于 `CMAES_RESTARTS = 0`，有重启时不要打开；配套键 `CMAES_EARLY_STOP_PATIENCE`、`CMAES_ATOL`、`CMAES_TOL` 的默认值取 DE 的对应键 |

不读取 `EARLY_STOPPING`。

#### 4.5.e JSO

`OPTIMIZER = 'jSO'`

| 键 | 默认值 | 含义 |
|---|---|---|
| `JSO_MAXEVALS` | 0 | 损失函数求值总次数；`0` = 10000 × 维度数。种群随求值次数线性缩小，用完预算时结束 |
| `JSO_NP_INIT` | 0 | 初始种群大小；`0` = round(25 · ln D · √D)，D 为维度数 |
| `JSO_NP_MIN` | 4 | 最小种群大小 |
| `JSO_H` | 5 | 历史记忆长度 |
| `JSO_ARC_RATE` | 1.0 | 外部存档大小与种群大小之比 |
| `JSO_PBEST_MAX` | 0.25 | pbest 比例的上限 |
| `JSO_SEED` | `DE_SEED` | 随机种子 |
| `JSO_WORKERS` | `DE_WORKERS` | CPU 进程数，`-1` = 全部核心 |

不读取 `EARLY_STOPPING`。

#### 4.5.f CPU OR GPU

后端在启动时选择（`--backend`、Python 的 `backend=`、WebUI 的后端按钮），不写在输入文件里。

| | CPU | GPU |
|---|---|---|
| 引擎 | glafic | Rhongomyniad（PyTorch / CUDA） |
| 并行方式 | 多进程，由各 `*_WORKERS` 键设定 | 单进程，整个种群一批算完；`*_WORKERS` 无效 |
| 透镜模型 | 全部 | 全部 |
| 组件位于不同红移 | 支持 | 不支持 |
| `amoeba` | 支持 | 不支持 |
| 专用键 | — | `gpu_precision`、`chunk_size` |

只含 `sie`、`point`、`pert` 这类解析模型时 CPU 更快；含 `sers`、`nfw`、`king`、`hern`、`gnfw`、`tnfw`、`ein` 等需要数值积分的模型时用 GPU。

| 键 | 默认值 | 含义 |
|---|---|---|
| `gpu_precision` | 64 | `64` = 双精度；`48` = 混合精度，速度接近单精度、结果与双精度一致，推荐；`32` = 单精度，临界线附近的像会有误差。延展源拟合固定为 64 |
| `chunk_size` | 自动 | 每批同时计算的候选数，正整数。只影响显存和速度，不改变结果。显存不足时自动减半重试 |

- 显存估算（数值积分类模型）：256 × `chunk_size` × nx × ny × 4 字节，nx = (xmax − xmin) / (pix_poi / 2^(maxlev−1)) + 1，ny 同理。范围大或 `maxlev` 高时调小 `chunk_size`。
- 环境变量 `GLADE_GPU_CHUNK` 的作用与 `chunk_size` 相同，优先级低于文件中的键。
- 出现下列写法时 GPU 改为逐个候选计算，日志打印 `[warn] batched GPU objective unavailable`，此时改用 CPU：组件的红移或 `zs_fid` 写成 `{lo, hi}`；点源拟合中 `hubble` 写成 `{lo, hi}`；延展源拟合带点源约束而 `chi2_splane` 不为 1。
- 正常时日志打印 `GPU-batched objective active`。

#### 4.5.g MCMC

各参数的先验是它的 `{lo, hi}` 区间内的均匀分布（对数搜索的参数在 log10 上均匀），采样的概率密度为 exp(−Loss / 2)。

| 键 | 默认值 | 含义 |
|---|---|---|
| `MCMC_ENABLED` | `False` | WebUI 中 `True` 表示优化后接着做 MCMC；命令行只看 `--mode` |
| `MCMC_NWALKERS` | 32 | walker 数，不少于 2 × 维度数 + 2 |
| `MCMC_NSTEPS` | 2000 | 步数 |
| `MCMC_BURNIN` | 300 | 丢弃的起始步数 |
| `MCMC_THIN` | 2 | 每隔几步取一个样本 |
| `MCMC_PERTURBATION` | 0.01 | 从最优解出发时 walker 的初始散布，以各参数区间宽度为单位；小于等于 0 = 自动确定 |
| `MCMC_MOVES` | `'stretch'` | walker 的移动方式：`'stretch'` 或 `'de'`；维度数超过约 20 时用 `'de'` |
| `MCMC_INIT_COV` | 无 | 初始 walker 分布的形状：`'laplace'`，或一条已有链（`.h5`）的路径。只在 `MCMC_PERTURBATION ≤ 0` 且有出发点时生效 |
| `MCMC_WORKERS` | 1 | CPU 进程数，`-1` = 全部核心；GPU 上无效 |
| `MCMC_PROGRESS` | `True` | 用 Python 库调用时是否显示进度条 |

- `--mode mcmc` 的 walker 在搜索范围内均匀出发；加 `--seed-params` 则从给定参数出发。
- 链每一步都写入 `mcmc_chain.h5`，把同一条命令再次运行到同一目录即续跑。
- 警告：当`auto_check` 开启且模型含子结构时，每个 walker 的每一步都要审计，CPU 上会极慢；`auto_check = False` 关闭审计（见 [4.5.i](#45i-autocheck实验性功能)）。

#### 4.5.h fine_tuning （实验性功能）

把一次搜索拆成三轮，仅点源、仅 `findimage` 与 `de+mcmc` 方式：

```python
fine_tuning = (mode, 'algo1', 'algo2', 'algo3', perturb)
fine_tuning_top_k     = 3
fine_tuning_diversity = 0.1
```

| 元素 / 键 | 含义 |
|---|---|
| `mode` | `0` = 关闭；`1` = 第 2 轮所有子结构一起拟合；`2` = 第 2 轮每个子结构单独拟合，再合并 |
| `'algo1'`、`'algo2'`、`'algo3'` | 三轮各自的算法：`'DE'`、`'BIPOP-CMA-ES'`、`'jSO'` |
| `perturb` | 第 3 轮的搜索范围：每个参数取当前值 × (1 ± `perturb`) |
| `fine_tuning_top_k` | 第 1 轮保留多少个互不相同的解，默认 3 |
| `fine_tuning_diversity` | 两个解至少有一个参数相差这个比例的区间宽度才算不同，默认 0.1 |

| 轮 | 内容 | 损失函数 |
|---|---|---|
| 1 | 去掉全部子结构，拟合主透镜和源的 `{lo, hi}` 参数 | `Loss_1` 块 |
| 2 | 对第 1 轮保留的每个解，固定主透镜和源，拟合子结构的 `{lo, hi}` 参数 | `Loss_2` 块 |
| 3 | 舍去损失超过最优解 10 倍的解；其余的把全部透镜和源参数（包括原本固定的，红移、`hubble` 和取值为 0 的固定参数除外）在当前值附近放开再优化，取损失最低者 | `Loss_3` 块 |

- 没有对应 `Loss_n` 块的轮次使用 `Loss` 块。
- 主透镜与子结构按 [4.4](#44-lens) 的角色划分。
- 条件：至少一个主透镜和一个子结构，两边都有 `{lo, hi}` 参数；同一个自定义变量不能既被主透镜又被子结构引用（`mode = 2` 时也不能被多个子结构引用）。不满足时打印警告并按普通的一次优化运行。
- 各轮的预算取所用算法自己的键（`DE_*`、`CMAES_*`、`JSO_*`）。
- 各阶段结果在 `ft_round1/`、`ft_round2_chain<n>/`、`ft_round3_chain<n>/`（`mode = 2` 另有 `ft_round2_<组件名>_chain<n>/`），各含 `best_params.txt`、`result.png` 和可单独重跑的 `glade_output_*.dat`。
- 旧的 11 元组、14 元组写法仍可读取。

#### 4.5.i autocheck（实验性功能）

子结构紧贴某个观测像时，这个像会分裂成望远镜分辨不开的几个微像，找像程序往往只找到其中一个。`auto_check` 在这种情况下对该像做局部加密求解，把它的预测放大率换成全部微像的 |μ| 之和。具体原理详见 [microimage&autocheck_zh.md](microimage%26autocheck_zh.md)。

| `auto_check` | 含义 |
|---|---|
| `True` 或 `1`（默认） | 开启 |
| `2` | 开启；优化过程中只检查损失低于此前最优、且 `chi2_pos + chi2_mag ≤ 300` 的候选。比 `1` 快，用于几乎每个像都贴着子结构的模型（如核半径较大的 `king`） |
| `False` 或 `0` | 关闭 |

- 只检查角色为子结构的组件（[4.4](#44-lens) 中序号的后缀 `s`，或模型的默认角色）。没有子结构贴近任何像的候选，结果不受影响。
- 只对点源拟合有效，`amoeba` 方式不检查。
- 优化结束后的复核（`glafic_verified = True`）对最优解的每个像再检查一遍，在日志的 `-- micro-image audit --` 下逐像打印微像个数 `n_micro` 和它们的 `sum|mu|`，以及按 `sum|mu|` 重算的 `physical loss`。出现 `FAKE SOLUTION` 警告时以 `physical loss` 为准。
- 警告：`auto_check` 会大幅放缓含子结构模型的优化，MCMC 尤其明显。确信模型不会产生微像时设 `auto_check = 0`。

#### 4.5.j auto, hybrid, substructure

| `OPTIMIZER` | 作用 |
|---|---|
| `'auto'`（默认） | 自动选择：点源用 `hybrid`，有位置可动的子结构时用 `substructure`，延展源、流量比等用 DE |
| `'hybrid'` | 全局搜索，加上沿损失下降方向的精修 |
| `'substructure'` | 先扫描子结构的位置，再和主透镜一起拟合 |

- `hybrid` 和 `substructure` 需要 PyTorch，只支持 `sie`、`pow`、`pert`、`sers`、`anfw`、`nfw`、`point`、`king`，全部组件在同一红移，放大率按绝对值比较（`mag_type = 'abs'`、`abs_mag = True`）。
- 读取 `CMAES_MAXEVALS`、`CMAES_POPSIZE`、`CMAES_SEED` 和 `CMAES_STOP_AT_LOSS`（[4.5.d](#45d-cma-es)）。`auto` 自己定种群大小，`CMAES_MAXEVALS` 只作上限。
- 损失函数带分档或阈值时往往有多个局部最优，换几个 `CMAES_SEED` 比较。
- 参数多时一次拟合可能要十几分钟；设置 `CMAES_STOP_AT_LOSS` 可以在达标时提前结束。

### 4.6 Loss Function
v0.8版本之后支持自定义Loss Function

```python
######
Loss = chi2_pos + chi2_mag
######
```
- 围栏是单独成行的 6 个或更多 `#`，两行围栏之间是 Python 代码。
- 块内必须给 `Loss` 赋值，值越小越好。`fine_tuning` 三轮的损失分别写成给 `Loss_1`、`Loss_2`、`Loss_3` 赋值的块；一个块只定义一个。
- 可以用下表的变量、`np`、`math` 和 `abs`、`min`、`max`、`sum`、`len`、`range`、`float`、`int`、`round`、`sorted`、`zip`、`enumerate`、`any`、`all` 等内置函数；不能 `import`，不能使用带双下划线的名字。
- `Loss = INVALID` 使该候选作废；块内出错或结果不是有限数，候选同样作废。
- `missing_img_penalty` 的罚分在块外另加。

**点源拟合的变量：**

| 变量 | 含义 |
|---|---|
| `chi2_pos` | Σ (`delta_pos` / `obs_pos_sigma`)² |
| `chi2_mag` | Σ ((`pred_mag` − `obs_mag`) / `obs_mag_err`)²；`abs_mag = True` 时两边取绝对值 |
| `n_img`、`n_pred`、`n_missing` | 观测像数、匹配上的预测像数、两者之差 |
| `obs_pos_x`、`obs_pos_y` | 数组。观测像位置 [arcsec]，x 已按 `obs_x_flip` 取反，未减 `center_offset` |
| `obs_pos_sigma`、`obs_mag`、`obs_mag_err` | 数组。位置误差 [mas]、观测放大率（或流量比）及其误差 |
| `pred_pos_x`、`pred_pos_y`、`pred_mag` | 数组。与各观测像匹配的预测像位置（坐标同 `obs_pos_x`）和带符号的放大率；被 `auto_check` 检查过的像为 Σ\|μ\| |
| `mag_norm` | `mag_type = 'ratio'` 时当前候选的归一化系数 N；`'abs'` 时为 1 |
| `delta_pos`、`delta_x`、`delta_y` | 数组。预测与观测的距离及其 x、y 分量 [mas] |
| `chi2_pos_img`、`chi2_mag_img` | 数组。各像对 `chi2_pos`、`chi2_mag` 的贡献 |
| `matched` | 数组。各观测像是否匹配到预测像 |
| `obs_img1_mag`、`pred_img1_mag`、`delta_img1`、… | 上述数组的单像形式，像的编号从 1 开始：`obs_img<k>_pos_x`、`obs_img<k>_pos_y`、`obs_img<k>_pos_sigma`、`obs_img<k>_mag`、`obs_img<k>_mag_err`、`pred_img<k>_pos_x`、`pred_img<k>_pos_y`、`pred_img<k>_mag`、`delta_img<k>`、`delta_img<k>_x`、`delta_img<k>_y`、`chi2_pos_img<k>`、`chi2_mag_img<k>` |
| `<组件名>_<参数名>`、`<组件名>_z` | 当前候选的模型参数，如 `sie1_sigma`、`point1_mass` |
| `source_x`、`source_y`、`hubble` | 当前候选的源位置和 `hubble` |
| `penalty` | 对 `delta_pos > obs_pos_sigma` 的像求和 `LOSS_PENALTY_PL * delta_pos` |
| `mag_trend_raw`、`mag_trend` | Σ max(0, \|`pred_mag`\| − \|`obs_mag`\|)；`mag_trend = mag_trend_coef * mag_trend_raw` |
| `LOSS_COEF_A`、`LOSS_COEF_B`、`LOSS_PENALTY_PL`、`mag_trend_coef`、`abs_mag`、`mag_type`、`missing_img_penalty` | 同名键的值 |
| `INVALID` | 作废标记 |

数组的下标从 0 开始，顺序与观测数组相同；没有匹配到预测像的位置为 NaN。

`mag_type = 'ratio'` 时，`chi2_mag`、`chi2_mag_img`、`mag_trend_raw` 里的 `pred_mag` 都先乘 `mag_norm`；`pred_mag` 本身始终是模型的放大率。

**延展源拟合的变量：** `pos`、`flux`、`td`、`prior_pt`、`pixel`、`prior_ext`、`prior_lens`、`penalty`（glafic χ² 的各个分量：像位置、流量、时间延迟、点源先验、像素、延展源先验、透镜先验、越界罚项），`W_POS`、`W_FLUX`、`W_TD`、`W_EXT`、`W_PRIOR`（同名键的值，默认都是 1），`n_missing`、`missing_img_penalty`，以及上表中的模型参数变量、`np`、`math`、`INVALID`。

**示例：**

```python
######
# 位置超出 1σ 的部分，每 mas 罚 10
pen = 0.0
for i in range(n_img):
    if matched[i] and delta_pos[i] > obs_pos_sigma[i]:
        pen += 10 * (delta_pos[i] - obs_pos_sigma[i])
Loss = chi2_pos + chi2_mag + pen
######
```

```python
######
# 对模型参数加先验：sie1 的椭率 0.30 ± 0.05
Loss = chi2_pos + chi2_mag + ((sie1_e - 0.30) / 0.05) ** 2
######
```


**没有 `Loss` 块时**，按下面的顺序决定损失函数，日志的 `[loss] cost function: …` 一行给出实际来源：

1. 文件里写了 `LOSS_COEF_A`、`LOSS_COEF_B` 或 `LOSS_PENALTY_PL`（延展源为任一 `W_*` 键）：用下面的旧公式。
2. `.cost_functions.json` 中启用的预设（在 WebUI 中设置；依次在输入文件所在目录、其上一级目录和当前目录的 `InputFiles/` 中查找）。
3. 旧公式。

| | 旧公式 | 键的默认值 |
|---|---|---|
| 点源 | `Loss = LOSS_COEF_A * chi2_pos + LOSS_COEF_B * chi2_mag + penalty + mag_trend` | `LOSS_COEF_A = 4`、`LOSS_COEF_B = 1`、`LOSS_PENALTY_PL = 10000`、`mag_trend_coef = 0` |
| 延展源 | `Loss = W_POS * pos + W_FLUX * flux + W_TD * td + W_EXT * pixel + W_PRIOR * (prior_pt + prior_ext + prior_lens) + penalty` | 全部为 1 |

`fine_tuning` 下 `mag_trend_coef` 只在第 1 轮起作用。

内置预设：点源 `legacy`（旧公式）、`simple`（`chi2_pos + chi2_mag`）、`hinge`（上面第一个示例）；延展源 `legacy_ext`（旧公式）、`simple_ext`（各分量直接相加）。

Hint: 支持自定义Loss function的原理实际上是将区域内当做python进行解析。实际上可以通过Loss function对glade进行注入，来完成一些奇怪的事情。

### 4.7 glafic兼容

**直接使用。** glafic 输入文件可以用在任何需要 `.dat` 的地方：`--files model.input`、`glade.load_config(["model.input"])`、WebUI 的文件选择；可以与 `.dat` 一起选（例如另用一个 `.dat` 写优化设置）。它引用的观测文件（`readobs_point`）和先验文件（`parprior`）从同一目录读取。GLADE 在内存中按下表转换，无法转换的内容逐条作为警告打印。

**转换成文件。**

```bash
# glafic → GLADE：生成 <名>_model.dat 和 <名>_obs.dat
python -m core.translate.cli to-glade model.input -o InputFiles/imported

# GLADE → glafic：生成 run_model.input、run_obs.dat、run_prior.dat
python -m core.translate.cli to-glafic a.dat b.dat -o exported/run
```

| `to-glade` 选项 | 含义 |
|---|---|
| `-o 目录` | 输出目录，默认当前目录 |
| `--obs 文件`、`--prior 文件` | 指定观测文件、先验文件，默认用输入文件里引用的 |
| `--lock` | 自由参数写成固定数值，而不是 `{lo, hi}` |

`to-glafic` 的 `-o` 是输出路径前缀。

**glafic → GLADE 的对应关系：**

| glafic | GLADE |
|---|---|
| `lens` 行 | 组件元组，参数顺序不变，名字为 `<模型><序号>` |
| 第一个有观测数据的 `point` 行 | `source_z`、`source_x`、`source_y` |
| `start_setopt` 中标为 1 的参数 | `{lo, hi}`，依次取自：先验文件的 `range` 行；`gauss` 行的均值 ± 5σ；以原值为中心的默认窗口 |
| `match … 1.0 0.0` | 自定义变量 `tie<n>_<参数>` |
| `gauss` 先验、软 `match` | `Loss` 块中的项 |
| χ² | `Loss` 块：`chi2_pos` 加流量项。`chi2_usemag 0`（流量比）时流量项为 `chi2_mag`，并在观测数组旁写入 `mag_type = 'ratio'`；`-1`（放大率）时为 `chi2_mag`；`1`（星等）时在块内直接写出星等项 |
| `chi2_checknimg 1` / `0` | `center_image_ignore = True` 与 `ignore_center_mag = 0.0` / `center_image_ignore = False` |
| 观测文件 | 四个观测数组（arcsec 换成 mas），`center_offset_x = center_offset_y = 0`，`obs_x_flip = False`；误差为 0 的量写成 `1e30`，不参与计分 |
| `extend` 行、`readobs_extend` | 延展源组件与 `extended_file` 等键；文件只保留文件名，需与 `.dat` 放在同一目录 |

默认窗口：位置 ± 0.25 R（源位置 ± 0.5 R，R 为最大像间距的一半）；角度 ± 90°；椭率 0 – 0.8；质量、剪切、会聚上下各 10 倍；速度弥散、爱因斯坦半径上下各 2 倍；半径、聚集度、指数上下各 3 倍；红移 ± 20%。

不转换、只给出提示的内容：点源的时间延迟、第二个及以后的点源、`mapprior`、比例不为 1 的 `match`、`chi2_splane 1`、延展源的 PSF、`reset_*` 与 `mv_*` 命令。

**GLADE → glafic 的对应关系：**

| GLADE | glafic |
|---|---|
| `{lo, hi}` | 起始值取区间中点（对数搜索的参数取几何平均），在 `start_setopt` 中标为自由，区间写成先验文件的 `range` 行 |
| 自定义 `{lo, hi}` 变量 | 先验文件的 `match` 行 |
| `hubble = {lo, hi}` | `hvary 1` 加 `range` 行 |
| 观测数组 | `readobs_point` 文件。流量列为数值的绝对值，`1e30` 的误差写成 0；宇称列取 `obs_parity_list`，没有该键而 `abs_mag = False` 时取数值的符号，其余情况为 0 |
| `mag_type` | `chi2_usemag`：`'abs'` 写成 `-1`，`'ratio'` 写成 `0` |
| `OUTPUT_PREFIX` | `prefix` |

损失函数块和 4.5 的其余各键不导出。导出的文件可直接运行：`glafic run_model.input`。

Python 中的 glafic 接口见 [3.3](#33-方法三python库引用)。

### 4.8 实用功能

#### 4.8.a 注释 #

`#` 到行尾是注释，可以跟在语句后面，也可以写在跨行语句的中间。引号内的 `#` 不是注释。

单独成行的 6 个或更多 `#` 是损失函数块的围栏，不能当分隔线用。

#### 4.8.b 参数上下界 {}

`{lo, hi}` 表示该参数参与优化，搜索范围为 [lo, hi]；直接写数值表示固定。

```python
source_x = {-0.3, 0.3}                                   # 优化
source_y = 0.08                                          # 固定
'sie1': (1, 'sie', lens_z, {150, 350}, 0.0, 0.0, {0.0, 0.6}, 30.0, 0.0)
```

- 只能用于 `source_x`、`source_y`、`hubble`、组件元组里的 z 和各参数、自定义变量。写在其他键上不会被优化。
- 必须正好两个值。两个值顺序写反会自动交换。
- `{v, v}` 报错；要固定就直接写 `v`。
- 对数搜索的参数（[4.4](#44-lens) 表中的粗体）两端都必须大于 0，写物理值：`{1e6, 1e9}`。
- 同一区间也是 MCMC 的先验范围。

#### 4.8.c List []

列表用于观测数组，可以嵌套、跨行，元素可以是数值、算式或前面已定义的数值名字：

```python
s = 1.0
obs_pos_sigma_mas_list = [s, s, 2 * s, s + 0.5]
obs_positions_mas_list = [[ 434.85, -938.48], [-1038.57, -373.85],
                          [-1015.85, 298.83], [  783.32, 1050.94]]
```

在组件元组里可以引用列表元素：

| 写法 | 得到的值 |
|---|---|
| `img1_x`、`img1_y` | 第 1 个观测像在透镜坐标中的位置 [arcsec]，编号从 1 开始 |
| `obs_positions_mas_list[0][0]`、`obs_positions_mas_list[0][1]` | 同上，下标从 0 开始 |
| `obs_magnifications_list[0]` 等其他数组 | 文件中写的原始数值 |

#### 4.8.d 自定义变量

名字不是内置键的赋值语句定义一个变量，供组件元组引用。

```python
re_star = 0.39                # 固定变量：引用处代入这个数值
lens_x  = {-0.1, 0.1}         # {lo, hi} 变量：所有引用处共用同一个搜索维度
lens_y  = {-0.1, 0.1}
'sers1': (1l, 'sers', lens_z, {1e9, 1e12}, lens_x, lens_y, {0.0, 0.5}, {0, 180}, re_star, 1.0)
'anfw1': (2l, 'anfw', lens_z, {1e10, 1e13}, lens_x, lens_y, {0.0, 0.5}, {0, 180}, {1, 30})
```

- `{lo, hi}` 变量拟合出的值对所有引用它的参数相同，在结果中以变量名出现一次。
- `{lo, hi}` 变量只能在组件元组里引用，且不能同时用于对数搜索的参数和普通参数。
- 定义了但没有被引用的 `{lo, hi}` 变量不参与优化，并给出警告。
- 内置键里的固定数值（`lens_z`、`source_z` 等）同样可以引用。
- 拼错的键名会被当成自定义变量，不报错。
- `Loss`、`Loss_1`、`Loss_2`、`Loss_3` 和所有内置键名不能用作变量名。

#### 4.8.e 文件中二元运算

支持 `+`、`-`、`*`、`/`、`**`、括号和负号，可用于赋值语句的右侧、列表元素、组件参数和 `{lo, hi}` 的两端。不支持函数调用。

```python
re_star = 0.3 + 0.09
half    = re_star / 2
'point1': (3s, 'point', lens_z, {1e6, 1e9},
           {img4_x - 0.15, img4_x + 0.15}, {img4_y - 0.15, img4_y + 0.15})
```

- 赋值语句的右侧只能引用同一文件中写在它前面的数值。
- 含 `img1_x`、`obs_positions_mas_list[0][0]` 这类观测引用的算式只能写在组件元组里，与之运算的常数单位是 arcsec。

#### 4.8.f 其他写法

| 写法 | 含义 |
|---|---|
| `True`、`False` | 布尔值，也可写 `1`、`0` |
| `'text'`、`"text"` | 字符串（算法名、文件路径、输出前缀） |
| `xmin, ymin = -2.5, -2.5` | 一行给多个键赋值 |
| 未闭合的 `(`、`[`、`{` | 语句延续到下一行 |
| `$float`、`$int`、`$str`、`$float{lower, upper}` | WebUI 模板插入的占位符，运行前必须换成实际的值 |

#### 4.8.g 多文件

一次运行可以选多个文件，合并规则：

- 每个名字只能在其中一个文件里赋值。
- 组件按文件的选择顺序排列并从 1 重新编号。
- 组件元组可以引用其他文件里定义的名字。
- 所有文件都没有写的键取默认值，使用了哪些默认值列在日志的 `[defaults]` 一行。

#### 4.8.h 单位 UnitSetting

```python
UnitSetting = 'myunits'
```

读取 `myunits.units.json`，依次在输入文件所在目录、其上一级目录和 `InputFiles/` 中查找：

```json
{"format": "glade-units-v1",
 "units": {"mass": "msun", "obs_pos": "arcsec", "comp_pos": "arcsec", "src_pos": "arcsec"}}
```

| 类别 | 可选单位（前者为默认） | 作用于 |
|---|---|---|
| `mass` | `hinv_msun`、`msun` | 组件的质量参数；选 `msun` 时 `hubble` 必须是固定数值 |
| `obs_pos` | `mas`、`arcsec` | `obs_positions_mas_list`、`obs_pos_sigma_mas_list` |
| `comp_pos` | `arcsec`、`mas` | 组件的位置和半径类参数 |
| `src_pos` | `arcsec`、`mas` | `source_x`、`source_y` |

- 其余量的单位固定：速度弥散 km/s，角度为度，`xmin` 等网格键和 `center_offset_x/y` 为 arcsec，时间延迟为天。
- 自定义变量的单位由引用它的参数决定。
- `imgN_x` 这类观测引用始终是透镜坐标中的 arcsec 值。
- 输出文件（`best_params.txt`、`glade_output_*.dat` 等）一律使用默认单位。
