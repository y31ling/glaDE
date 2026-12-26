# GLADE WebUI 使用指南

[找像](#1-找像) 运行任务、看结果 · [编辑器](#2-编辑器) 写输入文件、设单位和损失函数 · [Clave](#3-clave) 拖动光源和透镜、看成像

在 GLADE 根目录运行 `./run_webui.sh`，打开 <http://localhost:6017>。点 **EN** 切中文，点月亮或太阳换主题。[安装说明](GLADE_Manual_zh.md#2-安装更新与卸载) · [English](WebUI_Guide_en.md)

## 1 找像

![找像页的后端栏、文件栏、运行栏和终端结果区](assets/webui_result_zh.webp)

### ① 运行设置

点风扇图标，第一行切换 **Auto / Manual**。默认选择 **Auto FIT**。勾选输入后可预览设备、方法、种群和网格。点 **保存** 回到终端，浏览器会记住选择。[自动选择的算法](GLADE_Manual_zh.md#45j-auto-hybrid-substructure)

![Auto FIT 的任务选择与运行预览](assets/webui_auto_zh.webp)

- **Auto FIT** 搜索最低 Loss。位置可动的子晕会触发位置扫描。固定模型自动转到 **VERIFY** 复核。
- **REFINE** 在原范围内精修。左边选原始输入，再导入固定的 `.dat`、最佳参数或 JSON，也可以点“使用上次结果”。主透镜中心偏移上限按需填写，单位 mas。
- **SHAPE**（开发中）默认显示全参数角图，也可指定一维或二维扫描。“打开已存 SHAPE”可直接读取 NPZ 和旧 JSON。**FEASIBILITY** 找到首个满足 q 上限的解就停止，默认 q ≤ 3。
- **Manual** 自选 [CPU 或 GPU](GLADE_Manual_zh.md#45f-cpu-or-gpu)、计算像、优化或仅 MCMC。优化可选 DE、BIPOP-CMA-ES、jSO、混合搜索和子结构搜索。[amoeba](GLADE_Manual_zh.md#45b-amoeba) 仅限 CPU。要在拟合后采样，设 [`MCMC_ENABLED = True`](GLADE_Manual_zh.md#45g-mcmc)。

### ② 文件栏

这里列出 `InputFiles/` 下的文件。列表为空时，去 **编辑器** 新建文件，或把文件放进这个目录再点 **⟳**。

勾选多个 `.dat` 会按勾选顺序[合并成一次任务](GLADE_Manual_zh.md#48g-多文件)，同名变量只能赋值一次。也可以直接选 [glafic 的 `.input`](GLADE_Manual_zh.md#47-glafic兼容)，它引用的观测和先验文件放在同目录，不用另勾。用 amoeba 时，`.input` 和 `.dat` 分开运行。

### ③ 运行栏

- **运行** 新建任务。先核对左边的文件名。若弹出默认值清单，检查后点 **确认**。配置报错时，回编辑器修改并保存。
- **恢复运行…** 列出有[断点](GLADE_Manual_zh.md#45a-通用)的未完成任务。按任务号点 **恢复**，沿用原来的输入、后端和输出目录。改了观测、参数范围或损失函数，应新建任务。

### ④ 终端与结果

标题栏显示任务号和状态。标有 **临时结果** 的图还会更新。等状态变成 **完成**，再看点源图中的位置偏差、放大率和像面分布。结果上方若有提示条，说明没有找到合格的模型，图中是最接近的候选，或者这个解是[病态解](GLADE_Manual_zh.md#输出目录)。MCMC 运行还会显示角图和迹线图。

结果区可下载运行方案、参数和模型。[`runs/<任务号>/`](GLADE_Manual_zh.md#输出目录) 另存 `job.log` 和 `best_params.txt`。SHAPE 保存 `shape.npz`，有解时可打开交互角图或下载离线 HTML。

## 2 编辑器

左侧三个图标从上到下是 **资源管理器、模板、设置**。右侧编辑区显示当前打开的文件。

![编辑器的三个侧栏入口、文件右键菜单和编辑区](assets/webui_edit_zh.webp)

### ① 资源管理器

单击文件打开。栏顶的 **＋** 新建文件，文件夹图标新建目录，**⟳** 刷新列表。要在子目录里新建，右键点该目录。

右键点文件可以复制、粘贴、改名或删除。下面三项都读取你右键点击的**单个已保存文件**。

| 右键菜单 | 作用 |
|---|---|
| 导入 glafic → glade | 把 `.input` 转成模型和观测 `.dat`。查看弹窗里哪些内容未能转换。 |
| 导出 glade → glafic | 生成 `.input` 及配套文件。有自由参数时会一并写出优化设置。[转换规则](GLADE_Manual_zh.md#47-glafic兼容) |
| 导入到 Clave | 用文件里的光源和透镜替换当前场景。参数范围会取代表值。 |

### ② 模板

打开文件，点模板条目即可在光标处插入或替换选区。把 `$float`、`$int` 等[占位符](GLADE_Manual_zh.md#48f-其他写法)换成实际值。

![模板栏的七组条目和插入编辑区的 Images Data 片段](assets/webui_snippets_zh.webp)

| 模板组 | 插入的内容 |
|---|---|
| OBS DATA | [Images Data](GLADE_Manual_zh.md#43-image-data) 填点源和观测，[Constants](GLADE_Manual_zh.md#42-constants) 设宇宙学和网格，Extend_images 填延展像数据。 |
| Source | 单独插入点源。用了 Images Data 就不必重复插入。 |
| Lens / Sub-structure | 添加主透镜或子结构。[各模型参数顺序](GLADE_Manual_zh.md#44-lens) |
| Extend Source | 添加延展源的亮度分布模型。 |
| Algorithm parameters | 插入[优化算法](GLADE_Manual_zh.md#45-optimization)、分阶段拟合或绘图设置。算法模板自带损失函数块。 |
| MCMC | 插入[采样设置](GLADE_Manual_zh.md#45g-mcmc)。 |

### ③ 设置

#### 单位设置

在 **配置** 里选已有方案，或改好单位后填 **另存为**，点 **保存**。图中把观测位置的单位改成了角秒，方案名为 `sky`。

![单位设置中可选的四类单位和另存为输入框](assets/webui_units_zh.webp)

新插入的 **Images Data** 模板会带上 `UnitSetting = 'sky'`。已有文件要手动加这一行，并核对数值。切换方案不会自动换算原数据。[各项单位与适用范围](GLADE_Manual_zh.md#48h-单位-unitsetting)

#### 损失函数

先保存当前 `.dat`，让窗口读到最新的模型和像数。右栏选预设或点 **＋** 新建，中间上方查可用变量，下方写公式。

![损失函数窗口的变量表、公式编辑区、预设栏及校验结果](assets/webui_loss_zh.webp)

**写入变量** 通常选 `Loss`。[分阶段拟合](GLADE_Manual_zh.md#45h-fine_tuning-实验性功能) 的三轮分别用 `Loss_1`、`Loss_2`、`Loss_3`。

填好预设名，点 **校验** 试算。窗口里的 **保存** 会启用预设，并在打开的文件中插入或替换对应的公式块。**回到编辑区再点一次保存**，才会写入磁盘。没打开文件时，只保存并启用预设。[公式写法与优先级](GLADE_Manual_zh.md#46-loss-function)

### ④ 编辑区

顶部标签切换文件，**●** 表示有未保存的修改。右下角 **保存** 写入当前文件。标签上的 **×** 只关标签，左下角 **删除** 会删除磁盘文件。

输入数值即可固定参数，用 `{下限, 上限}` 让优化器搜索。[输入文件语法](GLADE_Manual_zh.md#4-inputfile语法格式) · [完整示例](GLADE_Manual_zh.md#41-完整示例)

## 3 Clave

左栏管理光源和透镜，右侧看成像。可从空白画布开始，或在编辑器中右键点模型文件，选 **导入到 Clave**。

![Clave 的顶栏、光源栏、透镜栏、像列表、画布和底部导出按钮](assets/webui_clave_zh.webp)

### ① 顶栏

- **CPU / GPU** 只影响 Clave。若启动时显示 `Mock mode`，说明 glafic 未加载，CPU 只返回演示数据。
- **齿轮** 调整找像网格。要分开很近的像，可减小 `pix_poi` 或增大 `maxlev`，再点 **应用**。[网格参数](GLADE_Manual_zh.md#42-constants)
- **实时模式** 下拖动物体会自动重算。切到 **稳定模式** 后，拖完点左下角 **计算像位置**，等顶栏显示 **完成** 再导出。

### ② 光源栏

点 **添加光源**，填写点源红移和位置 `x, y`（角秒）。蓝星表示光源。多个光源可以拖动排序，排在第一位的光源用于导出。[光源坐标](GLADE_Manual_zh.md#43-image-data)

### ③ 透镜栏

点 **添加透镜**，搜索并选择模型，填写[模型参数](GLADE_Manual_zh.md#44-lens)。光源和透镜都可以切到文本输入。单击条目选中，双击修改。鼠标悬停时，拖 **≡** 排序，点锁防止误拖，点 **×** 移除。

### ④ 像列表

至少有一个光源和一个透镜后，这里会列出预测像的位置（角秒）和带符号的放大率 μ。列表只读，图中橙星的编号与左栏对应。

### ⑤ 画布

选中左栏条目后，拖蓝星移动光源，拖彩色十字移动透镜。也可以按住 **Alt** 直接拖动。选中透镜后，拖圆形手柄调整位置角。拖空白处平移，滚轮缩放。缩放只改变视野。

### ⑥ 导出到 GLADE

点左下角 **导出到 GLADE**，再去编辑器点 **⟳**，打开 `InputFiles/clave_*.dat`。导出文件只使用第一个光源，其他光源写在注释里。参数均已固定，观测栏填的是模拟像和占位误差。拟合真实数据前，换成自己的观测和误差，再给自由参数写上范围。
