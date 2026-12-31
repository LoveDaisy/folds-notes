# 文章制图

这三份脚本来自研究仓 `LoveDaisy/folds` 中本系列的制图源。迁入时保留绘图、数据选择、相机、材质与数值算法，调整命令入口、字体选择和输出路径。研究数据输入固定到公开仓 [LoveDaisy/folds 的 `first-edition` 标签](https://github.com/LoveDaisy/folds/tree/first-edition)；请使用该标签的独立研究检出，按研究仓说明取回数据。配图的原迁入快照身份见 [img/manifest.json](../img/manifest.json)，它只记录本地历史，不是公开仓的可检出提交。此处不包含求解器、原始网格、视频或渲染中间帧。

## 环境与输入

Python 3.12，NumPy、SciPy、Matplotlib、Pillow；可在自己选择的独立环境中安装：

```sh
python -m pip install -r code/requirements.txt
```

三维渲染另需 Blender 4.5 的 Python、`bpy` 与 Cycles；无需将 `bpy` 装进普通 Python。CUDA / OptiX 可加速，`--device cpu` 可用但很慢。默认渲染 112 samples，图像质感与硬件、Blender 版本、字体和库版本有关，不承诺像素一致。

二维默认使用 Songti SC / Hiragino / PingFang 等字体，回退到 DejaVu；缺中文字体会缺字。其他系统可安装自己有使用权的 CJK 字体，并以 `--serif-family`、`--sans-family` 指定 Matplotlib 字体族。三维排版默认用 macOS 的 Songti / PingFang TTC，可用 `--serif-font`、`--sans-font` 指定 TTF/OTF/TTC 文件。单字体文件用首个字面；字体不随仓分发。更换字体后须人工检查文字宽度、图例和遮挡。

先在本仓之外检出公开研究数据：

```sh
git clone --branch first-edition --single-branch https://github.com/LoveDaisy/folds.git folds-first-edition
```

以下用 `$FOLDS_CHECKOUT` 指代上述 `folds-first-edition` 目录的绝对路径，`$FIGURE_RUN` 指代自己选定的可写工作目录。输出子目录必须尚不存在，且在研究检出之外；默认不写入正式 `img/`。研究数据只读，生成图需审阅后再手动替换正式图。

## 二维（11 张）

```sh
python code/make_series_2d.py --out-dir "$FIGURE_RUN/2d" --folds-root "$FOLDS_CHECKOUT"
# 无研究数据也可单独画解析示意图：
python code/make_series_2d.py --only ep3_sampling_sine --out-dir "$FIGURE_RUN/sampling"
```

| 输出 | 输入 |
| --- | --- |
| `ep1_paper_folds.png`, `ep1_koch_wall.png` | 解析几何 |
| `ep2_ring_reach.png`, `ep2_photocopier_wire.png`, `ep2_soft_core_photocopier.png` | 解析几何、积分与缩放示意 |
| `ep2_fork_sections.png` | `experiments/fork/data/v1/index.json` 及 `runs/{edge,broad}/history.npz` |
| `ep3_sampling_sine.png` | 解析采样示意 |
| `ep4_ring_ruler.png` | `experiments/ring/data/v1/runs/map-b50u-s7/history.npz` |
| `ep4_orange_saddle.png`, `ep4_hyperbolic_cloth.png`, `ep4_brain_cubes.png` | 解析几何与生长拼合示意 |

`--only` 接收去掉扩展名的图名。只有 fork 截面与 ring 尺子依赖研究数据，默认全画需要数据。

## 三维（5 张）

先导出存档网格和解析曲面，再用 Blender 渲染无字透明 PNG，最后排版合成 WebP：

```sh
python code/compose_series_3d.py --export --folds-root "$FOLDS_CHECKOUT" \
  --staging-dir "$FIGURE_RUN/export"
blender --background --python code/render_series_3d.py -- \
  --manifest "$FIGURE_RUN/export/manifest.json" --out-dir "$FIGURE_RUN/raw" \
  --samples 112 --device cuda
python code/compose_series_3d.py --compose --folds-root "$FOLDS_CHECKOUT" \
  --raw-dir "$FIGURE_RUN/raw" --out-dir "$FIGURE_RUN/3d"
```

| 输出组 | 只读数据输入 |
| --- | --- |
| `ep2_restarts.webp` | `data/results/v1/legacy/beta-0.0002/history.npz`、`data/results/v1/diagnosis/restart-0.0002-0.03/history.npz` |
| `ep2_seeds.webp` | `experiments/ring/data/v1/runs/map-b{50u,200u,800u}-s{7,19,41}/history.npz` |
| `ep2_fork_grid.webp` | `experiments/fork/data/v1/runs/{edge,broad}/history.npz` |
| `ep3_refinement_detail.webp` | `experiments/overfold/data/v3/narrow/history.npz`、`experiments/refinement/data/v1/narrow/history.npz` |
| `ep4_curvature_trio.webp` | 解析柱面、球面与马鞍面，不读研究存档 |

`--export` 总是导出全部五组。Blender 的 `--only-group ep2_fork_grid` 可只渲染一组，但仍需完整 manifest；合成时对应 `--only ep2_fork_grid`。只有重启图的合成还需读 NPZ 画高度曲线，其余单组合成可省 `--folds-root`。每次使用新的 raw / out 目录；单组重画不要覆盖旧结果。

OBJ 导出保留存档坐标，渲染使用统一 XYZ 尺度和分组共同相机；渲染用的细分、薄厚和光照仅用于外观。科学比较请回到原坐标、数值记录和正文限定，不以渲染后的圆滑程度代替收敛或接触证明。

## 轻量检查

```sh
python code/make_series_2d.py --help
python code/compose_series_3d.py --help
```

帮助与脚本导入不创建输出目录。语法检查可用 Python `ast.parse`，单张二维采样图可作短时冒烟；全量研究复算、三维批量渲染和科学 / 浏览器套件另由 Owner 验收。正式图片不会在运行脚本时自动更新。
