# 万物成形 · 褶皱

核桃仁为什么长得像大脑？从这个问题出发，我们剥掉核桃壳，去看木耳和绣球菌，再回到皮层、花边与一把非欧的尺子。

这是《万物成形 · 褶皱》四章的作者稿仓库 [LoveDaisy/folds-notes](https://github.com/LoveDaisy/folds-notes)，正式系列地址为 [Wonderloom · 万物成形 · 褶皱](https://wonderloom.space/writing/folds/)，由 Wonderloom 首发并单向导入。下载本仓并取回 Git LFS 图片后，可以在支持 Markdown 与 LaTeX 数学的阅读器中读完四章。

| 章 | 正文 | 状态 |
| --- | --- | --- |
| 一 | [把核桃壳剥早一点](01-beyond-shells/把核桃壳剥早一点.md) | 正式稿 |
| 二 | [谁在选尺度？](02-who-picks-the-scale/谁在选尺度？.md) | 正式稿 |
| 三 | [长到撞上自己](03-meeting-itself/长到撞上自己.md) | 正式稿 |
| 四 | [把生长写成一把非欧尺子](04-non-euclidean-ruler/把生长写成一把非欧尺子.md) | 正式稿 |

[故事画廊](https://lovedaisy.github.io/folds/web/story/?from=wonderloom#top)可以拖动比较核桃仁与大脑，观看短片；[实验台](https://lovedaisy.github.io/folds/web/grow/?from=wonderloom#scene=fork&compare=1&frame=5&trace=1)可以在同一材料位置比较宽带与窄边生长。正文的实验链接直达所讨论的条件；短片需要联网，静图与全文均在本仓。

研究代码、模型合同和证据在独立的 [LoveDaisy/folds](https://github.com/LoveDaisy/folds) 仓库。可从[研究总览](https://github.com/LoveDaisy/folds/blob/first-edition/docs/ROUND2.md)、[自然现象资料](https://github.com/LoveDaisy/folds/blob/first-edition/docs/NATURE.md)继续阅读。文章引用的文档与数据固定到永久公开标签 `first-edition`；本仓的[资源清单](img/manifest.json)分别记录配图的本地迁入快照、公开图源与 SHA-256。

## 取回图片

图片通过 Git LFS 保存，普通源码 ZIP 可能只包含指针。安装 Git LFS 后：

```sh
git clone https://github.com/LoveDaisy/folds-notes.git
cd folds-notes
git lfs install --local
git lfs pull
git lfs fsck
```

`img/` 共享 33 张正文静图，其中 2 张为带署名的 CC 实拍。来源、许可和缩放说明见[图像署名](img/README.md)。其余图像为作者的数学制图或计算机模拟；渲染外观、生长输入与计算结果的区别在正文中说明。本仓未对正文、作者图片或代码新增许可，第三方照片沿用各自已有许可。

## 文章制图

[code/](code/README.md) 收录三份文章制图脚本，可重画 11 张二维图、导出与合成 5 张三维图。它们读取独立研究仓的存档数据，不在这里运行研究求解；故事画廊图像与照片不由这三份脚本生成。依赖、字体、输入版本与分步命令见脚本说明。
