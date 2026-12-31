# 图像来源与署名

本目录包含正文引用的 33 张不同静图。完整文件名、尺寸、格式、字节数、SHA-256 与图源身份见 [manifest.json](manifest.json)。文章制图 16 张、故事模拟静图 15 张、实拍 2 张；所有图像均通过 Git LFS 保存。影片与研究附图仅在正文外链，不在本目录重复保存。

清单中的 `importSnapshot` 与 `importSourcePath` 保留原本地研究快照的提交身份及路径，不能据此在公开仓检出。`publicResearch` 指定公开研究仓及永久标签 `first-edition`；15 张故事静图的 `publicSourcePath` 指向该标签内的同字节图源。16 张文章制图和 2 张实拍不在公开研究仓中，其 `publicSourcePath` 为 `null`，正式图片从本作者仓的 `img/` 取回；研究数据输入仍见 [code/README.md](../code/README.md)。

## CC 实拍

| 本地文件 | 原图与来源页 | 摄影署名 | 许可与修改 |
| --- | --- | --- | --- |
| [photo_auricularia_wood_ear.jpg](photo_auricularia_wood_ear.jpg) | [枯枝上的黑木耳](https://commons.wikimedia.org/wiki/File:Echt_judasoor_%28Auricularia_auricula-judae%29_Familie_Auriculariaceae_op_een_dode_tak_03.jpg) | Dominicus Johannes Bergsma / Wikimedia Commons | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0)；沿用研究仓已缩放到 1600×1067 的 JPEG 副本，源图为 5184×3456。本次仅改路径，未再修改画面。 |
| [photo_sparassis_crispa.jpg](photo_sparassis_crispa.jpg) | [松树脚下的绣球菌](https://commons.wikimedia.org/wiki/File:2025-11-04_D500-1685_Achim_Lammerts_Sparassis-crispa.jpg) | © Achim Lammerts (Syntaxys) / Wikimedia Commons | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0)；沿用研究仓已缩放到 1600×1067 的 JPEG 副本，源图为 5566×3710。本次仅改路径，未再修改画面。 |

副本沿用研究仓既有文件字节，已无内嵌 EXIF/IPTC/XMP；摄影者、版权、来源和许可信息在本页及正文保留。再次分发请随图保留这些信息与修改说明。许可只适用于相应照片，不表示摄影者认可本系列的模型或结论。

## 作者制图与模拟

`ep*.png` / `ep*.webp` 为作者的数学图解或存档数据制图；生成源及数据条件见 [code/README.md](../code/README.md)。`wood-ear-*`、`sparassis-*`、`collision-compare`、`walnut-*`、`brain-*` 为故事画廊的计算机模拟成图。它们的自然形态启发、指定输入和计算结果须按正文区分；光照、材质、画面厚度不作为实测物性。

本仓未给正文、作者图片或脚本新增许可。两张第三方实拍各自适用上表所列的 CC BY-SA 4.0。
