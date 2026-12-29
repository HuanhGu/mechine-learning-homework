---
name: readme-to-latex-report
description: Convert a project README or Markdown experiment notes into a polished Chinese LaTeX report (report.tex) and compile it to PDF. Use whenever the user asks to turn a README into a LaTeX/PDF report, write or reformat an experiment/lab report, create or edit report.tex, compile a .tex report to PDF, or adjust report layout such as page numbers, headers, section heading alignment, figures, or tables. Works without sudo using Tectonic and handles Chinese fonts, figures, and booktabs tables.
---

# README → LaTeX 实验报告

把项目的 `README.md`（或等价的实验笔记）整理成结构完整的中文 LaTeX 实验报告，并编译为 PDF。

## 工作流程

1. **先读源材料与已有文件**
   - 完整阅读目标项目的 `README.md`；如已有 `report.tex`，先读它，保留用户可能改过的题目、作者、学号、日期和已修正的措辞。
   - 检查 README 中引用的图片（如 `results/figures/*.png`）和表格是否真实存在；实验数字以 README / `results/` 下的 JSON 与 CSV 为准，不要编造或改动。
   - 图通常已经生成好（双面板对比图宽约 13×4.8 英寸，混淆矩阵较窄）。在 LaTeX 中对比图用 `width=0.95\linewidth`，混淆矩阵约 `0.68\linewidth`。

2. **检查 LaTeX 工具链**
   - 优先使用本机 Tectonic：`command -v tectonic || test -x ~/.local/bin/tectonic`。
   - 若不存在，下载单文件静态二进制到用户目录，不需要 sudo：
     ```bash
     mkdir -p ~/.local/bin /tmp/tectonic_dl
     curl -sSL -o /tmp/tectonic_dl/tectonic.tar.gz \
       "https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%400.17.0/tectonic-0.17.0-x86_64-unknown-linux-musl.tar.gz"
     tar -xzf /tmp/tectonic_dl/tectonic.tar.gz -C /tmp/tectonic_dl
     install -m 755 /tmp/tectonic_dl/tectonic ~/.local/bin/tectonic
     ~/.local/bin/tectonic --version
     ```
   - Tectonic 首次编译会联网下载 TeX 宏包与字体（给命令 300 秒以上超时）。不要用 `apt install`；环境通常没有 sudo。

3. **生成 `report.tex`**
   - 在项目目录下创建 `report.tex`。可复制 `assets/report-template.tex` 的导言区与骨架后改写内容。
   - 中文使用 `ctexart` + Fandol 字体，Tectonic 下开箱即用，避免依赖系统字体：
     ```latex
     \documentclass[UTF8,a4paper,11pt,fontset=fandol]{ctexart}
     ```
   - 推荐导言区（详见模板）：`geometry`、`graphicx`、`booktabs`、`amsmath,amssymb`、`float`、`caption`、`xcolor`、`listings`、`array`、`hyperref`。
   - **本用户固定的版式要求**：
     - 页码居中放在页面最下方，删除页眉：
       ```latex
       \pagestyle{plain}
       ```
     - 一级、二级、三级标题一律左对齐，不要居中：
       ```latex
       \ctexset{
         section/format = {\raggedright\Large\bfseries},
         subsection/format = {\raggedright\large\bfseries},
         subsubsection/format = {\raggedright\normalsize\bfseries}
       }
       ```
     - 标题页放标题、作者、日期、摘要；摘要后 `\newpage`，目录单独起页，目录后再 `\newpage` 开始正文。
   - 报告结构建议：任务与完成情况（要求对应表）→ 项目结构与运行方式 → 数据/方法 → NumPy 实现公式 → 梯度检验 → 验证集实验 → 最终测试结果 → 结论与局限性 → 复现实验。
   - 表格用 `booktabs`（`\toprule/\midrule/\bottomrule`）、`[H]`、`\small`；数字多时可用 `\centering` 并控制列宽避免溢出。
   - 公式用 `equation`/`align`；正文中文，公式符号用数学模式（如 `$\beta_1$`、`$\lambda_2$`）。
   - 代码/目录树用 `lstlisting`，内部只放 ASCII（不要用 `├──` 等 Unicode 制表符，改用 `|--`/`` `-- ``）；正文和表格中的下划线、百分号等要转义（`\_`、`\%`），文件名放 `\texttt{...}`。
   - 所有实验结论必须与源 README/结果一致，不要引入源材料没有的数据或结论。若源材料提到 `--flag`，用 `\texttt{--flag}` / `\texttt{--flag value}` 表示。

4. **编译**
   ```bash
   cd <project_dir>
   ~/.local/bin/tectonic report.tex
   ```
   - 退出码必须为 0，生成 `report.pdf`。
   - Tectonic 会自动重跑以更新目录与交叉引用；若用其他引擎则运行两遍。
   - 修复引擎报告的 warning：`Overfull \hbox` 优先处理（长串 `\texttt` 拆成 `itemize`；表格列用 `>{\raggedright\arraybackslash}p{...}`；全文加 `\setlength{\emergencystretch}{2em}`）。目标是无 warning 或仅有可接受的轻微 underfull。

5. **校验产物**
   - 用 skill 自带脚本快速检查图片路径、占位符和 PDF：
     ```bash
     python <skill_dir>/scripts/check_report.py report.tex report.pdf
     ```
   - 或手动：
     - 检查 README/tex 中所有 `\includegraphics{...}` 路径存在；
     - 用 PyMuPDF 检查页数、提取文本确认无 `??`/`undefined`/未替换占位符；
     - 渲染 1–2 页 PNG 目视检查标题、页码、页眉、表格是否溢出。例：
       ```python
       import pymupdf
       doc = pymupdf.open("report.pdf")
       print(doc.page_count)
       doc[2].get_pixmap(dpi=100).save("/tmp/page3.png")
       ```
   - 若用户要求“检查/修改版式”，改动后必须重新编译并用渲染图确认：无页眉、页码底部居中、各级标题左对齐。

6. **收尾**
   - 如项目 `README.md` 存在，可在开头加一句指向 `report.tex` / `report.pdf` 的说明（除非用户不希望改 README）。
   - 最终回复给出 `report.tex` 与 `report.pdf` 路径、页数/大小、编译命令，以及已做的版式或内容调整。

## 常见问题速查

| 现象 | 处理 |
| --- | --- |
| 中文不显示或字体报错 | 使用 `ctexart` + `fontset=fandol` |
| 页眉仍有章节名+页码 | 检查并只保留 `\pagestyle{plain}`；删除 `fancyhdr`/`headings` 设置 |
| 页码在右上角 | `\pagestyle{plain}` 会把页码放页脚居中；确认没有 `\thispagestyle{headings}` |
| 一级标题居中 | 用 `\ctexset{section/format={\raggedright\Large\bfseries}}`；如果模板有 `\CTEXsetup` 覆盖它 |
| 长参数行 overfull | 改为 `itemize` 逐项列出，不要一整段 `\texttt{...}` |
| 表格文字 underfull/窄列换行差 | 列格式用 `>{\raggedright\arraybackslash}p{...}` 并保留 `array` 宏包 |
| 目录/引用是 `??` | 让 Tectonic 自动重跑，或手动引擎编译两次 |
| Tectonic 下载超时 | 首次编译会下载 bundle/fonts，设置长超时（300s+）；缓存后后续很快 |

## 示例触发语句

- “把 README 写成实验报告 LaTeX 文件，并编译成 PDF”
- “给 A2_CNN 生成 report.tex 并编译”
- “编译 report.tex”
- “检查 tex：页码放底部中间，删除页眉，一级标题左对齐”
