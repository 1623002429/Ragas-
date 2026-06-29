# RAGAS Quickstart - RAG 评估框架

基于 RAGAS 的 RAG 系统评估工具，使用百度千帆 API (DeepSeek-V3.2)。

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置 API Key（编辑 .env 文件）
#    QIANFAN_API_KEY=bce-v3/ALTAK-xxx/yyy

# 3. 把数据文件放到 data/ 文件夹（支持 txt/word/excel/csv）

# 4. 运行评估
python run.py
```

## 评估指标

| 指标 | 说明 |
|------|------|
| **上下文召回率** | 检索到的文档是否覆盖了参考答案的关键信息 |
| **忠实度** | 回答是否忠实于检索文档（无幻觉） |
| **事实正确性** | 回答与参考答案在事实层面是否一致 |

## 命令参数

### 基础用法

```bash
python run.py                              # 自动扫描 data/ 文件夹，跑所有原始问题
python run.py --help                       # 显示帮助
```

### 数据源指定

```bash
python run.py --dir ./data                 # 指定数据文件夹
python run.py --file qa.xlsx               # 指定单个文件
python run.py --files qa.xlsx,hr.csv       # 指定多个文件，逗号分隔
python run.py --max 10                     # 只跑前10条问题
```

### 测试问题扩展

```bash
# 不加 --generate：只跑文件里的原始问题（默认）
python run.py                              # → 44条原始问题

# 加 --generate：每条原始问题 LLM 自动生成 N 条变体，合并评估
# 示例：44条原始问题，每条生成2条变体 → 44 + 88 = 132条
python run.py --generate                   # → 每条生成2条变体（默认）
python run.py --generate --gen-size 3      # → 每条生成3条变体
python run.py --generate --gen-size 5      # → 每条生成5条变体

# --variants：包含问法变体（需要数据文件里有变体列）
python run.py --variants                   # 展开每个问题的问法变体
```

### 重新运行

```bash
python run.py --fresh                      # 清除旧结果，从头跑
python run.py --fresh --generate           # 从头跑 + 自动生成问题
```

### 常用组合示例

| 场景 | 命令 | 效果 |
|------|------|------|
| 快速测试，只跑5条 | `python run.py --max 5` | 只跑前5条原始问题 |
| 原始问题+每条生成2条变体 | `python run.py --generate` | 44 + 88 = 132条 |
| 原始问题+每条生成3条变体 | `python run.py --generate --gen-size 3` | 44 + 132 = 176条 |
| 中断后继续（断点续跑） | `python run.py` | 自动跳过已成功的 |
| 清除旧结果+自动生成 | `python run.py --fresh --generate` | 从头跑，含变体 |
| 指定文件+自动生成 | `python run.py --file 富士康QA对.xlsx --generate` | 单文件+变体 |
| 指定多个文件 | `python run.py --files 富士康QA对.xlsx,hr_qa.csv` | 只跑这2个文件 |
| 包含问法变体 | `python run.py --variants` | 展开数据文件中的变体列 |

## 支持的文件格式

| 格式 | 处理方式 |
|------|---------|
| `.xlsx` / `.xls` | Excel，自动识别问答列 |
| `.csv` | CSV，自动识别问答列 |
| `.txt` | 纯文本，作为知识库文档 |
| `.docx` | Word 文档，作为知识库文档 |

Excel/CSV 列名自动识别（中英文都行）：
- 问题列: `question` / `问题` / `原始问题` / `query` / `q`
- 回答列: `answer` / `回答` / `标准回答` / `标准答案` / `reference` / `a`

## 功能特性

- **多格式文件自动识别** — txt/word/excel/csv，丢进 data/ 文件夹就行
- **多线程并发** — 默认5线程，可通过 .env 调整
- **断点续跑** — 中断后重跑自动跳过已成功的
- **成功/失败区分** — 失败的自动重试，结果分开保存
- **LLM 自动出题** — `--generate` 让 LLM 阅读文档自动生成测试问题
- **超时控制 + 自动重试** — API 调用超时/失败自动重试（指数退避）
- **多种结果输出** — JSON + HTML 报告 + CSV + Excel
- **日志记录** — 运行日志保存到 logs/ 文件夹
- **进度显示** — 实时显示进度百分比和预计剩余时间

## 项目结构和文件说明

```
新建文件夹/
│
├── .env                        # 【配置文件】API 密钥和运行参数，改这里就能切换模型、调线程数
├── .env.example                # 【配置模板】.env 的示例，给别人参考的
├── .gitignore                  # 【Git忽略】配置哪些文件不提交到版本库
├── run.py                      # 【启动入口】运行这个文件开始评估，python run.py
├── requirements.txt            # 【依赖列表】项目需要的所有 Python 第三方库
├── README.md                   # 【项目说明】就是你现在看的这个文件
├── 文件说明.md                 # 【文件说明】每个文件是干什么的，新手先看这个
│
├── data/                       # 【数据文件夹】把你的测试数据放这里
│   ├── 富士康QA对.xlsx          #   Excel 格式的问答数据
│   ├── hr_qa.csv               #   CSV 格式的问答数据
│   ├── 安全制度.txt             #   纯文本，作为知识库文档
│   └── 质量手册.docx            #   Word 文档，作为知识库文档
│
├── output/                     # 【输出文件夹】评估结果自动生成在这里，每次运行会更新
│   ├── report.html             #   HTML 评估报告 ← 用浏览器打开，最好看
│   ├── results.json            #   全部结果（JSON 格式，含成功+失败）
│   ├── results.csv             #   全部结果（CSV 格式，可用 Excel 打开）
│   ├── results.xlsx            #   全部结果（Excel 格式，含来源文件、问题、回答、状态）
│   ├── success.json            #   仅成功的结果
│   ├── failed.json             #   仅失败的结果（每条含错误原因）
│   └── evaluation_report.json  #   RAGAS 评估报告（JSON 格式，含指标分数和详细数据）
│
├── logs/                       # 【日志文件夹】运行日志自动生成在这里
│   └── ragas_20260629_143000.log  # 带时间戳的日志文件，排查问题看这个
│
└── ragas_quickstart/           # 【核心代码】不需要改，直接用
    ├── __init__.py              #   包初始化，声明模块信息
    ├── __main__.py              #   模块入口，支持 python -m ragas_quickstart 运行
    ├── config.py                #   配置管理，从 .env 读取所有参数
    ├── log_config.py            #   日志系统，控制台+文件双输出
    ├── rag.py                   #   RAG 系统：文档向量化 → 检索 top-k 文档 → LLM 生成回答
    ├── evaluate.py              #   评估主脚本：调度整个流程（加载→RAG→评估→报告）
    ├── file_loader.py           #   文件加载器：自动识别 txt/word/excel/csv 格式
    ├── result_manager.py        #   结果管理：断点续跑、成功/失败区分、CSV/Excel 导出
    ├── testset_generator.py     #   自动出题：LLM 阅读文档自动生成测试问题
    ├── report_generator.py      #   HTML 报告生成器：生成美观的评估报告
    └── sample_data.py           #   默认示例数据（没数据时用这个演示）
```

## 配置说明（.env 文件）

### 基础配置

```env
# 必须配置
QIANFAN_API_KEY=bce-v3/ALTAK-xxx/yyy

# 可选配置（有默认值）
LLM_MODEL=deepseek-v3.2          # LLM 模型（生成回答）
EMBEDDING_MODEL=embedding-v1     # 向量模型（文档检索）
QIANFAN_MAX_WORKERS=5            # 并发线程数
API_TIMEOUT=60                   # API 超时（秒）
MAX_RETRIES=3                    # API 重试次数
LOG_LEVEL=INFO                   # 日志级别
```

### 对接外部 Agent（可选）

如果你已经有了自己的知识库 / 智能客服 / 企业内部 Agent，想让**外部系统参与评估**，在 `.env` 里配置（三选一）：

#### 方式1: 完整 Agent（回答+文档都由外部返回）

你的系统接收问题，直接返回回答和引用文档：

```env
AGENT_API_URL=http://localhost:8000/chat
```

| 项目 | 说明 |
|------|------|
| 请求方式 | POST |
| 请求体 | `{"query": "用户问题"}` |
| 返回体 | `{"answer": "回答内容", "contexts": ["引用文档1", "引用文档2"]}` |

#### 方式2: 仅召回接口（只返回文档，回答用本地 LLM 生成）

你有一个检索/召回接口，但没有回答生成接口。框架会调你的接口拿文档，再用本地 LLM 生成回答：

```env
RETRIEVAL_API_URL=http://localhost:8000/retrieve
```

| 项目 | 说明 |
|------|------|
| 请求方式 | POST |
| 请求体 | `{"query": "用户问题", "top_k": 3}` |
| 返回体 | `{"contexts": ["文档1", "文档2", "文档3"]}` |

返回的 `contexts` 可以是字符串列表，也可以是字典列表（会自动提取 `content`/`text`/`page_content` 字段）。

#### 方式3: 纯本地 RAG（默认）

不填以上任何配置，框架用本地文档检索 + 本地 LLM 生成。

## 输出文件说明

| 文件 | 说明 |
|------|------|
| `output/report.html` | HTML 报告，浏览器打开，含指标图表和详细结果 |
| `output/results.json` | 全部结果（JSON 格式，含成功+失败） |
| `output/results.csv` | 全部结果（CSV 格式，可用 Excel 打开） |
| `output/results.xlsx` | 全部结果（Excel 格式） |
| `output/failed.json` | 失败的查询及错误原因 |
| `logs/ragas_*.log` | 运行日志 |

## 参考文档

- [RAGAS 官方文档](https://docs.ragas.io/)
- [百度千帆 API](https://cloud.baidu.com/product/wenxinworkshop)
