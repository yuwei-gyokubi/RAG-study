# 学习用 RAG 演示系统

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-red.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

基于 Python + Streamlit + ChromaDB + Ollama 构建的本地 RAG（检索增强生成）系统。上传 PDF 讲义资料，构建向量索引，通过 LLM 进行问答。

[日本語](README.md) | [English](README_EN.md) | [中文](README_ZH.md)

## 开发者的取り組み

本项目旨在完整实践 RAG 系统的设计、实现与评估，构建可在本地运行的实用 demo。

### 取り組み概要

| 领域 | 内容 |
|------|------|
| **架构** | 实现 PDF → OCR/文本抽取 → 分块 → 嵌入 → 向量检索 → RAG 生成的 6 步学习流程。services 与 components 分离，便于扩展。 |
| **OCR 对接** | 支持版面解析 + OCR，通过 Ollama 调用 Vision 模型（如 deepseek-ocr），将含图表的 PDF 转为 Markdown。实现流式处理与可视化。 |
| **一括评估** | 后台 Worker 执行评估，UI 不阻塞并可实时显示进度。支持 HF 数据集（日文 PDF / 英文文本）切换，评估提示词随数据集自动切换（ja/en）。 |
| **多 Provider** | 嵌入、生成、评估均支持 Ollama / OpenAI / OpenRouter / Gemini，同一 UI 即可切换。 |
| **评估持久化** | 使用 SQLite 保存评估历史，支持从 checkpoint 恢复、CSV 导出。 |

### 技术栈

Streamlit | ChromaDB | Ollama / OpenAI / OpenRouter / Gemini | pypdf · PyMuPDF · tiktoken · pandas

## 截图

| Step 1: 文档取入 | Step 2: 预处理与分割 |
|:---:|:---:|
| ![Step 1](asset/step1.png) | ![Step 2](asset/step2.png) |

---

## 目录

- [截图](#截图)
- [功能](#功能)
- [前提条件](#前提条件)
- [安装与运行](#安装与运行)
- [文档](#文档)
- [FAQ](#faq)
- [项目结构](#项目结构)

## 功能

- **PDF 上传**：支持上传多个 PDF 文件
- **文本抽取与分块**：将文本按合适大小分割（含重叠）
- **向量数据库**：使用 [ChromaDB](https://www.trychroma.com/) 本地存储
- **RAG**：通过 Ollama / OpenAI 等生成回答
- **引用来源**：展示回答基于哪份资料的哪一页
- **一括评估（Step 6）**：可选择 HF 数据集（日文 PDF / 英文文本等），OCR → 嵌入 → RAG 生成 → LLM 评估流程一键执行。评估提示词随数据集自动切换（日语 / 英语）

## 前提条件

- Python 3.8+
- [Ollama](https://ollama.com/)（本地使用需安装）
- OpenAI / OpenRouter / Gemini API 密钥（仅在使用对应服务时）

## 安装与运行

1. **安装依赖**（建议使用虚拟环境）：
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. **启动 Ollama 并拉取模型**（本地使用推荐）：
   ```bash
   # 在单独终端中运行
   ollama serve
   ```
   ```bash
   # 推荐模型（生成、评估、OCR、嵌入）
   ollama pull gpt-oss:20b
   ollama pull deepseek-ocr:latest  # OCR 用（支持视觉）
   ollama pull nomic-embed-text     # 嵌入用（或 qwen3-embedding:4b）
   ```

3. **验证 Ollama 连接**：
   ```bash
   curl http://localhost:11434/api/tags
   ```
   若返回模型列表 JSON 即表示连接成功。

4. **运行应用**：
   ```bash
   streamlit run app.py
   ```
   若使用步骤 1 的虚拟环境：
   ```bash
   ./venv/bin/streamlit run app.py
   ```

5. **使用方式**：
   - 本地使用时，在侧边栏选择 `Provider: Ollama`
   - 将 `Ollama Base URL` 设置为 `http://localhost:11434`（如需要）
   - 使用 API 服务时，在侧边栏 `API 设置` 中填入密钥
   - 上传 PDF 后，按顺序执行：步骤 1 → 步骤 2 → 步骤 3
   - 在步骤 4 提问，在步骤 5 调整参数

## 注意事项

**关于评估结果**  
使用本地 Ollama 模型时，可能与公开数据集的官方基准结果不完全一致（受模型、推理参数、分块设置等影响）。

**Step 6 一括评估**  
支持选择数据集（日文 PDF / 英文文本等），评估提示词随数据集自动切换（日语 / 英语）。300 条 × 4 阶段，视环境可能需 30 分钟以上。嵌入处理固定使用 `http://localhost:11434`。

## 文档

- [启动指南（本地）](docs/起動方法.md) - 详细安装步骤（日文）
- [提示词定义汇总](docs/プロンプト定義まとめ.md) - RAG 回答生成、重排序、评估用提示词（日文）
- [评估与数据集](docs/評価とデータセット.md) - 一括评估可用数据集及评估方式切换（日文）
- [Web 验证步骤](docs/OpenWebPage.md) - 浏览器快速验证（日文）

## FAQ

**什么是 RAG？**  
检索增强生成（Retrieval-Augmented Generation）。先检索相关上下文，再传给 LLM，基于上下文生成回答。

**ChromaDB 数据存在哪里？**  
保存在 `chroma_db/` 目录，由上传的 PDF 构建的向量索引存储其中。

**Ollama 如何与 RAG 配合？**  
在侧边栏选择 `Provider: Ollama`，将 `Ollama Base URL` 设为 `http://localhost:11434`，即可使用本地 Ollama 进行 RAG 回答、嵌入和评估。

**Streamlit 中无法上传 PDF？**  
在步骤 1 选择 PDF 上传，上传后在步骤 2 执行文本抽取与分块。若 ChromaDB 为空，需在步骤 3 执行嵌入。

## 项目结构

- `app.py`：主 Streamlit 应用
- `components/`：各步骤 UI 组件
- `services/`：后端逻辑（PDF 处理、ChromaDB、LLM 对接）
- `chroma_db/`：向量数据库存储目录
