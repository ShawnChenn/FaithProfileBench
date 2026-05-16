# User Profile Generation with xdata API

## 功能说明

`2generate_userprofile_xdata.py` 使用 xdata API 生成用户画像，并包含以下功能：

### 主要特性

1. **多样本生成**：每个用户生成 5 个 original 画像 + 5 个 counterfactual 画像
2. **Prompt 保存**：保存每个用户的完整 prompt
3. **Token 统计**：使用 GPT-4 tokenizer 统计每个 prompt 的 token 数量
4. **统计分析**：自动计算 token 数量的均值、最小值、最大值

## 输出文件

### 1. 画像文件 (`Yelp_profiles_original_and_cfdish_xdata.json`)

包含所有生成的用户画像，每条记录格式：
```json
{
  "user_id": "PGkMTm3hiermfR6TE498bw",
  "variant": "original",
  "sample_id": 1,
  "interaction_history": "...",
  "profile": "..."
}
```

### 2. Prompt 统计文件 (`Yelp_prompt_statistics_xdata.json`)

包含每个用户的 prompt 及 token 统计，每条记录格式：
```json
{
  "user_id": "PGkMTm3hiermfR6TE498bw",
  "variant": "original",
  "prompt": "You will serve as an assistant...",
  "prompt_token_count": 1234,
  "interaction_history_length": 5678,
  "interaction_history": "..."
}
```

## 使用方法

### 安装依赖

```bash
pip install tiktoken requests
```

### 运行脚本

```bash
cd e:/userprofile-bench/causal_faithfulness
python 2generate_userprofile_xdata.py
```

### 配置选项

在脚本中可调整以下参数：

```python
# 输入/输出文件
CF_FILES = ["./Yelp_counterfactual_histories4.json"]
OUT_FILE = "./Yelp_profiles_original_and_cfdish_xdata.json"
PROMPT_STATS_FILE = "./Yelp_prompt_statistics_xdata.json"

# 采样数量
ORI_SAMPLES = 5  # 每个用户生成的 original 画像数量
CF_SAMPLES = 5   # 每个用户生成的 counterfactual 画像数量

# API 配置
APP = "xdata"
SECRET = "xdata#2023"
```

### 修改 API 模型

在 `llm_call` 函数中修改 `model` 参数：

```python
prof = llm_call(prompt, model="gpt-4.1")  # 可选: gpt-4o, gpt-4-turbo, etc.
```

## 输出示例

运行时会显示实时进度：

```
Loaded 10 counterfactual records from 1 files

[1/10] Processing user: PGkMTm3hiermfR6TE498bw
  Generating 5 original profiles...
    Original prompt: 1234 tokens
    Original sample 1/5... ✓
    Original sample 2/5... ✓
    ...
  Generating 5 counterfactual profiles...
    Counterfactual prompt: 1198 tokens
    Counterfactual sample 1/5... ✓
    ...

============================================================
Saved 100 profiles (original + counterfactual) to ...
Saved prompt statistics to ...
  - 10 users processed
  - 5 original + 5 counterfactual per user

Prompt Token Statistics:
  Original prompts:
    - Count: 10
    - Mean: 1245.3 tokens
    - Min: 980 tokens
    - Max: 1520 tokens
  Counterfactual prompts:
    - Count: 10
    - Mean: 1189.7 tokens
    - Min: 945 tokens
    - Max: 1480 tokens
============================================================
```

## Token 统计说明

- 使用 `tiktoken` 库（OpenAI 官方 tokenizer）
- 基于 GPT-4 的 tokenization 规则（`cl100k_base` encoding）
- 统计的是完整 prompt 的 token 数量，包括：
  - 系统指令
  - 用户交互历史
  - 格式化文本

## 注意事项

1. **API 限流**：如果遇到频繁失败，可调整重试参数或增加 `sleep_secs`
2. **Token 长度**：确保 prompt token 数量不超过模型上下文窗口限制
3. **错误处理**：失败的 API 调用会返回空字符串，检查输出中的 "✗" 标记
