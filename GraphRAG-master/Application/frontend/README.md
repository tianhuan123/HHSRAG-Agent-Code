# HHS-QA Streamlit Frontend

## 启动方式

```bash
pip install -r requirements.txt
streamlit run app.py
```

默认后端地址：

```bash
http://127.0.0.1:8000
```

可通过环境变量修改：

```bash
set HHS_QA_API_BASE=http://127.0.0.1:8000
```

或 Linux/macOS：

```bash
export HHS_QA_API_BASE=http://127.0.0.1:8000
```

当前前端支持后端未启动时进入 Demo 模式，便于软著截图。
