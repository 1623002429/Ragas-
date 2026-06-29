"""
HTML 报告生成模块

评估完成后自动生成美观的 HTML 报告，包含：
- 评估概览（指标得分、成功/失败统计）
- 指标可视化图表
- 每条查询的详细评估结果
- 失败查询列表

报告保存到 output/report.html，直接用浏览器打开即可。
"""

import json
import os
from datetime import datetime
from html import escape


def generate_html_report(
    output_dir: str,
    summary: dict,
    details: list[dict],
    stats: dict,
) -> str:
    """
    生成 HTML 报告。

    Args:
        output_dir: 输出目录
        summary: 评估摘要 {metric_name: score}
        details: 详细结果列表
        stats: 统计信息 {total, success, failed}

    Returns:
        HTML 文件路径
    """
    # 指标名称中文映射
    metric_name_map = {
        "context_recall": "上下文召回率",
        "faithfulness": "忠实度",
        "factual_correctness": "事实正确性",
        "factual_correctness(mode=f1)": "事实正确性",
        "response_relevancy": "回答相关性",
        "semantic_similarity": "语义相似度",
    }

    # 准备数据
    metrics = []
    for key, value in summary.items():
        if isinstance(value, (int, float)):
            score = round(value, 4)
            # 根据分数选颜色
            if score >= 0.8:
                color = "#10b981"  # 绿
                level = "优秀"
            elif score >= 0.6:
                color = "#3b82f6"  # 蓝
                level = "良好"
            elif score >= 0.4:
                color = "#f59e0b"  # 橙
                level = "一般"
            else:
                color = "#ef4444"  # 红
                level = "待改进"
            # 中文名称
            cn_name = metric_name_map.get(key, key)
            metrics.append({
                "name": cn_name,
                "score": score,
                "percent": score * 100,
                "color": color,
                "level": level,
            })

    # 详细结果表格行
    table_rows = ""
    for i, d in enumerate(details):
        query = escape(str(d.get("user_input", "")))[:80]
        response = escape(str(d.get("response", "")))[:80]
        reference = escape(str(d.get("reference", "")))[:80]

        cr = d.get("context_recall", d.get("llm_context_recall", ""))
        fa = d.get("faithfulness", "")
        fc = d.get("factual_correctness(mode=f1)", d.get("factual_correctness", ""))
        source = escape(str(d.get("source", "")))

        def fmt_score(v):
            try:
                return f'{float(v):.2f}'
            except (ValueError, TypeError):
                return str(v) if v else "N/A"

        def score_color(v):
            try:
                s = float(v)
                if s >= 0.8:
                    return "#10b981"
                elif s >= 0.6:
                    return "#3b82f6"
                elif s >= 0.4:
                    return "#f59e0b"
                else:
                    return "#ef4444"
            except (ValueError, TypeError):
                return "#6b7280"

        table_rows += f"""
        <tr>
            <td class="num">{i+1}</td>
            <td class="source">{source}</td>
            <td class="query" title="{escape(str(d.get('user_input', '')))}">{query}</td>
            <td class="text" title="{escape(str(d.get('response', '')))}">{response}</td>
            <td class="text" title="{escape(str(d.get('reference', '')))}">{reference}</td>
            <td class="score" style="color:{score_color(cr)}">{fmt_score(cr)}</td>
            <td class="score" style="color:{score_color(fa)}">{fmt_score(fa)}</td>
            <td class="score" style="color:{score_color(fc)}">{fmt_score(fc)}</td>
        </tr>"""

    # 失败列表
    failed_items = ""
    failed_path = os.path.join(output_dir, "failed.json")
    if os.path.exists(failed_path):
        try:
            with open(failed_path, "r", encoding="utf-8") as f:
                failed_data = json.load(f)
            for item in failed_data:
                q = escape(str(item.get("user_input", "")))[:80]
                err = escape(str(item.get("error", "")))
                failed_items += f"""
            <div class="failed-item">
                <div class="failed-q">问题: {q}</div>
                <div class="failed-err">错误原因: {err}</div>
            </div>"""
        except Exception:
            pass

    # 成功率
    total = stats.get("total", 0)
    success = stats.get("success", 0)
    failed = stats.get("failed", 0)
    success_rate = round(success / total * 100, 1) if total > 0 else 0

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 生成柱状图（纯 CSS，不依赖外部库）
    bars = ""
    for m in metrics:
        bars += f"""
        <div class="bar-item">
            <div class="bar-label">{m['name']}</div>
            <div class="bar-track">
                <div class="bar-fill" style="width:{m['percent']}%;background:{m['color']}"></div>
            </div>
            <div class="bar-value" style="color:{m['color']}">{m['percent']:.1f}%</div>
            <div class="bar-level" style="color:{m['color']}">{m['level']}</div>
        </div>"""

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>RAGAS 评估报告 - {now}</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', 'Microsoft YaHei', sans-serif;
            background: #f0f2f5;
            color: #1f2937;
            line-height: 1.6;
        }}
        .container {{ max-width: 1200px; margin: 0 auto; padding: 24px; }}

        /* 头部 */
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 32px;
            border-radius: 12px;
            margin-bottom: 24px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        }}
        .header h1 {{ font-size: 28px; margin-bottom: 8px; }}
        .header .subtitle {{ font-size: 14px; opacity: 0.9; }}
        .header .meta {{ margin-top: 12px; font-size: 13px; opacity: 0.8; }}

        /* 概览卡片 */
        .overview {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin-bottom: 24px; }}
        .card {{
            background: white;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.06);
            text-align: center;
        }}
        .card .label {{ font-size: 13px; color: #6b7280; margin-bottom: 8px; }}
        .card .value {{ font-size: 32px; font-weight: 700; }}
        .card.success .value {{ color: #10b981; }}
        .card.failed .value {{ color: #ef4444; }}
        .card.rate .value {{ color: #3b82f6; }}

        /* 指标图表 */
        .section {{
            background: white;
            padding: 24px;
            border-radius: 10px;
            margin-bottom: 24px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        }}
        .section h2 {{ font-size: 18px; margin-bottom: 20px; padding-bottom: 12px; border-bottom: 2px solid #e5e7eb; }}

        .bar-item {{ display: flex; align-items: center; gap: 12px; margin-bottom: 16px; }}
        .bar-label {{ width: 220px; font-size: 14px; font-weight: 500; text-align: right; }}
        .bar-track {{ flex: 1; height: 28px; background: #f3f4f6; border-radius: 14px; overflow: hidden; }}
        .bar-fill {{ height: 100%; border-radius: 14px; transition: width 0.6s ease; }}
        .bar-value {{ width: 70px; font-size: 14px; font-weight: 700; }}
        .bar-level {{ width: 60px; font-size: 12px; }}

        /* 表格 */
        table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
        th {{
            background: #f9fafb;
            padding: 12px 8px;
            text-align: left;
            font-weight: 600;
            color: #374151;
            border-bottom: 2px solid #e5e7eb;
            white-space: nowrap;
        }}
        td {{
            padding: 10px 8px;
            border-bottom: 1px solid #f3f4f6;
            vertical-align: top;
        }}
        td.num {{ color: #9ca3af; font-size: 12px; text-align: center; width: 40px; }}
        td.source {{ font-size: 12px; color: #6366f1; white-space: nowrap; max-width: 120px; overflow: hidden; text-overflow: ellipsis; }}
        td.query {{ font-weight: 500; max-width: 200px; }}
        td.text {{ max-width: 200px; color: #6b7280; }}
        td.score {{ text-align: center; font-weight: 700; font-size: 14px; width: 60px; }}
        tr:hover td {{ background: #f9fafb; }}

        /* 失败列表 */
        .failed-item {{
            background: #fef2f2;
            border-left: 3px solid #ef4444;
            padding: 12px 16px;
            margin-bottom: 8px;
            border-radius: 4px;
            font-size: 13px;
        }}
        .failed-q {{ font-weight: 500; color: #991b1b; }}
        .failed-err {{ color: #7f1d1d; margin-top: 4px; font-size: 12px; }}

        .footer {{ text-align: center; padding: 24px; color: #9ca3af; font-size: 13px; }}

        .nowrap {{ white-space: nowrap; }}
    </style>
</head>
<body>
<div class="container">

    <div class="header">
        <h1>RAGAS 评估报告</h1>
        <div class="subtitle">LLM: DeepSeek-V3.2 (百度千帆 API)</div>
        <div class="meta">生成时间: {now}</div>
    </div>

    <!-- 概览 -->
    <div class="overview">
        <div class="card success">
            <div class="label">成功</div>
            <div class="value">{success}</div>
        </div>
        <div class="card failed">
            <div class="label">失败</div>
            <div class="value">{failed}</div>
        </div>
        <div class="card">
            <div class="label">总计</div>
            <div class="value" style="color:#374151">{total}</div>
        </div>
        <div class="card rate">
            <div class="label">成功率</div>
            <div class="value">{success_rate}%</div>
        </div>
    </div>

    <!-- 指标图表 -->
    <div class="section">
        <h2>评估指标得分</h2>
        <div style="margin-bottom:12px;font-size:13px;color:#6b7280">
            上下文召回率：检索到的上下文是否覆盖参考答案的关键信息 |
            忠实度：回答是否忠实于检索文档（无幻觉） |
            事实正确性：回答与参考答案在事实层面的一致性
        </div>
        {bars if bars else '<p style="color:#9ca3af">无指标数据</p>'}
    </div>

    <!-- 详细结果 -->
    <div class="section">
        <h2>详细评估结果 ({len(details)} 条)</h2>
        <div style="overflow-x:auto">
        <table>
            <thead>
                <tr>
                    <th>#</th>
                    <th class="nowrap">来源文件</th>
                    <th>问题</th>
                    <th>RAG 回答</th>
                    <th>参考答案</th>
                    <th class="nowrap">上下文召回率</th>
                    <th class="nowrap">忠实度</th>
                    <th class="nowrap">事实正确性</th>
                </tr>
            </thead>
            <tbody>
                {table_rows}
            </tbody>
        </table>
        </div>
    </div>

    {"<div class='section'><h2>失败查询 (" + str(failed) + " 条)</h2>" + failed_items + "</div>" if failed_items else ""}

    <div class="footer">
        RAGAS Quickstart 评估框架 | Powered by DeepSeek-V3.2 & 百度千帆 API
    </div>

</div>
</body>
</html>"""

    # 保存 HTML
    html_path = os.path.join(output_dir, "report.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)

    return html_path
