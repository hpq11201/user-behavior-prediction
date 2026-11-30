
"""Dashboard 2: model performance comparison."""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
CSV_PATH = (
    ROOT / "reports" / "dashboard2"
    / "13_model_comparison_summary.csv"
)


@st.cache_data
def load_model_comparison():
    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"找不到数据文件：{CSV_PATH}")

    df = pd.read_csv(CSV_PATH)

    required = [
        "model",
        "rows",
        "positive_rate",
        "roc_auc",
        "pr_auc",
    ]

    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"CSV 缺少字段：{sorted(missing)}")

    if df[required].isna().any().any():
        raise ValueError("CSV 存在缺失值")

    if df["model"].duplicated().any():
        raise ValueError("模型名称存在重复")

    if (df["rows"] <= 0).any():
        raise ValueError("样本数量必须大于零")

    for column in ["positive_rate", "roc_auc", "pr_auc"]:
        if not df[column].between(0, 1).all():
            raise ValueError(f"{column} 超出 0–1 范围")

    return df


def show_model_comparison():
    st.divider()
    st.header("Dashboard 2｜模型评估")
    st.subheader("01｜模型综合性能对比")

    st.caption(
        "展示已有 CSV 中的模型评价结果。"
        "当前文件不包含数据集划分信息，"
        "因此不将结果标为独立测试集表现。"
    )

    try:
        data = load_model_comparison()
    except (FileNotFoundError, ValueError) as error:
        st.error(str(error))
        return

    best_pr = data.loc[data["pr_auc"].idxmax()]
    best_roc = data.loc[data["roc_auc"].idxmax()]

    a, b, c, d = st.columns(4)

    a.metric("参与对比模型", len(data))
    b.metric("评估样本数", f"{int(data['rows'].max()):,}")
    c.metric("最高 ROC-AUC", f"{best_roc['roc_auc']:.4f}")
    d.metric("最高 PR-AUC", f"{best_pr['pr_auc']:.4f}")

    st.caption(
        f"PR-AUC 最优模型：{best_pr['model']}。"
        "评估样本数取各模型样本量最大值，"
        "不代表不同模型的样本量可以累加。"
    )

    st.markdown("#### 模型指标对比")

    metric = st.radio(
        "选择评价指标",
        ["PR-AUC", "ROC-AUC"],
        horizontal=True,
        key="d2_model_metric",
    )

    metric_column = (
        "pr_auc" if metric == "PR-AUC" else "roc_auc"
    )

    ranking = data.sort_values(
        metric_column, ascending=True
    ).copy()

    fig = px.bar(
        ranking,
        x=metric_column,
        y="model",
        orientation="h",
        text=metric_column,
        labels={
            "model": "模型",
            metric_column: metric,
        },
        title=f"模型 {metric} 对比",
    )

    fig.update_traces(
        texttemplate="%{x:.4f}",
        textposition="outside",
    )
    fig.update_layout(
        height=400,
        xaxis_title=metric,
        yaxis_title="模型",
        xaxis_range=[0, 1],
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### ROC-AUC 与 PR-AUC 综合对比")

    long_data = data.melt(
        id_vars="model",
        value_vars=["roc_auc", "pr_auc"],
        var_name="指标",
        value_name="得分",
    )

    long_data["指标"] = long_data["指标"].map(
        {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}
    )

    fig2 = px.bar(
        long_data,
        x="model",
        y="得分",
        color="指标",
        barmode="group",
        text="得分",
        title="不同模型的两项评价指标",
    )
    fig2.update_traces(
        texttemplate="%{y:.4f}",
        textposition="outside",
    )
    fig2.update_layout(
        height=430,
        yaxis_range=[0, 1],
        xaxis_title="模型",
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.markdown("#### 模型评估明细")

    detail = data.rename(
        columns={
            "model": "模型",
            "rows": "评估样本数",
            "positive_rate": "正例比例",
            "roc_auc": "ROC-AUC",
            "pr_auc": "PR-AUC",
        }
    )

    st.dataframe(
        detail,
        hide_index=True,
        use_container_width=True,
    )

    if len(data) >= 2:
        ordered = data.sort_values(
            "pr_auc", ascending=False
        )

        best = ordered.iloc[0]
        second = ordered.iloc[1]

        if second["pr_auc"] > 0:
            improvement = (
                best["pr_auc"] / second["pr_auc"] - 1
            ) * 100

            st.info(
                f"在当前 CSV 的模型中，"
                f"{best['model']} 的 PR-AUC 最高，"
                f"比 {second['model']} 高约 "
                f"{improvement:.2f}%。"
                "这是相对指标提升，不等于购买转化率提升。"
            )

    st.caption(
        "在正例稀少的数据中，PR-AUC 通常比 Accuracy "
        "更适合体现正例识别表现。"
        "当前 CSV 未提供置信区间，"
        "因此不能据此判断差异是否具有统计显著性。"
    )

    st.download_button(
        "下载模型对比数据 CSV",
        data=data.to_csv(index=False).encode("utf-8-sig"),
        file_name="model_comparison.csv",
        mime="text/csv",
        key="d2_model_download",
    )
