
"""Dashboard 1: view-depth and purchase-label analysis."""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
CSV_PATH = (
    ROOT / "reports" / "dashboard1"
    / "11_behavior_depth_conversion.csv"
)

BIN_ORDER = [
    "0", "1", "2", "3-5",
    "6-10", "11-20", "21-50", "51+",
]


@st.cache_data
def load_depth_data():
    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"找不到文件：{CSV_PATH}")

    df = pd.read_csv(
        CSV_PATH,
        dtype={"view_bin": "str"},
    )

    required = {
        "view_bin",
        "pairs",
        "purchase_rate",
        "purchase_rate_pct",
    }
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"缺少字段：{sorted(missing)}")

    if df[list(required)].isna().any().any():
        raise ValueError("CSV 存在空值")

    if df["view_bin"].duplicated().any():
        raise ValueError("存在重复的浏览深度分组")

    if set(df["view_bin"]) != set(BIN_ORDER):
        raise ValueError("浏览深度分组与预期不一致")

    if (df["pairs"] < 0).any():
        raise ValueError("用户-商品对数量不能为负数")

    if not df["purchase_rate"].between(0, 1).all():
        raise ValueError("购买标签比例超出 0–1 范围")

    if not np.allclose(
        df["purchase_rate"] * 100,
        df["purchase_rate_pct"],
        rtol=1e-6,
        atol=1e-6,
    ):
        raise ValueError("两列购买标签比例不一致")

    df["view_bin"] = pd.Categorical(
        df["view_bin"],
        categories=BIN_ORDER,
        ordered=True,
    )
    return df.sort_values("view_bin").reset_index(drop=True)


def show_behavior_depth():
    st.divider()
    st.subheader("11｜浏览深度与购买标签分析")

    st.caption(
        "按照用户-商品对的浏览次数分组，"
        "比较各组的购买标签比例。"
        "该指标不等于经过概率校准的模型预测概率。"
    )

    try:
        data = load_depth_data()
    except (FileNotFoundError, ValueError) as error:
        st.error(str(error))
        return

    st.sidebar.divider()
    st.sidebar.subheader("浏览深度分析")

    selected_bins = st.sidebar.multiselect(
        "选择浏览深度分组",
        BIN_ORDER,
        default=BIN_ORDER,
        key="d11_bins",
    )

    metric = st.sidebar.radio(
        "选择展示指标",
        ["购买标签比例 (%)", "用户-商品对数量"],
        key="d11_metric",
    )

    subset = data[
        data["view_bin"].astype(str).isin(selected_bins)
    ].copy()

    if subset.empty:
        st.warning("当前没有选中的浏览深度分组。")
        return

    subset["浏览深度"] = subset["view_bin"].astype(str)

    total_pairs = int(subset["pairs"].sum())

    weighted_rate = (
        float(
            (subset["pairs"] * subset["purchase_rate"]).sum()
            / total_pairs * 100
        )
        if total_pairs else 0.0
    )

    cards = st.columns(4)
    cards[0].metric("全部分组数", f"{len(data)}")
    cards[1].metric("筛选后分组数", f"{len(subset)}")
    cards[2].metric("用户-商品对数量", f"{total_pairs:,}")
    cards[3].metric(
        "加权购买标签比例",
        f"{weighted_rate:.2f}%",
    )

    st.markdown("#### 不同浏览深度的购买表现")

    value_col = (
        "purchase_rate_pct"
        if metric == "购买标签比例 (%)"
        else "pairs"
    )

    fig = px.bar(
        subset,
        x="浏览深度",
        y=value_col,
        text=value_col,
        custom_data=["pairs", "purchase_rate_pct"],
        category_orders={"浏览深度": BIN_ORDER},
        labels={
            "浏览深度": "用户-商品对浏览次数分组",
            value_col: metric,
        },
        title=f"不同浏览深度：{metric}",
    )

    fig.update_traces(
        texttemplate=(
            "%{y:.2f}%"
            if value_col == "purchase_rate_pct"
            else "%{y:,.0f}"
        ),
        textposition="outside",
        hovertemplate=(
            "浏览深度：%{x}<br>"
            "用户-商品对：%{customdata[0]:,}<br>"
            "购买标签比例：%{customdata[1]:.2f}%"
            "<extra></extra>"
        ),
    )
    fig.update_layout(
        height=460,
        xaxis_title="浏览次数分组",
        yaxis_title=metric,
    )

    fig.update_xaxes(
        type="category",
        categoryorder="array",
        categoryarray=BIN_ORDER,
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### 各分组样本量与购买标签比例")

    fig2 = px.scatter(
        subset,
        x="pairs",
        y="purchase_rate_pct",
        size="pairs",
        hover_name="浏览深度",
        labels={
            "pairs": "用户-商品对数量",
            "purchase_rate_pct": "购买标签比例 (%)",
        },
        title="样本量与购买标签比例关系",
    )
    fig2.update_layout(height=430)

    st.plotly_chart(fig2, use_container_width=True)

    st.warning(
        "注意：浏览深度为 0 的分组，"
        "购买标签比例约为 47.23%。"
        "该现象来自原始统计文件，"
        "需要结合特征构造与标签定义进一步核实，"
        "不能直接解释为浏览 0 次更容易购买。"
    )

    st.markdown("#### 浏览深度统计明细")

    detail = subset[
        [
            "浏览深度",
            "pairs",
            "purchase_rate",
            "purchase_rate_pct",
        ]
    ].rename(
        columns={
            "pairs": "用户-商品对数量",
            "purchase_rate": "购买标签比例(小数)",
            "purchase_rate_pct": "购买标签比例(%)",
        }
    )

    st.dataframe(
        detail,
        hide_index=True,
        use_container_width=True,
    )

    st.caption(
        "总体购买标签比例按各组样本量加权，"
        "不能直接将各分组百分比取简单平均。"
    )

    st.download_button(
        "下载浏览深度分析 CSV",
        data=detail.to_csv(index=False).encode("utf-8-sig"),
        file_name="behavior_depth_analysis.csv",
        mime="text/csv",
        key="d11_download",
    )
