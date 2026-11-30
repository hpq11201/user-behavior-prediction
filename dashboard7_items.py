
"""Dashboard 1: interactive item analysis using existing CSV data."""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
ITEM_FILE = ROOT / "reports" / "dashboard1" / "07_item_summary.csv"

METRICS = {
    "累计行为次数": "total_behaviors",
    "浏览次数": "views",
    "购买次数": "purchases",
    "涉及用户数": "users",
    "购买/浏览次数比 (%)": "view_to_purchase_pct",
}


@st.cache_resource(show_spinner="正在加载商品分析数据...")
def load_item_data():
    if not ITEM_FILE.is_file():
        raise FileNotFoundError(f"未找到文件：{ITEM_FILE}")

    # Smaller numeric types reduce memory use for 2.88 million rows.
    data = pd.read_csv(
        ITEM_FILE,
        dtype={
            "item_id": "int64",
            "category_id": "int32",
            "total_behaviors": "int32",
            "views": "int32",
            "purchases": "int32",
            "users": "int32",
            "view_to_purchase_pct": "float32",
        },
    )

    required = {
        "item_id",
        "category_id",
        "total_behaviors",
        "views",
        "purchases",
        "users",
        "view_to_purchase_pct",
    }

    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"缺少字段：{sorted(missing)}")

    if data["item_id"].duplicated().any():
        raise ValueError("商品 ID 存在重复，需核对数据")

    if (data[["total_behaviors", "views", "purchases", "users"]] < 0).any().any():
        raise ValueError("行为统计包含负数")

    return data


def show_item_analysis():
    st.divider()
    st.subheader("07｜商品行为与购买分析")
    st.caption(
        "按商品 ID 分析浏览、购买和行为规模。"
        "统计单位为行为事件次数，并非实际订单笔数。"
    )

    try:
        data = load_item_data()
    except (FileNotFoundError, ValueError) as error:
        st.error(str(error))
        return

    st.sidebar.divider()
    st.sidebar.subheader("商品分析筛选")

    metric_name = st.sidebar.selectbox(
        "商品排行榜指标",
        list(METRICS),
        key="item_metric",
    )
    metric = METRICS[metric_name]

    top_n = st.sidebar.slider(
        "商品 Top N",
        min_value=5,
        max_value=30,
        value=10,
        key="item_top_n",
    )

    min_views = st.sidebar.number_input(
        "商品最低浏览次数",
        min_value=0,
        max_value=int(data["views"].max()),
        value=20,
        step=10,
        key="item_min_views",
    )

    category_input = st.sidebar.text_input(
        "限定类目 ID（留空表示全部）",
        value="",
        placeholder="例如 6000",
        key="item_category",
    ).strip()

    if category_input:
        try:
            category_id = int(category_input)
        except ValueError:
            st.warning("类目 ID 必须输入整数。")
            return
        subset = data.loc[
            (data["category_id"] == category_id)
            & (data["views"] >= min_views)
        ]
    else:
        subset = data.loc[data["views"] >= min_views]

    if metric == "view_to_purchase_pct":
        subset = subset.loc[
            (subset["views"] > 0)
            & subset[metric].notna()
        ]

    if subset.empty:
        st.warning("当前筛选条件下没有符合要求的商品。")
        return

    # Calculate selected-scope totals without changing source data.
    cards = st.columns(4)
    cards[0].metric("全部商品数", f"{len(data):,}")
    cards[1].metric("筛选后商品数", f"{len(subset):,}")
    cards[2].metric(
        "筛选后浏览次数",
        f"{int(subset['views'].sum()):,}",
    )
    cards[3].metric(
        "筛选后购买次数",
        f"{int(subset['purchases'].sum()):,}",
    )

    ranking = subset.nlargest(top_n, metric).copy()
    ranking["商品 ID"] = ranking["item_id"].astype(str)

    st.markdown(f"#### Top {len(ranking)} 商品：{metric_name}")

    ranking_plot = ranking.sort_values(metric)

    fig = px.bar(
        ranking_plot,
        x=metric,
        y="商品 ID",
        orientation="h",
        custom_data=[
            "category_id", "views", "purchases",
            "total_behaviors", "users"
        ],
        labels={metric: metric_name},
        title=f"商品 {metric_name} 排行榜",
    )

    fig.update_yaxes(type="category")
    fig.update_traces(
        hovertemplate=(
            "商品：%{y}<br>"
            "指标值：%{x:,.3f}<br>"
            "类目 ID：%{customdata[0]}<br>"
            "浏览次数：%{customdata[1]:,}<br>"
            "购买次数：%{customdata[2]:,}<br>"
            "累计行为：%{customdata[3]:,}<br>"
            "涉及用户：%{customdata[4]:,}"
            "<extra></extra>"
        )
    )
    fig.update_layout(
        height=max(420, 32 * len(ranking)),
        yaxis_title="商品 ID",
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### 商品浏览与购买关系")

    # A bounded subset is important for browser performance.
    scatter_data = subset.nlargest(500, "views").copy()

    fig2 = px.scatter(
        scatter_data,
        x="views",
        y="purchases",
        hover_data=[
            "item_id", "category_id", "total_behaviors", "users"
        ],
        labels={
            "views": "浏览次数",
            "purchases": "购买次数",
        },
        title="浏览量最高的最多 500 件商品：浏览与购买次数",
    )
    fig2.update_layout(height=460)
    st.plotly_chart(fig2, use_container_width=True)

    st.caption(
        "散点图只展示当前筛选范围内浏览次数最高的最多 500 件商品，"
        "不代表全部商品的随机样本。"
        "浏览次数与购买次数的关系不等于因果关系。"
    )

    st.markdown("#### 商品排行榜明细")
    columns = [
        "item_id", "category_id", "total_behaviors",
        "views", "purchases", "users", "view_to_purchase_pct"
    ]

    st.dataframe(
        ranking.sort_values(metric, ascending=False)[columns],
        hide_index=True,
        use_container_width=True,
    )

    zero_view_count = int((data["views"] == 0).sum())
    st.caption(
        f"源数据中浏览次数为零的商品有 {zero_view_count:,} 件。"
        "其购买/浏览次数比应视为未定义，不以 0% 替代。"
        "低浏览量商品的比率可能不稳定，因此提供最低浏览量筛选。"
    )

    with st.expander("查看和下载商品数据"):
        preview = subset.head(1000)
        st.dataframe(
            preview[columns],
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "这里仅预览前 1,000 条。"
            "为避免一次导出数百万行造成浏览器卡顿，"
            "下载内容为当前排行榜。"
        )
        st.download_button(
            "下载当前商品 Top N CSV",
            ranking[columns].to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="item_top_n.csv",
            mime="text/csv",
            key="item_download",
        )
