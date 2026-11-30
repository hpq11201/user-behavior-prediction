
"""Dashboard 1: product exposure and purchase-event ratio analysis."""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
CSV_PATH = (
    ROOT / "reports" / "dashboard1"
    / "09_item_exposure_conversion_quadrant.csv"
)


@st.cache_data(show_spinner="正在读取商品曝光分析数据...")
def load_data():
    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"找不到文件：{CSV_PATH}")

    df = pd.read_csv(CSV_PATH)

    required = {
        "item_id", "category_id", "total_behaviors",
        "views", "purchases", "users",
        "view_to_purchase_pct", "quadrant",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"缺少字段：{sorted(missing)}")

    if df["item_id"].duplicated().any():
        raise ValueError("商品 ID 存在重复，请检查数据")

    if not df["quadrant"].isin(["Star", "Potential"]).all():
        raise ValueError("发现未知的原始分类")

    if (
        ((df["views"] >= 30) & (df["quadrant"] != "Star"))
        | ((df["views"] < 30) & (df["quadrant"] != "Potential"))
    ).any():
        raise ValueError("原始分类与浏览量分组规则不一致")

    return df


def show_exposure_analysis():
    st.divider()
    st.subheader("09｜商品曝光与购买行为分析")

    st.caption(
        "沿用源 CSV 的 Star / Potential 分类。"
        "该分类仅依据浏览次数，并非真正的四象限划分。"
    )

    try:
        data = load_data()
    except (FileNotFoundError, ValueError) as error:
        st.error(str(error))
        return

    st.sidebar.divider()
    st.sidebar.subheader("商品曝光分析筛选")

    selected_groups = st.sidebar.multiselect(
        "原始商品分组",
        ["Star", "Potential"],
        default=["Star", "Potential"],
        key="d9_groups",
    )

    minimum_views = st.sidebar.number_input(
        "最低浏览次数",
        min_value=20,
        max_value=int(data["views"].max()),
        value=20,
        key="d9_min_views",
    )

    sample_n = st.sidebar.slider(
        "散点图最多显示商品数",
        min_value=100,
        max_value=3000,
        value=1000,
        step=100,
        key="d9_sample_n",
    )

    subset = data[
        data["quadrant"].isin(selected_groups)
        & (data["views"] >= minimum_views)
    ].copy()

    if subset.empty:
        st.warning("当前筛选条件下没有商品。")
        return

    a, b, c, d = st.columns(4)
    a.metric("全部商品数", f"{len(data):,}")
    b.metric("筛选后商品数", f"{len(subset):,}")
    c.metric("筛选后浏览次数", f"{subset['views'].sum():,}")
    d.metric("筛选后购买次数", f"{subset['purchases'].sum():,}")

    st.markdown("#### 原始商品分组概况")

    summary = (
        subset.groupby("quadrant")
        .agg(
            商品数=("item_id", "count"),
            浏览次数=("views", "sum"),
            购买次数=("purchases", "sum"),
            平均浏览次数=("views", "mean"),
        )
        .reset_index()
    )

    summary["购买浏览次数比(%)"] = (
        summary["购买次数"]
        / summary["浏览次数"] * 100
    )

    st.dataframe(
        summary,
        hide_index=True,
        use_container_width=True,
    )

    fig_group = px.bar(
        summary,
        x="quadrant",
        y="商品数",
        text="商品数",
        title="不同原始分组的商品数量",
    )
    fig_group.update_layout(height=390)
    st.plotly_chart(fig_group, use_container_width=True)

    st.markdown("#### 商品浏览次数与购买/浏览次数比")

    # Explicitly select the most-viewed products rather than
    # pretending the displayed points represent the whole dataset.
    plot_data = subset.nlargest(sample_n, "views").copy()
    plot_data["商品 ID"] = plot_data["item_id"].astype(str)

    fig_scatter = px.scatter(
        plot_data,
        x="views",
        y="view_to_purchase_pct",
        color="quadrant",
        custom_data=[
            "商品 ID", "category_id",
            "purchases", "users",
        ],
        title="当前筛选范围内浏览次数最高的商品",
        labels={
            "views": "浏览次数",
            "view_to_purchase_pct": "购买/浏览次数比 (%)",
            "quadrant": "原始分组",
        },
    )

    fig_scatter.update_traces(
        hovertemplate=(
            "浏览次数：%{x:,}<br>"
            "购买/浏览次数比：%{y:.3f}%<br>"
            "商品 ID：%{customdata[0]}<br>"
            "类目 ID：%{customdata[1]}<br>"
            "购买次数：%{customdata[2]}<br>"
            "涉及用户数：%{customdata[3]}"
            "<extra></extra>"
        )
    )
    fig_scatter.update_layout(height=500)

    fig_scatter.add_vline(
        x=30,
        line_dash="dot",
        annotation_text="原始分组界限：30 次浏览",
    )

    st.plotly_chart(fig_scatter, use_container_width=True)

    st.caption(
        "散点图只展示浏览次数最高的部分商品，不代表随机抽样。"
        "不同颜色表示源文件已有的两类分组。"
        "购买/浏览次数比可能超过 100%，不能解释为购买概率。"
    )

    st.markdown("#### 商品统计明细")

    display_columns = [
        "item_id", "category_id", "views",
        "purchases", "users",
        "view_to_purchase_pct", "quadrant",
    ]

    sort_choice = st.selectbox(
        "明细排序",
        ["浏览次数", "购买次数", "购买/浏览次数比"],
        key="d9_sort",
    )

    sort_column = {
        "浏览次数": "views",
        "购买次数": "purchases",
        "购买/浏览次数比": "view_to_purchase_pct",
    }[sort_choice]

    sorted_data = subset.sort_values(
        sort_column, ascending=False
    )

    st.dataframe(
        sorted_data[display_columns].head(100),
        hide_index=True,
        use_container_width=True,
    )

    st.caption("页面预览前 100 条，下载包含全部筛选结果。")

    st.download_button(
        "下载筛选后的商品数据 CSV",
        data=subset[display_columns].to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="filtered_item_exposure.csv",
        mime="text/csv",
        key="d9_download",
    )
