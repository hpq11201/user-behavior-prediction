
"""Dashboard 1: activity level and category preferences."""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
CSV_PATH = (
    ROOT / "reports" / "dashboard1"
    / "12_activity_category_preference.csv"
)

LEVELS = ["Low", "Medium", "High"]
LEVEL_NAMES = {
    "Low": "低活跃",
    "Medium": "中活跃",
    "High": "高活跃",
}


@st.cache_data
def load_preference_data():
    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"找不到文件：{CSV_PATH}")

    data = pd.read_csv(CSV_PATH)

    required = {
        "activity_level",
        "category_id",
        "behavior_count",
        "label",
    }

    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"缺少字段：{sorted(missing)}")

    if data[list(required)].isna().any().any():
        raise ValueError("数据存在缺失值")

    if not data["activity_level"].isin(LEVELS).all():
        raise ValueError("存在未知的活跃度等级")

    if data.duplicated(
        ["activity_level", "category_id"]
    ).any():
        raise ValueError("存在重复的活跃度与类目组合")

    if (data["behavior_count"] < 0).any():
        raise ValueError("行为次数不能为负数")

    counts = data.groupby("activity_level").size()
    if any(counts.get(level, 0) != 5 for level in LEVELS):
        raise ValueError("每个活跃度分组应包含 5 个类目")

    data = data.copy()
    data["活跃度"] = data["activity_level"].map(LEVEL_NAMES)
    data["类目 ID"] = data["category_id"].astype(str)

    return data


def show_activity_preference():
    st.divider()
    st.subheader("12｜用户活跃度与商品类目偏好")

    st.caption(
        "展示低、中、高活跃度分组分别排名前 5 "
        "的商品类目及对应行为次数。"
    )

    try:
        data = load_preference_data()
    except (FileNotFoundError, ValueError) as error:
        st.error(str(error))
        return

    st.sidebar.divider()
    st.sidebar.subheader("类目偏好筛选")

    selected_levels = st.sidebar.multiselect(
        "选择活跃度分组",
        LEVELS,
        default=LEVELS,
        format_func=lambda x: LEVEL_NAMES[x],
        key="d12_levels",
    )

    chart_type = st.sidebar.radio(
        "展示方式",
        ["分组排行榜", "类目对比", "Top 5 组内占比"],
        key="d12_chart_type",
    )

    subset = data[
        data["activity_level"].isin(selected_levels)
    ].copy()

    if subset.empty:
        st.warning("当前没有选择任何活跃度分组。")
        return

    level_order = [
        LEVEL_NAMES[level]
        for level in LEVELS
        if level in selected_levels
    ]

    top5_total = int(subset["behavior_count"].sum())

    cards = st.columns(3)
    cards[0].metric("活跃度分组数", subset["activity_level"].nunique())
    cards[1].metric("显示的类目记录", f"{len(subset)}")
    cards[2].metric(
        "所选 Top 5 类目行为次数合计",
        f"{top5_total:,}",
    )

    st.caption(
        "行为次数合计仅包含各活跃度组的 Top 5 类目，"
        "不是各活跃度组的全部行为次数。"
    )

    st.markdown("#### 不同活跃度分组的类目表现")

    if chart_type == "分组排行榜":
        plot_data = subset.sort_values(
            "behavior_count",
            ascending=False,
        )

        fig = px.bar(
            plot_data,
            x="类目 ID",
            y="behavior_count",
            color="活跃度",
            facet_col="活跃度",
            facet_col_wrap=3,
            category_orders={"活跃度": level_order},
            labels={
                "behavior_count": "行为次数",
            },
            hover_data=["category_id", "label"],
            title="各活跃度分组的 Top 5 类目",
        )
        fig.update_xaxes(type="category")
        fig.update_layout(height=460)

    elif chart_type == "类目对比":
        fig = px.bar(
            subset,
            x="类目 ID",
            y="behavior_count",
            color="活跃度",
            barmode="group",
            category_orders={"活跃度": level_order},
            labels={
                "behavior_count": "行为次数",
            },
            title="不同活跃度组在已有 Top 类目上的行为次数",
        )
        fig.update_xaxes(type="category")
        fig.update_layout(height=460)

    else:
        plot_data = subset.copy()

        # Only normalize within each group's reported Top 5.
        group_totals = plot_data.groupby(
            "activity_level"
        )["behavior_count"].transform("sum")

        plot_data["Top 5 组内占比(%)"] = (
            plot_data["behavior_count"]
            / group_totals
            * 100
        )

        fig = px.bar(
            plot_data,
            x="活跃度",
            y="Top 5 组内占比(%)",
            color="类目 ID",
            barmode="stack",
            category_orders={"活跃度": level_order},
            hover_data=["behavior_count"],
            title="各活跃度组 Top 5 类目的内部构成",
        )
        fig.update_layout(height=460)

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "活跃度组之间的行为次数不能直接解释为"
        "人均偏好强度。图中的百分比仅以各组"
        "已列出的 Top 5 类目行为次数为分母。"
    )

    st.markdown("#### 三组类目重合情况")

    category_sets = {
        level: set(
            data.loc[
                data["activity_level"] == level,
                "category_id",
            ]
        )
        for level in LEVELS
    }

    common = set.intersection(*category_sets.values())

    st.metric(
        "三个活跃度组共同出现的类目数量",
        len(common),
    )

    if common:
        st.write(
            "共同出现的类目 ID："
            + "、".join(str(x) for x in sorted(common))
        )

    st.markdown("#### 类目偏好统计明细")

    detail = subset[
        [
            "活跃度",
            "category_id",
            "behavior_count",
            "label",
        ]
    ].rename(
        columns={
            "category_id": "类目 ID",
            "behavior_count": "行为次数",
            "label": "源文件标签",
        }
    )

    st.dataframe(
        detail,
        hide_index=True,
        use_container_width=True,
    )

    st.download_button(
        "下载当前类目偏好 CSV",
        data=detail.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="activity_category_preference.csv",
        mime="text/csv",
        key="d12_download",
    )
