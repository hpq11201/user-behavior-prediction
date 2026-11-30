
"""Dashboard 1: behavior transition matrix."""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
CSV_PATH = (
    ROOT / "reports" / "dashboard1"
    / "10_behavior_transition_matrix.csv"
)

BEHAVIORS = {
    1: "浏览",
    2: "收藏",
    3: "加购",
    4: "购买",
}
ORDER = list(BEHAVIORS.values())


@st.cache_data
def load_transitions():
    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"找不到文件：{CSV_PATH}")

    data = pd.read_csv(CSV_PATH)

    required = {
        "behavior_type",
        "next_behavior",
        "transition_count",
        "transition_probability",
    }
    missing = required - set(data.columns)

    if missing:
        raise ValueError(f"CSV 缺少字段：{sorted(missing)}")

    if data.duplicated(
        ["behavior_type", "next_behavior"]
    ).any():
        raise ValueError("存在重复的行为转移组合")

    if (
        not data["behavior_type"].isin(BEHAVIORS).all()
        or not data["next_behavior"].isin(BEHAVIORS).all()
    ):
        raise ValueError("存在未知行为编码")

    if len(data) != 16:
        raise ValueError("预期应有 16 种转移组合")

    if data["transition_count"].isna().any():
        raise ValueError("转移次数存在空值")

    if (data["transition_count"] < 0).any():
        raise ValueError("转移次数不能为负数")

    # Recalculate probabilities from actual transition counts.
    row_totals = data.groupby(
        "behavior_type"
    )["transition_count"].transform("sum")

    if (row_totals == 0).any():
        raise ValueError("存在没有转移记录的行为类型")

    data["实际转移比例"] = (
        data["transition_count"] / row_totals
    )

    # Check whether the probabilities in the original CSV agree.
    if not np.allclose(
        data["实际转移比例"],
        data["transition_probability"],
        atol=0.000001,
    ):
        raise ValueError("CSV 中的转移比例与次数不一致")

    data["当前行为"] = data["behavior_type"].map(BEHAVIORS)
    data["下一行为"] = data["next_behavior"].map(BEHAVIORS)
    data["转移比例(%)"] = data["实际转移比例"] * 100

    return data


def show_behavior_transitions():
    st.divider()
    st.subheader("10｜用户行为转移矩阵")

    st.caption(
        "分析浏览、收藏、加购和购买之间的相邻行为转移。"
        "转移比例以当前行为的全部下一步转移次数为分母，"
        "不是用户级最终购买转化率。"
    )

    try:
        data = load_transitions()
    except (FileNotFoundError, ValueError) as error:
        st.error(str(error))
        return

    st.sidebar.divider()
    st.sidebar.subheader("行为转移分析")

    metric_name = st.sidebar.radio(
        "矩阵展示指标",
        ["转移比例 (%)", "转移次数"],
        key="d10_metric",
    )

    selected_behavior = st.sidebar.selectbox(
        "查看哪个行为的下一步去向",
        ORDER,
        key="d10_behavior",
    )

    total_transitions = int(data["transition_count"].sum())

    browse_repeat = data.loc[
        (data["behavior_type"] == 1)
        & (data["next_behavior"] == 1),
        "实际转移比例",
    ].iloc[0]

    cart_to_buy = data.loc[
        (data["behavior_type"] == 3)
        & (data["next_behavior"] == 4),
        "实际转移比例",
    ].iloc[0]

    cards = st.columns(4)
    cards[0].metric("行为类型数", "4")
    cards[1].metric("转移组合数", "16")
    cards[2].metric("转移记录总次数", f"{total_transitions:,}")
    cards[3].metric(
        "加购→购买转移比例",
        f"{cart_to_buy * 100:.2f}%",
    )

    value_col = (
        "转移比例(%)"
        if metric_name == "转移比例 (%)"
        else "transition_count"
    )

    matrix = data.pivot(
        index="当前行为",
        columns="下一行为",
        values=value_col,
    ).reindex(index=ORDER, columns=ORDER)

    st.markdown("#### 行为转移热力图")

    if metric_name == "转移比例 (%)":
        heatmap_text = matrix.round(2)
        colorbar_title = "转移比例 (%)"
        hoverformat = ".2f"
    else:
        heatmap_text = matrix.astype(int)
        colorbar_title = "转移次数"
        hoverformat = ",.0f"

    fig = px.imshow(
        matrix,
        x=ORDER,
        y=ORDER,
        text_auto=False,
        color_continuous_scale="Blues",
        labels={
            "x": "下一行为",
            "y": "当前行为",
            "color": colorbar_title,
        },
        title=f"行为转移矩阵：{metric_name}",
        aspect="auto",
    )

    fig.update_traces(
        text=heatmap_text.to_numpy(),
        texttemplate="%{text}",
        hovertemplate=(
            "当前行为：%{y}<br>"
            "下一行为：%{x}<br>"
            f"{metric_name}：%{{z:{hoverformat}}}"
            "<extra></extra>"
        ),
    )
    fig.update_layout(height=480)

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "每行代表当前行为，所有下一行为的转移比例之和约为 100%。"
        "切换展示指标可以分别查看比例和次数。"
    )

    st.markdown(
        f"#### 当前行为「{selected_behavior}」的下一步去向"
    )

    selected_data = data.loc[
        data["当前行为"] == selected_behavior
    ].copy()

    selected_data["下一行为"] = pd.Categorical(
        selected_data["下一行为"],
        categories=ORDER,
        ordered=True,
    )
    selected_data = selected_data.sort_values("下一行为")

    bar = px.bar(
        selected_data,
        x="下一行为",
        y=value_col,
        text=value_col,
        title=f"{selected_behavior}之后的下一行为分布",
        labels={
            value_col: metric_name,
        },
        category_orders={"下一行为": ORDER},
    )

    bar.update_traces(
        texttemplate=(
            "%{y:.2f}"
            if metric_name == "转移比例 (%)"
            else "%{y:,.0f}"
        ),
        textposition="outside",
    )
    bar.update_layout(height=430)

    st.plotly_chart(bar, use_container_width=True)

    st.markdown("#### 行为转移数据明细")

    detail = data[
        [
            "当前行为",
            "下一行为",
            "transition_count",
            "转移比例(%)",
        ]
    ].rename(
        columns={
            "transition_count": "转移次数",
        }
    )

    st.dataframe(
        detail,
        hide_index=True,
        use_container_width=True,
    )

    st.info(
        f"浏览→浏览的转移比例为 {browse_repeat * 100:.2f}%；"
        f"加购→购买为 {cart_to_buy * 100:.2f}%。"
        "这些是相邻行为转移统计，"
        "不能直接解释成用户最终购买概率。"
    )

    st.download_button(
        "下载行为转移矩阵 CSV",
        data=detail.to_csv(index=False).encode("utf-8-sig"),
        file_name="behavior_transition_matrix.csv",
        mime="text/csv",
        key="d10_download",
    )
