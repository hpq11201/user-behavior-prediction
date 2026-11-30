
"""Dashboard 1 - Category long-tail and Pareto analysis."""

from pathlib import Path
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "reports" / "dashboard1" / "08_category_long_tail.csv"


@st.cache_data(show_spinner="正在读取类目长尾数据...")
def load_longtail():
    if not CSV_PATH.is_file():
        raise FileNotFoundError(f"未找到文件：{CSV_PATH}")

    df = pd.read_csv(CSV_PATH)

    required = {
        "category_id",
        "total_behaviors",
        "views",
        "purchases",
        "users",
        "items",
        "view_to_purchase_pct",
        "cumulative_behavior_share",
        "cumulative_purchase_share",
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"缺少字段：{sorted(missing)}")

    if df["category_id"].duplicated().any():
        raise ValueError("category_id 存在重复")

    for col in ["total_behaviors", "views", "purchases"]:
        if df[col].isna().any() or (df[col] < 0).any():
            raise ValueError(f"{col} 存在空值或负数")

    df = df.sort_values(
        ["total_behaviors", "category_id"],
        ascending=[False, True],
        kind="stable",
    ).reset_index(drop=True)

    if df.empty:
        raise ValueError("长尾分析 CSV 为空")

    # Recalculate cumulative shares directly from source counts.
    total_behavior = df["total_behaviors"].sum()
    total_purchase = df["purchases"].sum()

    if total_behavior <= 0 or total_purchase <= 0:
        raise ValueError("累计行为或购买次数不能为零")

    df["cumulative_behavior_share"] = (
        df["total_behaviors"].cumsum() / total_behavior
    )
    df["cumulative_purchase_share"] = (
        df["purchases"].cumsum() / total_purchase
    )

    df["rank"] = np.arange(1, len(df) + 1)
    df["category_percent"] = df["rank"] / len(df) * 100
    df["behavior_percent"] = (
        df["cumulative_behavior_share"] * 100
    )
    df["purchase_percent"] = (
        df["cumulative_purchase_share"] * 100
    )

    return df


def show_category_longtail():
    st.divider()
    st.subheader("08｜商品类目长尾分析")
    st.caption(
        "按类目累计行为次数由高到低排序，"
        "观察少数类目对行为与购买次数的累计贡献。"
    )

    try:
        data = load_longtail()
    except (FileNotFoundError, ValueError) as error:
        st.error(str(error))
        return

    n = len(data)

    st.sidebar.divider()
    st.sidebar.subheader("类目长尾分析筛选")

    top_percent = st.sidebar.slider(
        "分析排名前百分之多少的类目",
        min_value=1,
        max_value=100,
        value=10,
        step=1,
        key="longtail_top_percent",
    )

    target_share = st.sidebar.slider(
        "累计贡献目标 (%)",
        min_value=50,
        max_value=99,
        value=80,
        step=1,
        key="longtail_target",
    )

    top_n = math.ceil(n * top_percent / 100)
    top_data = data.iloc[:top_n].copy()

    behavior_share = float(
        top_data["cumulative_behavior_share"].iloc[-1] * 100
    )
    purchase_share = float(
        top_data["cumulative_purchase_share"].iloc[-1] * 100
    )

    behavior_target_count = int(
        np.searchsorted(
            data["behavior_percent"].to_numpy(),
            target_share,
            side="left",
        )
        + 1
    )

    purchase_target_count = int(
        np.searchsorted(
            data["purchase_percent"].to_numpy(),
            target_share,
            side="left",
        )
        + 1
    )

    a, b, c, d = st.columns(4)

    a.metric("全部类目数", f"{n:,}")
    b.metric("当前 Top 类目数", f"{top_n:,}")
    c.metric("累计行为贡献", f"{behavior_share:.2f}%")
    d.metric("累计购买贡献", f"{purchase_share:.2f}%")

    st.markdown("#### 类目累计贡献曲线（Pareto）")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=np.r_[0, data["category_percent"].to_numpy()],
            y=np.r_[0, data["behavior_percent"].to_numpy()],
            mode="lines",
            name="累计行为贡献",
            line=dict(width=3),
            hovertemplate=(
                "类目排名占比：%{x:.2f}%<br>"
                "累计行为贡献：%{y:.2f}%"
                "<extra></extra>"
            ),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=np.r_[0, data["category_percent"].to_numpy()],
            y=np.r_[0, data["purchase_percent"].to_numpy()],
            mode="lines",
            name="累计购买贡献",
            line=dict(width=3, dash="dash"),
            hovertemplate=(
                "类目排名占比：%{x:.2f}%<br>"
                "累计购买贡献：%{y:.2f}%"
                "<extra></extra>"
            ),
        )
    )

    fig.add_hline(
        y=target_share,
        line_dash="dot",
        annotation_text=f"目标 {target_share}%",
    )
    fig.add_vline(
        x=top_n / n * 100,
        line_dash="dot",
        annotation_text=f"Top {top_percent}%",
    )

    fig.update_layout(
        title="商品类目累计行为及购买贡献",
        xaxis_title="按行为次数排序的类目累计占比 (%)",
        yaxis_title="累计贡献 (%)",
        height=500,
        hovermode="x unified",
        xaxis=dict(range=[0, 100]),
        yaxis=dict(range=[0, 105]),
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### 达到目标贡献所需的类目数")

    result = pd.DataFrame(
        [
            {
                "指标": "累计行为次数",
                "目标贡献": f"{target_share}%",
                "需要类目数": behavior_target_count,
                "类目占比(%)": round(
                    behavior_target_count / n * 100, 2
                ),
            },
            {
                "指标": "累计购买次数",
                "目标贡献": f"{target_share}%",
                "需要类目数": purchase_target_count,
                "类目占比(%)": round(
                    purchase_target_count / n * 100, 2
                ),
            },
        ]
    )

    st.dataframe(
        result,
        hide_index=True,
        use_container_width=True,
    )

    st.caption(
        "两个指标都采用同一排序：按类目累计行为次数从高到低。"
        "购买贡献曲线未按购买次数重新排序，"
        "因此不能理解为购买次数排序下的最优集中度。"
    )

    st.markdown("#### Top 类目与其他类目的贡献")

    contribution = pd.DataFrame(
        {
            "范围": [
                f"排名前 {top_percent}%",
                "其他类目",
            ],
            "行为次数贡献 (%)": [
                behavior_share,
                100 - behavior_share,
            ],
            "购买次数贡献 (%)": [
                purchase_share,
                100 - purchase_share,
            ],
        }
    )

    fig2 = go.Figure()

    for column in [
        "行为次数贡献 (%)",
        "购买次数贡献 (%)",
    ]:
        fig2.add_trace(
            go.Bar(
                name=column,
                x=contribution["范围"],
                y=contribution[column],
                hovertemplate="%{x}<br>%{y:.2f}%<extra></extra>",
            )
        )

    fig2.update_layout(
        barmode="group",
        title="选定 Top 类目与其他类目的贡献对比",
        yaxis_title="贡献比例 (%)",
        height=400,
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.markdown("#### 类目长尾统计明细")

    display = top_data[
        [
            "rank",
            "category_id",
            "total_behaviors",
            "views",
            "purchases",
            "cumulative_behavior_share",
            "cumulative_purchase_share",
        ]
    ].copy()

    display["cumulative_behavior_share"] *= 100
    display["cumulative_purchase_share"] *= 100

    display = display.rename(
        columns={
            "rank": "排名",
            "category_id": "类目 ID",
            "total_behaviors": "累计行为次数",
            "views": "浏览次数",
            "purchases": "购买次数",
            "cumulative_behavior_share": "累计行为贡献 (%)",
            "cumulative_purchase_share": "累计购买贡献 (%)",
        }
    )

    st.dataframe(
        display.head(100),
        hide_index=True,
        use_container_width=True,
    )
    st.caption(
        "页面仅预览当前 Top 范围内的前 100 条，"
        "下载包含当前 Top 范围内的全部类目。"
    )

    st.download_button(
        "下载当前 Top 类目数据 CSV",
        data=display.to_csv(index=False).encode("utf-8-sig"),
        file_name="category_longtail_top.csv",
        mime="text/csv",
        key="longtail_download",
    )
