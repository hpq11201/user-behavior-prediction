
"""Interactive user behavior and model evaluation dashboards."""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "reports" / "dashboard1"

WEEKDAYS = [
    "星期一", "星期二", "星期三", "星期四",
    "星期五", "星期六", "星期日",
]

TREND_METRICS = {
    "行为总次数": "total_behaviors",
    "日活跃用户数 DAU": "dau",
    "购买次数": "purchases",
}

CATEGORY_METRICS = {
    "累计行为次数": "total_behaviors",
    "浏览次数": "views",
    "购买次数": "purchases",
    "涉及用户数": "users",
    "涉及商品数": "items",
    "购买/浏览次数比 (%)": "view_to_purchase_pct",
}

st.set_page_config(
    page_title="用户行为购买预测分析平台",
    page_icon="📊",
    layout="wide",
)

st.title("用户行为购买预测分析平台")
st.caption("基于真实项目 CSV 的 Streamlit 交互式双看板")


@st.cache_data
def read_csv(filename, required):
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"找不到数据文件：{path}")

    data = pd.read_csv(path)
    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError(f"{filename} 缺少字段：{sorted(missing)}")
    return data


def load_hourly(filename, fields):
    data = read_csv(
        filename, ["weekday_num", "hour"] + fields
    )

    if data[["weekday_num", "hour"]].isna().any().any():
        raise ValueError(f"{filename} 存在空的时间字段")
    if not data["weekday_num"].between(0, 6).all():
        raise ValueError(f"{filename} 星期编号无效")
    if not data["hour"].between(0, 23).all():
        raise ValueError(f"{filename} 小时编号无效")
    if data.duplicated(["weekday_num", "hour"]).any():
        raise ValueError(f"{filename} 存在重复的星期小时组合")
    return data


def download_csv(data, label, filename, key):
    st.download_button(
        label,
        data=data.to_csv(index=False).encode("utf-8-sig"),
        file_name=filename,
        mime="text/csv",
        key=key,
    )


def make_heatmap(data, field, days, hours, title, percent=False):
    day_indices = [
        i for i, day in enumerate(WEEKDAYS) if day in days
    ]
    subset = data[
        data["weekday_num"].isin(day_indices)
        & data["hour"].between(*hours)
    ]

    hours_list = list(range(hours[0], hours[1] + 1))

    pivot = subset.pivot(
        index="weekday_num",
        columns="hour",
        values=field,
    ).reindex(
        index=day_indices,
        columns=hours_list,
    )

    number_format = "%{z:.3f}%" if percent else "%{z:,.0f}"

    fig = go.Figure(
        go.Heatmap(
            z=pivot.to_numpy(),
            x=[f"{hour:02d}:00" for hour in hours_list],
            y=[WEEKDAYS[i] for i in day_indices],
            colorscale="YlOrRd" if percent else "Blues",
            colorbar=dict(
                title="百分比 (%)" if percent else "行为次数"
            ),
            hovertemplate=(
                "星期：%{y}<br>小时：%{x}<br>"
                "数值：" + number_format + "<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="小时",
        yaxis_title="星期",
        height=450,
    )
    fig.update_yaxes(autorange="reversed")
    return fig


def show_hourly_sections(activity, conversion):
    st.sidebar.subheader("小时行为筛选")
    days = st.sidebar.multiselect(
        "选择星期", WEEKDAYS, default=WEEKDAYS
    )
    hours = st.sidebar.slider(
        "选择小时范围", 0, 23, (0, 23)
    )

    day_indices = [
        i for i, day in enumerate(WEEKDAYS) if day in days
    ]

    a = activity[
        activity["weekday_num"].isin(day_indices)
        & activity["hour"].between(*hours)
    ]
    c = conversion[
        conversion["weekday_num"].isin(day_indices)
        & conversion["hour"].between(*hours)
    ]

    if a.empty or c.empty:
        st.warning("当前小时筛选条件下没有数据。")
        return

    total = int(a["behavior_count"].sum())
    views = int(c["views"].sum())
    purchases = int(c["purchases"].sum())
    ratio = 100 * purchases / views if views else 0.0

    cards = st.columns(4)
    cards[0].metric("累计行为次数", f"{total:,}")
    cards[1].metric("浏览次数", f"{views:,}")
    cards[2].metric("购买次数", f"{purchases:,}")
    cards[3].metric("购买/浏览次数比", f"{ratio:.3f}%")

    st.subheader("01｜每周小时活跃度热力图")
    st.plotly_chart(
        make_heatmap(
            activity, "behavior_count", days, hours,
            "每周小时活跃度分布",
        ),
        use_container_width=True,
    )
    st.caption("统计累计行为次数，不是独立用户人数。")

    st.divider()
    st.subheader("02｜每周小时购买/浏览次数比热力图")
    st.plotly_chart(
        make_heatmap(
            conversion, "view_to_purchase_pct",
            days, hours, "每周小时购买/浏览次数比",
            percent=True,
        ),
        use_container_width=True,
    )
    st.caption(
        "同一星期和小时分组的购买次数 / 浏览次数 × 100%。"
        "不是严格的用户级漏斗转化率。"
    )

    with st.expander("查看小时分析数据"):
        tab1, tab2 = st.tabs(["活跃度", "购买/浏览次数比"])
        with tab1:
            st.dataframe(a, hide_index=True, use_container_width=True)
            download_csv(a, "下载活跃度 CSV", "activity.csv", "dl01")
        with tab2:
            st.dataframe(c, hide_index=True, use_container_width=True)
            download_csv(c, "下载次数比 CSV", "conversion.csv", "dl02")


def show_daily_trend(trend):
    st.divider()
    st.subheader("03｜工作日与周末行为趋势")
    st.caption("每日趋势筛选与小时筛选相互独立。")

    trend = trend.copy()
    trend["event_date"] = pd.to_datetime(
        trend["event_date"], errors="raise"
    )
    trend = trend.sort_values("event_date")

    st.sidebar.divider()
    st.sidebar.subheader("每日趋势筛选")

    metric_name = st.sidebar.selectbox(
        "选择分析指标", list(TREND_METRICS)
    )
    metric = TREND_METRICS[metric_name]

    day_types = st.sidebar.multiselect(
        "选择日期类型",
        ["Weekday", "Weekend"],
        default=["Weekday", "Weekend"],
        format_func=lambda x: (
            "工作日" if x == "Weekday" else "周末"
        ),
    )

    first = trend["event_date"].min().date()
    last = trend["event_date"].max().date()
    dates = st.sidebar.date_input(
        "日期范围", (first, last),
        min_value=first, max_value=last,
    )

    if isinstance(dates, (tuple, list)) and len(dates) == 2:
        begin, finish = dates
    else:
        begin, finish = first, last

    subset = trend[
        trend["day_type"].isin(day_types)
        & (trend["event_date"].dt.date >= begin)
        & (trend["event_date"].dt.date <= finish)
    ].copy()

    if subset.empty:
        st.warning("当前筛选条件下没有每日趋势数据。")
        return

    fig = px.line(
        subset, x="event_date", y=metric,
        markers=True,
        title=f"每日{metric_name}变化趋势",
        labels={"event_date": "日期", metric: metric_name},
    )
    fig.update_layout(height=450)
    st.plotly_chart(fig, use_container_width=True)

    comparison = (
        subset.groupby("day_type")[metric]
        .agg(["count", "mean", "max"])
        .reset_index()
    )
    comparison["day_type"] = comparison["day_type"].map(
        {"Weekday": "工作日", "Weekend": "周末"}
    )
    comparison.columns = [
        "日期类型", "天数", "日均值", "单日最高值"
    ]

    st.markdown("#### 工作日与周末对比")
    st.dataframe(comparison, hide_index=True, use_container_width=True)
    st.caption("使用日均值比较，避免不同日期类型天数差异。")

    with st.expander("查看每日趋势原始数据"):
        st.dataframe(subset, hide_index=True, use_container_width=True)
        download_csv(subset, "下载趋势 CSV", "daily.csv", "dl03")


def show_user_activity(users):
    st.divider()
    st.subheader("04｜用户活跃度分布")

    st.sidebar.divider()
    st.sidebar.subheader("用户活跃度筛选")

    minimum = int(users["total_behaviors"].min())
    maximum = int(users["total_behaviors"].max())

    selected_range = st.sidebar.slider(
        "用户累计行为次数",
        minimum, maximum, (minimum, maximum),
    )
    subset = users[
        users["total_behaviors"].between(*selected_range)
    ].copy()

    if subset.empty:
        st.warning("当前活跃度筛选范围没有用户。")
        return

    cards = st.columns(4)
    cards[0].metric("用户数", f"{len(subset):,}")
    cards[1].metric(
        "平均行为次数", f"{subset['total_behaviors'].mean():,.1f}"
    )
    cards[2].metric(
        "行为次数中位数", f"{subset['total_behaviors'].median():,.0f}"
    )
    cards[3].metric(
        "零购买用户数",
        f"{int((subset['purchase_count'] == 0).sum()):,}",
    )

    bins = st.select_slider(
        "活跃度直方图分箱数",
        [20, 30, 50, 80, 100], value=50,
    )
    log_y = st.checkbox("活跃度图使用对数纵轴")

    fig = px.histogram(
        subset, x="total_behaviors", nbins=bins,
        title="用户累计行为次数分布",
    )
    fig.update_layout(
        height=450,
        xaxis_title="单用户累计行为次数",
        yaxis_title="用户数",
    )
    if log_y:
        fig.update_yaxes(type="log")
    st.plotly_chart(fig, use_container_width=True)

    labels = [
        "0–100 次", "101–500 次", "501–1,000 次",
        "1,001–3,000 次", "3,000 次以上",
    ]
    subset["活跃度分组"] = pd.cut(
        subset["total_behaviors"],
        bins=[-1, 100, 500, 1000, 3000, np.inf],
        labels=labels,
    )

    grouped = (
        subset.groupby("活跃度分组", observed=True)
        .agg(
            用户数=("user_id", "count"),
            平均行为次数=("total_behaviors", "mean"),
            平均购买次数=("purchase_count", "mean"),
        )
        .reset_index()
    )

    st.markdown("#### 不同活跃度分组的购买行为")
    st.plotly_chart(
        px.bar(
            grouped,
            x="活跃度分组", y="平均购买次数",
            hover_data=["用户数", "平均行为次数"],
        ),
        use_container_width=True,
    )
    st.dataframe(grouped, hide_index=True, use_container_width=True)
    st.caption("分组均值不代表购买概率，也不证明因果关系。")

    with st.expander("查看用户活跃度数据"):
        st.dataframe(subset.head(1000), hide_index=True)
        download_csv(
            subset, "下载用户活跃度 CSV",
            "user_activity.csv", "dl04",
        )


def show_purchase_distribution(buyers):
    st.divider()
    st.subheader("05｜用户购买次数分布")
    st.caption(
        "以用户累计购买行为次数为单位。"
        "购买行为次数不一定等于真实订单笔数。"
    )

    st.sidebar.divider()
    st.sidebar.subheader("购买次数筛选")

    maximum = int(buyers["purchase_count"].max())
    selected_range = st.sidebar.slider(
        "用户累计购买次数", 0, maximum, (0, maximum)
    )

    subset = buyers[
        buyers["purchase_count"].between(*selected_range)
    ].copy()

    if subset.empty:
        st.warning("当前购买次数范围没有用户。")
        return

    total_purchases = int(subset["purchase_count"].sum())
    cards = st.columns(4)
    cards[0].metric("筛选后用户数", f"{len(subset):,}")
    cards[1].metric("累计购买次数", f"{total_purchases:,}")
    cards[2].metric(
        "零购买用户数",
        f"{int((subset['purchase_count'] == 0).sum()):,}",
    )
    cards[3].metric(
        "平均购买次数", f"{subset['purchase_count'].mean():.2f}"
    )

    bins = st.select_slider(
        "购买次数直方图分箱数",
        [20, 30, 50, 80, 100],
        value=50, key="purchase_bins",
    )
    log_y = st.checkbox(
        "购买次数图使用对数纵轴", key="purchase_log"
    )

    fig = px.histogram(
        subset, x="purchase_count", nbins=bins,
        title="用户累计购买次数分布",
    )
    fig.update_layout(
        height=450, xaxis_title="单用户累计购买次数",
        yaxis_title="用户数",
    )
    if log_y:
        fig.update_yaxes(type="log")
    st.plotly_chart(fig, use_container_width=True)

    subset["购买频次分组"] = pd.cut(
        subset["purchase_count"],
        bins=[-1, 0, 5, 10, 20, 50, np.inf],
        labels=[
            "0 次", "1–5 次", "6–10 次",
            "11–20 次", "21–50 次", "51 次及以上",
        ],
    )

    grouped = (
        subset.groupby("购买频次分组", observed=True)
        .agg(
            用户数=("user_id", "count"),
            累计购买次数=("purchase_count", "sum"),
            平均购买次数=("purchase_count", "mean"),
        )
        .reset_index()
    )

    grouped["用户占比(%)"] = (
        grouped["用户数"] / len(subset) * 100
    )
    grouped["购买次数贡献(%)"] = (
        grouped["累计购买次数"] / total_purchases * 100
        if total_purchases else 0.0
    )

    st.markdown("#### 各购买频次组的用户分布")
    st.plotly_chart(
        px.bar(
            grouped,
            x="购买频次分组", y="用户数",
            hover_data=["用户占比(%)", "购买次数贡献(%)"],
        ),
        use_container_width=True,
    )
    st.dataframe(grouped, hide_index=True, use_container_width=True)

    with st.expander("查看购买次数原始数据"):
        st.dataframe(subset.head(1000), hide_index=True)
        download_csv(
            subset, "下载用户购买次数 CSV",
            "purchase_counts.csv", "dl05",
        )


def show_category_analysis(categories):
    st.divider()
    st.subheader("06｜商品类目分析")
    st.caption(
        "对商品类目的行为规模、购买次数和购买/浏览次数比进行分析。"
        "原始数据只有类目 ID，没有类目名称。"
    )

    if categories["category_id"].duplicated().any():
        st.error("类目数据存在重复的 category_id，请检查。")
        return

    number_columns = [
        "total_behaviors", "views", "purchases", "users", "items"
    ]

    if (categories[number_columns] < 0).any().any():
        st.error("类目统计出现负值，请核对原始数据。")
        return

    categories = categories.copy()

    # Always recompute the ratio from the original counts.
    # A zero denominator remains undefined, not zero percent.
    categories["view_to_purchase_pct"] = np.where(
        categories["views"] > 0,
        categories["purchases"]
        / categories["views"].replace(0, np.nan) * 100,
        np.nan,
    )

    st.sidebar.divider()
    st.sidebar.subheader("商品类目筛选")

    selected_metric_name = st.sidebar.selectbox(
        "类目排行榜指标", list(CATEGORY_METRICS)
    )
    selected_metric = CATEGORY_METRICS[selected_metric_name]

    min_views = st.sidebar.number_input(
        "最低浏览次数",
        min_value=0,
        max_value=int(categories["views"].max()),
        value=1000,
        step=100,
        help="限制小样本类目，尤其适用于购买/浏览次数比排名。",
    )

    top_n = st.sidebar.slider(
        "显示 Top N 类目", 5, 30, 10
    )

    subset = categories[
        categories["views"] >= min_views
    ].copy()

    if selected_metric == "view_to_purchase_pct":
        subset = subset.dropna(subset=[selected_metric])

    if subset.empty:
        st.warning("当前最低浏览次数筛选下没有可展示的类目。")
        return

    ranking = subset.nlargest(
        top_n, selected_metric
    ).copy()
    ranking["类目"] = ranking["category_id"].astype(str)

    cards = st.columns(4)
    cards[0].metric(
        "全部类目数", f"{len(categories):,}"
    )
    cards[1].metric(
        "符合筛选条件的类目数", f"{len(subset):,}"
    )
    cards[2].metric(
        "全部类目行为次数",
        f"{int(categories['total_behaviors'].sum()):,}",
    )
    cards[3].metric(
        "全部类目购买次数",
        f"{int(categories['purchases'].sum()):,}",
    )

    st.markdown(f"#### Top {len(ranking)} 类目：{selected_metric_name}")

    ranking = ranking.sort_values(
        selected_metric, ascending=True
    )

    fig = px.bar(
        ranking,
        x=selected_metric,
        y="类目",
        orientation="h",
        hover_data={
            "category_id": True,
            "total_behaviors": ":,",
            "views": ":,",
            "purchases": ":,",
            "users": ":,",
            "items": ":,",
            "view_to_purchase_pct": ":.3f",
            "类目": False,
        },
        labels={
            selected_metric: selected_metric_name,
            "类目": "商品类目 ID",
        },
        title=f"商品类目 {selected_metric_name} 排行榜",
    )

    fig.update_layout(
        height=max(430, 35 * len(ranking)),
        yaxis_title="商品类目 ID",
    )
    fig.update_yaxes(type="category")

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### 类目规模与购买行为关系")

    scatter = px.scatter(
        subset,
        x="views",
        y="purchases",
        hover_data=[
            "category_id", "users", "items",
            "view_to_purchase_pct",
        ],
        labels={
            "views": "浏览次数",
            "purchases": "购买次数",
        },
        title="商品类目浏览次数与购买次数",
        render_mode="webgl",
    )

    scatter.update_layout(height=460)
    st.plotly_chart(scatter, use_container_width=True)

    st.caption(
        "两张图均使用累计行为事件次数。"
        "购买/浏览次数比不是严格漏斗转化率。"
        "浏览次数为零的类目，其比率保留为空值。"
        "图表变化不能直接解释为因果关系。"
    )

    st.markdown("#### 类目排行榜明细")

    display_columns = [
        "category_id", "total_behaviors",
        "views", "purchases", "users",
        "items", "view_to_purchase_pct",
    ]

    st.dataframe(
        ranking.sort_values(
            selected_metric, ascending=False
        )[display_columns],
        hide_index=True,
        use_container_width=True,
    )

    with st.expander("查看及下载筛选后的全部类目数据"):
        st.dataframe(
            subset[display_columns],
            hide_index=True,
            use_container_width=True,
        )
        download_csv(
            subset[display_columns],
            "下载筛选后的类目 CSV",
            "filtered_categories.csv",
            "dl06",
        )


def dashboard_one():
    st.header("Dashboard 1｜用户行为分析")

    try:
        activity = load_hourly(
            "01_hourly_activity_heatmap.csv",
            ["behavior_count"],
        )
        conversion = load_hourly(
            "02_hourly_conversion_heatmap.csv",
            ["views", "purchases", "view_to_purchase_pct"],
        )
        trend = read_csv(
            "03_weekday_weekend_behavior_trend.csv",
            [
                "event_date", "day_type",
                "total_behaviors", "dau", "purchases",
            ],
        )
        users = read_csv(
            "04_user_activity_distribution.csv",
            ["user_id", "total_behaviors", "purchase_count"],
        )
        buyers = read_csv(
            "05_purchase_count_distribution.csv",
            ["user_id", "purchase_count"],
        )
        categories = read_csv(
            "06_category_summary.csv",
            [
                "category_id", "total_behaviors",
                "views", "purchases", "users",
                "items", "view_to_purchase_pct",
            ],
        )
    except (FileNotFoundError, ValueError) as error:
        st.error(str(error))
        st.stop()

    show_hourly_sections(activity, conversion)
    show_daily_trend(trend)
    show_user_activity(users)
    show_purchase_distribution(buyers)
    show_category_analysis(categories)


dashboard = st.sidebar.radio(
    "选择看板",
    [
        "Dashboard 1｜用户行为分析",
        "Dashboard 2｜模型评估",
    ],
)

if dashboard.startswith("Dashboard 1"):
    dashboard_one()
else:
    st.header("Dashboard 2｜模型评估")
    st.info("后续接入真实模型评估 CSV 和交互图表。")
if dashboard.startswith("Dashboard 1"):
    from dashboard7_items import show_item_analysis
    show_item_analysis()
if dashboard.startswith("Dashboard 1"):
    from dashboard8_longtail import show_category_longtail
    show_category_longtail()
if dashboard.startswith("Dashboard 1"):
    from dashboard9_quadrant import show_exposure_analysis
    show_exposure_analysis()
if dashboard.startswith("Dashboard 1"):
    from dashboard10_transitions import show_behavior_transitions
    show_behavior_transitions()
if dashboard.startswith("Dashboard 1"):
    from dashboard11_depth import show_behavior_depth
    show_behavior_depth()
if dashboard.startswith("Dashboard 1"):
    from dashboard12_preference import show_activity_preference
    show_activity_preference()
if dashboard.startswith("Dashboard 2"):
    from dashboard2_models import show_model_comparison
    show_model_comparison()


if dashboard.startswith("Dashboard 2"):
    from dashboard2_remaining import show_remaining_evaluation
    show_remaining_evaluation()
