
"""Dashboard 2: existing model evaluation results.

Reads the original PNG, CSV, and TXT files.
Does not retrain models or modify source data.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "reports" / "dashboard2"

SECTIONS = [
    {
        "number": "01",
        "title": "ROC 曲线对比",
        "images": ["01_roc_curve_comparison.png"],
        "csvs": ["01_roc_curve_summary.csv"],
        "note": (
            "展示原始 ROC 曲线图片和模型汇总指标。"
            "CSV 不是完整曲线坐标，不能据此重新绘制曲线。"
        ),
    },
    {
        "number": "02",
        "title": "PR 曲线对比",
        "images": ["02_pr_curve_comparison.png"],
        "csvs": ["02_pr_curve_summary.csv"],
        "note": (
            "重点关注 Precision-Recall 表现。"
            "当前 CSV 仅提供汇总指标，曲线沿用原始图片。"
        ),
    },
    {
        "number": "03",
        "title": "预测阈值敏感性",
        "images": ["03_threshold_sensitivity.png"],
        "csvs": ["03_threshold_sensitivity.csv"],
        "note": (
            "用于观察不同预测阈值下的评估结果。"
            "实际指标以源 CSV 为准。"
        ),
    },
    {
        "number": "04",
        "title": "标准化混淆矩阵",
        "images": ["04_normalized_confusion_matrix.png"],
        "csvs": ["04_normalized_confusion_matrix.csv"],
        "note": (
            "混淆矩阵展示模型分类表现。"
            "标准化结果不能直接当作原始样本数量。"
        ),
    },
    {
        "number": "05",
        "title": "预测概率校准",
        "images": ["05_probability_calibration.png"],
        "csvs": [],
        "note": (
            "当前文件夹只有概率校准 PNG 图片，"
            "不额外推算或编造曲线点位。"
        ),
    },
    {
        "number": "06",
        "title": "全局 Top-K 评估",
        "images": [
            "06a_global_topk_precision.png",
            "06b_global_topk_recall.png",
        ],
        "csvs": ["06_global_topk_summary.csv"],
        "note": (
            "展示按模型预测得分排序时的 Top-K 表现。"
            "K 的单位与指标定义以原始文件为准。"
        ),
    },
    {
        "number": "07",
        "title": "每用户 Top-K 命中率",
        "images": ["07_per_user_topk_hit_rate.png"],
        "csvs": ["07_per_user_topk_summary.csv"],
        "note": (
            "分析以用户为单位的 Top-K 推荐命中表现，"
            "不与全局 Top-K 指标直接混为一谈。"
        ),
    },
    {
        "number": "08",
        "title": "用户分层模型表现",
        "images": ["08_user_stratified_performance.png"],
        "csvs": ["08_user_stratified_performance.csv"],
        "note": (
            "比较不同用户分组上的模型评估结果。"
            "分组定义应参考源分析程序。"
        ),
    },
    {
        "number": "09",
        "title": "商品分层模型表现",
        "images": ["09_item_stratified_performance.png"],
        "csvs": ["09_item_stratified_performance.csv"],
        "note": (
            "比较不同商品分组的模型表现。"
            "各分组的指标需结合样本量理解。"
        ),
    },
    {
        "number": "10",
        "title": "冷启动局限性",
        "images": [],
        "csvs": [],
        "texts": ["10_cold_start_limitation.txt"],
        "note": "直接展示已有的冷启动分析说明。",
    },
    {
        "number": "11",
        "title": "错误预测案例分析",
        "images": [],
        "csvs": [
            "11_error_analysis_summary.csv",
            "11a_high_confidence_false_positives.csv",
            "11b_high_confidence_false_negatives.csv",
        ],
        "note": (
            "分别展示错误分析汇总、高置信度假阳性"
            "和高置信度假阴性样本。"
            "这些是历史模型评估结果，不是实时预测。"
        ),
    },
    {
        "number": "12",
        "title": "时间稳定性与局限性",
        "images": [],
        "csvs": [],
        "texts": ["12_time_stability_limitation.txt"],
        "note": "直接展示已有的模型时间稳定性说明。",
    },
]

SECTION_GROUPS = {
    "模型性能": SECTIONS[:5],
    "Top-K 与分层": SECTIONS[5:9],
    "误差与局限性": SECTIONS[9:],
}


@st.cache_data(show_spinner=False)
def load_csv(path_string):
    return pd.read_csv(path_string)


@st.cache_data(show_spinner=False)
def load_text(path_string):
    content = Path(path_string).read_bytes()

    for encoding in ["utf-8-sig", "gb18030"]:
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue

    return content.decode("utf-8", errors="replace")


def show_csv(filename, section_number):
    path = DATA_DIR / filename

    if not path.is_file():
        st.warning(f"缺少数据文件：{filename}")
        return

    try:
        df = load_csv(str(path))
    except Exception as error:
        st.error(f"读取 {filename} 失败：{error}")
        return

    with st.expander(
        f"查看数据｜{filename}（{len(df):,} 行）",
        expanded=False,
    ):
        st.caption(
            "以下内容直接读取原始 CSV。"
            "表格可以排序，不修改源文件。"
        )

        if df.empty:
            st.info("该文件没有数据行。")
            return

        columns = st.multiselect(
            "选择要显示的字段",
            options=list(df.columns),
            default=list(df.columns),
            key=f"d2_cols_{section_number}_{filename}",
        )

        if not columns:
            st.info("请至少选择一个字段。")
            return

        view = df[columns]

        st.dataframe(
            view.head(1000),
            hide_index=True,
            use_container_width=True,
            height=300,
        )

        if len(view) > 1000:
            st.caption(
                "页面只预览前 1,000 行，"
                "下载的数据包含全部原始记录。"
            )

        st.download_button(
            "下载原始 CSV",
            data=path.read_bytes(),
            file_name=filename,
            mime="text/csv",
            key=f"d2_download_{section_number}_{filename}",
        )


def show_section(section):
    number = section["number"]
    title = section["title"]

    st.subheader(f"{number}｜{title}")

    st.caption(section["note"])

    for filename in section.get("images", []):
        image_path = DATA_DIR / filename

        if image_path.is_file():
            st.image(
                str(image_path),
                caption=filename,
                use_container_width=True,
            )
        else:
            st.warning(f"缺少图片：{filename}")

    for filename in section.get("csvs", []):
        show_csv(filename, number)

    for filename in section.get("texts", []):
        path = DATA_DIR / filename

        if not path.is_file():
            st.warning(f"缺少说明文件：{filename}")
            continue

        st.markdown(f"**原始说明：{filename}**")
        st.text(load_text(str(path)))

    st.divider()


def show_remaining_evaluation():
    st.divider()
    st.subheader("模型评估扩展分析")

    st.caption(
        "本部分复用已有评估文件。"
        "PNG 为原始静态分析图，CSV 为可查看、"
        "排序及下载的数据表，TXT 保留原始说明。"
    )

    if not DATA_DIR.is_dir():
        st.error(f"找不到评估结果文件夹：{DATA_DIR}")
        return

    all_files = [
        filename
        for section in SECTIONS
        for filename in (
            section.get("images", [])
            + section.get("csvs", [])
            + section.get("texts", [])
        )
    ]

    available = sum(
        (DATA_DIR / filename).is_file()
        for filename in all_files
    )

    a, b, c = st.columns(3)
    a.metric("扩展分析主题", len(SECTIONS))
    b.metric("需要的结果文件", len(all_files))
    c.metric("实际找到的文件", available)

    if available != len(all_files):
        st.warning(
            "部分结果文件未找到。"
            "请检查 reports/dashboard2 文件夹。"
        )

    st.markdown("#### 选择评估内容")

    tabs = st.tabs(list(SECTION_GROUPS.keys()))

    for tab, sections in zip(
        tabs, SECTION_GROUPS.values()
    ):
        with tab:
            names = {
                f"{item['number']}｜{item['title']}": item
                for item in sections
            }

            selected_name = st.selectbox(
                "选择分析模块",
                list(names),
                key=f"d2_section_{sections[0]['number']}",
            )

            show_section(names[selected_name])

    st.caption(
        "原始文件均保留在 reports/dashboard2。"
        "本看板只负责展示已有结果，不代表已完成新的"
        "模型训练、在线 A/B 测试或额外的独立验证。"
    )
