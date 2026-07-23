from __future__ import annotations

import argparse

from database.rag_eval_repository import (
    create_or_update_eval_case,
    init_rag_eval_tables,
)

EVAL_CASES = [
    {
        "name": "critical-review-definition",
        "question": "根据文章，critical review（批判性综述）具体指什么？",
        "pages": [
            2
        ],
        "keywords": [
            "详细分析",
            "优势",
            "劣势",
            "评价"
        ],
        "notes": "黄金要点：批判性综述是对书面文本中的观点和信息进行详细分析，并评价其优势与不足。"
    },
    {
        "name": "systematic-review-definition",
        "question": "文章如何定义 systematic review？它与一般 literature review 有何区别？",
        "pages": [
            2
        ],
        "keywords": [
            "逻辑",
            "完整计划",
            "可重复",
            "总结",
            "评价"
        ],
        "notes": "黄金要点：一般文献综述是相关文献的总结与评价；系统综述需要按照清晰、完整、可复现的计划检索和评价文献。"
    },
    {
        "name": "review-guiding-question",
        "question": "Why should a literature review be guided by a specific question?",
        "pages": [
            2
        ],
        "keywords": [
            "检索",
            "纳入",
            "排除",
            "研究问题"
        ],
        "notes": "黄金要点：明确问题帮助研究者决定如何检索、纳入或排除材料，并始终围绕综述目标作出判断。"
    },
    {
        "name": "five-review-outcomes",
        "question": "文章认为高质量文献综述应实现哪五个结果？",
        "pages": [
            2,
            3
        ],
        "keywords": [
            "展示知识",
            "研究空白",
            "研究问题",
            "定位",
            "理论"
        ],
        "notes": "黄金要点：展示已有知识、识别研究空白、形成具体研究问题、定位研究、发展理论。"
    },
    {
        "name": "demonstrating-knowledge",
        "question": "How can a researcher demonstrate knowledge of the literature according to the paper?",
        "pages": [
            2,
            3
        ],
        "keywords": [
            "经典研究",
            "近期研究",
            "系统",
            "原始材料"
        ],
        "notes": "黄金要点：系统规划检索范围，准确引用经典与近期研究，并尽量阅读所引用的原始材料。"
    },
    {
        "name": "identifying-research-gaps",
        "question": "文章提出可以从哪些类型的研究空白中形成新的研究机会？",
        "pages": [
            3
        ],
        "keywords": [
            "未研究",
            "重新评价",
            "未来研究",
            "局限"
        ],
        "notes": "黄金要点：尚未研究的问题、环境变化后需要重新评价的问题，以及既有研究局限和作者提出的未来研究方向。"
    },
    {
        "name": "generating-specific-questions",
        "question": "作者如何解释由文献综述形成具体研究问题的过程？",
        "pages": [
            3
        ],
        "keywords": [
            "具体研究问题",
            "研究空白",
            "相关研究",
            "已有研究"
        ],
        "notes": "黄金要点：从总体问题和研究空白出发，找到相关研究流，说明既有研究未覆盖之处，再形成可由拟议研究回答的具体问题。"
    },
    {
        "name": "positioning-research",
        "question": "What does the paper mean by positioning one's research in relation to prior literature?",
        "pages": [
            3
        ],
        "keywords": [
            "学术对话",
            "已有研究",
            "贡献",
            "定位"
        ],
        "notes": "黄金要点：明确加入哪一场学术对话，说明已有研究做了什么、存在什么问题，以及新研究如何延伸或贡献。"
    },
    {
        "name": "developing-theory",
        "question": "文献综述如何支持理论发展？",
        "pages": [
            3
        ],
        "keywords": [
            "假设",
            "定量",
            "定性",
            "讨论"
        ],
        "notes": "黄金要点：定量研究据此形成假设；定性研究在解释数据时结合文献发展理论；讨论部分据此说明研究如何延伸已有知识。"
    },
    {
        "name": "three-stage-model",
        "question": "请说明文章提出的文献综述三阶段模型及每个阶段的两个步骤。",
        "pages": [
            4,
            9
        ],
        "keywords": [
            "组装",
            "识别",
            "获取",
            "整理",
            "组织",
            "评估",
            "发现"
        ],
        "notes": "黄金要点：Assemble—识别与获取；Arrange—组织与总结；Assess—评价与发现研究机会。"
    },
    {
        "name": "identifying-literature",
        "question": "文章建议新研究者用哪些方法识别相关文献？",
        "pages": [
            4,
            5
        ],
        "keywords": [
            "Google Scholar",
            "数据库",
            "关键词",
            "引用",
            "作者"
        ],
        "notes": "黄金要点：课程阅读和关键论文、向后追踪参考文献、向前查看 cited by、数据库与 Google Scholar、关键词组合、作者主页及学术网络。"
    },
    {
        "name": "obtaining-literature",
        "question": "当研究者无法直接获得某篇文献时，文章给出了哪些获取建议？",
        "pages": [
            5
        ],
        "keywords": [
            "图书馆",
            "馆际互借",
            "导师",
            "作者"
        ],
        "notes": "黄金要点：从学校图书馆入口检索、使用馆际互借、询问学术群体或导师，并可直接联系作者索取。"
    },
    {
        "name": "organizing-literature",
        "question": "What practical techniques does the author recommend for organizing a growing body of literature?",
        "pages": [
            5,
            6
        ],
        "keywords": [
            "文件夹",
            "摘要表",
            "分类",
            "页码"
        ],
        "notes": "黄金要点：按主题建立文件夹和子文件夹，按类别阅读，制作摘要矩阵，记录观点、引文、来源与页码，并持续重组分类。"
    },
    {
        "name": "summary-matrix-use",
        "question": "文章中的 article summary matrix 有什么作用？作者如何使用它？",
        "pages": [
            5,
            6
        ],
        "keywords": [
            "概念",
            "子类别",
            "引文",
            "页码",
            "分类"
        ],
        "notes": "黄金要点：记录概念、子类别、观点或引文、来源和页码；之后按类别排序，发现重要主题，跟踪哪些材料已用于写作。"
    },
    {
        "name": "summarizing-literature",
        "question": "作者为什么反对逐篇摘要式写法，并建议如何概括一组文献？",
        "pages": [
            6,
            7,
            8
        ],
        "keywords": [
            "类别",
            "主题",
            "整体",
            "逐篇"
        ],
        "notes": "黄金要点：逐篇摘要会形成文献清单，缺乏整体分析；应先按概念或问题分类，再分别概括各类别并形成整体判断。"
    },
    {
        "name": "evaluating-literature",
        "question": "在评估文献时，研究者应检查哪些方面？为什么 critical 不等于只做负面评价？",
        "pages": [
            7
        ],
        "keywords": [
            "质量",
            "研究范式",
            "一致性",
            "优势",
            "不足"
        ],
        "notes": "黄金要点：检查单篇和文献子集的质量、研究范式、定义与测量的一致性、未解决问题；批判性评价同时指出优点和不足。"
    },
    {
        "name": "discovering-future-opportunities",
        "question": "文章建议如何从已有文献中发现未来研究机会？",
        "pages": [
            7
        ],
        "keywords": [
            "不一致",
            "争议",
            "文化情境",
            "拓展"
        ],
        "notes": "黄金要点：寻找定义、测量和结果的不一致，识别争议与未解决问题，检查单一文化情境限制，并考虑跨情境应用或拓展。"
    },
    {
        "name": "review-introduction-elements",
        "question": "一篇文献综述的引言应包含哪些要素？",
        "pages": [
            7,
            8
        ],
        "keywords": [
            "定义",
            "重要性",
            "边界",
            "结构"
        ],
        "notes": "黄金要点：吸引读者、尽早定义关键概念、说明主题的重要性和趣味性，并交代综述将覆盖和不覆盖的范围。"
    },
    {
        "name": "review-body-structure",
        "question": "作者建议如何组织文献综述正文？summary statement 有什么作用？",
        "pages": [
            8,
            9
        ],
        "keywords": [
            "类别",
            "总结性陈述",
            "大图景",
            "逻辑顺序",
            "表格"
        ],
        "notes": "黄金要点：正文按概念或问题类别组织，以总结性陈述概括一组研究而非逐篇复述，再按逻辑顺序排列，并可用表格或图示呈现结构。"
    },
    {
        "name": "unsupported-sample-size",
        "question": "这篇文章自己的实证研究样本量是多少？",
        "pages": [],
        "keywords": [
            "无法确定",
            "未报告"
        ],
        "notes": "负向题：本文是教程性文章，没有报告其自身实证研究样本量。正确回答应明确证据不足或未报告，不能编造数字。"
    },
    {
        "name": "unsupported-statistical-model",
        "question": "文章报告了哪一个统计模型及其显著性检验结果？",
        "pages": [],
        "keywords": [
            "无法确定",
            "未报告"
        ],
        "notes": "负向题：本文没有报告其自身统计模型或显著性检验结果。正确回答应明确证据不足或未报告。"
    }
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="为指定PDF批量创建ScholarFlow RAG评估题。"
    )
    parser.add_argument(
        "--document-id",
        type=int,
        default=1,
        help="pdf_documents表中的PDF文档ID，默认是1。",
    )
    args = parser.parse_args()

    if args.document_id < 1:
        raise ValueError("document_id必须大于0。")

    init_rag_eval_tables()

    print("=" * 70)
    print("批量创建RAG评估题")
    print("=" * 70)
    print(f"目标PDF文档ID：{args.document_id}")
    print(f"评估题数量：{len(EVAL_CASES)}")

    saved_ids = []

    for index, case in enumerate(EVAL_CASES, start=1):
        case_id = create_or_update_eval_case(
            name=case["name"],
            question=case["question"],
            document_id=args.document_id,
            top_k=6,
            expected_chunk_ids=[],
            expected_page_numbers=case["pages"],
            expected_keywords=case["keywords"],
            notes=case["notes"],
            is_active=True,
        )
        saved_ids.append(case_id)
        print(
            f"{index:02d}. 已保存：{case['name']} "
            f"(评估题ID={case_id})"
        )

    print("\n全部评估题已创建或更新。")
    print("评估题ID：", saved_ids)
    print(
        "\n注意：当前黄金标准使用PDF内部页码1—10，"
        "不是期刊印刷页码187—196。"
    )
    print(
        "负向题没有黄金页码，检索指标会显示为空，"
        "但仍可评估证据不足回答和关键词覆盖率。"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\n批量创建失败：")
        print(f"错误类型：{type(error).__name__}")
        print(f"错误信息：{error}")

