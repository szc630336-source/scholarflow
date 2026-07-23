class Paper:
    """表示一篇学术论文。"""

    category = "academic_paper"

    def __init__(
        self,
        title: str,
        authors: list[str],
        year: int,
    ) -> None:
        self.title = title
        self.authors = authors
        self.year = year

    def get_author_text(self) -> str:
        """将作者列表转换成适合显示的文本。"""
        if not self.authors:
            return "未知作者"

        return ", ".join(self.authors)

    def get_summary(self) -> str:
        """生成论文简要信息。"""
        return (
            f"题目：{self.title}\n"
            f"作者：{self.get_author_text()}\n"
            f"年份：{self.year}"
        )


paper1 = Paper(
    title="How do geopolitical risks affect oil prices and freight rates?",
    authors=["Khalid Khan", "Chi-Wei Su"],
    year=2021,
)

paper2 = Paper(
    title="Maritime transportation research",
    authors=["Author A"],
    year=2024,
)

print("第一篇论文：")
print(paper1.get_summary())

print("\n第二篇论文：")
print(paper2.get_summary())

print("\n对象检查：")
print(type(paper1))
print(isinstance(paper1, Paper))
print(paper1.category)
