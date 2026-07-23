from pydantic import ValidationError

from models import Paper


def test_valid_paper() -> None:
    """测试合法数据。"""

    paper = Paper(
        openalex_id="https://openalex.org/W3213692688",
        title="  How do geopolitical risks affect oil prices and freight rates?  ",
        authors=[
            "Khalid Khan",
            "Chi-Wei Su",
            "Ran Tao",
            "Muhammad Umar",
        ],
        year="2021",
        journal="Ocean & Coastal Management",
        doi="https://doi.org/10.1016/j.ocecoaman.2021.105955",
        cited_by_count=96,
    )

    print("合法对象创建成功：")
    print(paper)

    print("\n属性访问：")
    print(paper.title)
    print(paper.year)
    print(type(paper.year))
    print(paper.get_author_text())

    print("\n转换成Python字典：")
    paper_dict = paper.model_dump()
    print(paper_dict)
    print(type(paper_dict))

    print("\n转换成JSON字符串：")
    paper_json = paper.model_dump_json(indent=2)
    print(paper_json)
    print(type(paper_json))


def test_invalid_paper() -> None:
    """测试不合法数据。"""

    try:
        Paper(
            title="",
            authors=["Author A"],
            year=1500,
            cited_by_count=-20,
            unknown_field="不允许的字段",
        )

    except ValidationError as error:
        print("\n模型验证失败：")
        print(error)

        print("\n结构化错误信息：")

        for item in error.errors():
            print(f"字段位置：{item['loc']}")
            print(f"错误类型：{item['type']}")
            print(f"错误说明：{item['msg']}")
            print("-" * 50)


def main() -> None:
    test_valid_paper()
    test_invalid_paper()


if __name__ == "__main__":
    main()