import sqlite3

from database.connection import (
    get_connection,
    get_database_path,
    init_database,
)


def show_tables() -> None:
    """显示当前数据库中的所有数据表。"""

    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table'
            ORDER BY name;
            """
        ).fetchall()

    print("\n当前数据库中的数据表：")

    for row in rows:
        print(f"- {row['name']}")


def show_papers_table_columns() -> None:
    """显示 papers 表中的字段。"""

    with get_connection() as connection:
        rows = connection.execute(
            "PRAGMA table_info(papers);"
        ).fetchall()

    print("\npapers 表字段：")

    for row in rows:
        print(
            f"- 字段名：{row['name']}"
            f"，类型：{row['type']}"
            f"，非空：{bool(row['notnull'])}"
            f"，主键：{bool(row['pk'])}"
        )


def main() -> None:
    """初始化并检查数据库。"""

    print("=" * 70)
    print("ScholarFlow 数据库初始化测试")
    print("=" * 70)

    try:
        init_database()

        print("\n数据库初始化成功。")
        print(f"数据库路径：{get_database_path()}")

        show_tables()
        show_papers_table_columns()

    except sqlite3.Error as error:
        print(f"\n数据库操作失败：{error}")


if __name__ == "__main__":
    main()