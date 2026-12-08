"""Render the public course site from the roadmap and Markdown lessons."""
import argparse
import csv
from datetime import date, timedelta
from html import escape
from html.parser import HTMLParser
from pathlib import Path
import re
import shutil
from urllib.parse import unquote, urlsplit

import markdown

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "ai-infra-academy"
LESSON_HEADING = re.compile(r"# Day (\d{3})/112 — (.+)")


def load_plan():
    with (ROOT / "roadmap.csv").open(newline="", encoding="utf-8") as source:
        plan = list(csv.DictReader(source))
    if len(plan) != 112:
        raise ValueError("Expected exactly 112 roadmap rows")
    start = date(2026, 12, 8)
    for day, row in enumerate(plan, 1):
        expected_date = (start + timedelta(days=day - 1)).isoformat()
        expected_week = str((day - 1) // 7 + 1)
        expected_path = f"lessons/day-{day:03}.md"
        expected = str(day), expected_date, expected_week, expected_path
        if tuple(row[key] for key in ("day", "date", "week", "lesson")) != expected:
            raise ValueError(f"Invalid roadmap entry for Day {day}")
        line = (ROOT / expected_path).read_text(encoding="utf-8").splitlines()[0]
        heading = LESSON_HEADING.fullmatch(line)
        if not heading or heading.groups() != (f"{day:03}", row["topic"]):
            raise ValueError(f"Roadmap and heading disagree: {expected_path}")
    return plan


def course_index(plan):
    groups = []
    for start in range(0, len(plan), 7):
        week = plan[start:start + 7]
        first = week[0]
        title = escape(f"Week {first['week']} · {first['module']}")
        items = []
        for row in week:
            day, scheduled = int(row["day"]), row["date"]
            url = Path(row["lesson"]).with_suffix(".html").as_posix()
            topic = escape(row["topic"])
            items.append(f'<li><a href="{url}">Day {day:03} · {topic}</a>'
                         f' · <time datetime="{scheduled}">{scheduled}</time></li>')
        opened = " open" if start == 0 else ""
        groups.append(f"<details{opened}><summary>{title}</summary><ul>{''.join(items)}</ul></details>")
    return "\n".join(groups)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []

    def handle_starttag(self, tag, attrs):
        self.urls.extend(value for name, value in attrs if name in {"href", "src"} and value)


def verify_internal_links(output):
    for page in output.rglob("*.html"):
        parser = Links()
        parser.feed(page.read_text(encoding="utf-8"))
        for url in parser.urls:
            parts = urlsplit(url)
            if parts.scheme or parts.netloc or not parts.path:
                continue
            relative = unquote(parts.path)
            if relative.startswith("/"):
                raise ValueError(f"{page.relative_to(output)} contains an absolute site URL: {url}")
            target = (page.parent / relative).resolve()
            if not target.is_relative_to(output) or not target.is_file():
                raise ValueError(f"{page.relative_to(output)} links to missing {url}")


def render_markdown(path):
    contents = path.read_text(encoding="utf-8")
    contents = re.sub(r'(?<=\]\()([^()\s]+)\.md(?=[)#])',
                      lambda match: match[0] if urlsplit(match[1]).scheme else match[1] + ".html",
                      contents)
    return markdown.markdown(contents, extensions=["fenced_code", "tables", "sane_lists"])


def write_page(target, title, body, nav, base):
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        f'<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>{escape(title)} · AI Infrastructure Academy</title>'
        f'<link rel="stylesheet" href="{base}style.css"></head>'
        f'<body><main><nav aria-label="课程导航">{nav}</nav>'
        f'<article class="article-body">{body}</article></main></body></html>',
        encoding="utf-8",
    )


def build(output):
    plan = load_plan()
    output.mkdir(parents=True, exist_ok=True)
    index = (TEMPLATE / "index.html").read_text(encoding="utf-8")
    (output / "index.html").write_text(index.replace("<!-- COURSE_INDEX -->", course_index(plan)),
                                       encoding="utf-8")
    (output / ".nojekyll").touch()
    for name in ("app.js", "style.css"):
        shutil.copyfile(TEMPLATE / name, output / name)
    shutil.copyfile(ROOT / "roadmap.csv", output / "roadmap.csv")

    for i, row in enumerate(plan):
        nav = ['<a href="../index.html">课程索引</a>', '<a href="../guide.html">学习指南</a>']
        if i:
            nav.append(f'<a href="day-{i:03}.html">上一课</a>')
        if i + 1 < len(plan):
            nav.append(f'<a href="day-{i+2:03}.html">下一课</a>')
        source = ROOT / row["lesson"]
        target = (output / row["lesson"]).with_suffix(".html")
        write_page(target, f"Day {i+1:03} · {row['topic']}", render_markdown(source), "".join(nav), "../")

    write_page(output / "guide.html", "学习指南", render_markdown(ROOT / "README.md"),
               '<a href="index.html">课程索引</a>', "./")
    for source in (ROOT / "labs").rglob("*"):
        if not source.is_file():
            continue
        if source.name == "README.md":
            target = (output / source.relative_to(ROOT)).with_suffix(".html")
            base = "../" * (len(target.relative_to(output).parts) - 1)
            write_page(target, "实验说明", render_markdown(source),
                       f'<a href="{base}index.html">课程索引</a>', base)
        elif source.suffix in {".py", ".yaml", ".yml", ".cu", ".json", ".sh", ".promql"}:
            target = output / source.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    verify_internal_links(output)
    print(f"Rendered and checked {len(plan)} lessons at {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New or empty output directory")
    output = parser.parse_args().output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("Output directory must be empty")
    build(output)
