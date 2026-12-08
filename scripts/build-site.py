"""Render and check the Chinese and English course sites."""
import argparse
import csv
from datetime import date, timedelta
from html import escape
from html.parser import HTMLParser
from os.path import relpath
from pathlib import Path
import re
import shutil
from string import Template
from urllib.parse import unquote, urlsplit, urlunsplit

import markdown
from markdown.treeprocessors import Treeprocessor

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "ai-infra-academy"
LESSON_HEADING = re.compile(r"# Day (\d{3})/112 — (.+)")
COPY = {
    "zh-CN": {
        "description": "AI Infrastructure Academy 的 16 周中文课程、实验与验收指南。",
        "summary": "16 周 · 112 天 · 每日 60 分钟 · 从本地推理到 Enterprise LLM Platform",
        "schedule": "计划日期 2026-12-08 至 2027-03-29（Australia/Brisbane）。每周第七天为验收与复盘。",
        "start": "从 Day 001 开始",
        "guide_environment": "学习指南与实验环境",
        "download": "下载路线图",
        "search": "按天数、主题或模块找课程",
        "search_example": "例如 KV Cache、Day 006 或 Week 12",
        "empty": "没有找到课程。",
        "navigation": "课程导航",
        "language": "语言",
        "index": "课程索引",
        "guide": "学习指南",
        "previous": "上一课",
        "next": "下一课",
        "lab": "实验说明",
    },
    "en": {
        "description": "A 16-week AI infrastructure curriculum with hands-on labs and review exercises.",
        "summary": "16 weeks · 112 days · 60 minutes a day · From local inference to an enterprise LLM platform",
        "schedule": "December 8, 2026 to March 29, 2027 (Australia/Brisbane). Day seven of each week is for review and assessment.",
        "start": "Start with Day 001",
        "guide_environment": "Study guide and lab setup",
        "download": "Download the roadmap",
        "search": "Find a lesson by day, topic, or module",
        "search_example": "For example, KV Cache, Day 006, or Week 12",
        "empty": "No lessons found.",
        "navigation": "Course navigation",
        "language": "Language",
        "index": "Course index",
        "guide": "Study guide",
        "previous": "Previous lesson",
        "next": "Next lesson",
        "lab": "Lab notes",
    },
}


def load_plans():
    with (ROOT / "roadmap.csv").open(newline="", encoding="utf-8") as source:
        chinese = list(csv.DictReader(source))
    if len(chinese) != 112:
        raise ValueError("Expected exactly 112 roadmap rows")
    english = []
    start = date(2026, 12, 8)
    for day, row in enumerate(chinese, 1):
        expected_date = (start + timedelta(days=day - 1)).isoformat()
        expected_week = str((day - 1) // 7 + 1)
        expected_path = f"lessons/day-{day:03}.md"
        expected = str(day), expected_date, expected_week, expected_path
        if tuple(row[key] for key in ("day", "date", "week", "lesson")) != expected:
            raise ValueError(f"Invalid roadmap entry for Day {day}")
        if lesson_title(expected_path, day) != row["topic"]:
            raise ValueError(f"Roadmap and heading disagree: {expected_path}")
        en_path = f"lessons/en/day-{day:03}.md"
        english.append(dict(row, lesson=en_path, topic=lesson_title(en_path, day)))
    return {"zh-CN": chinese, "en": english}


def lesson_title(path, day):
    heading = LESSON_HEADING.match((ROOT / path).read_text(encoding="utf-8"))
    if not heading or heading[1] != f"{day:03}":
        raise ValueError(f"Invalid lesson heading: {path}")
    return heading[2].strip()


def course_index(plan):
    groups = []
    for start in range(0, len(plan), 7):
        week = plan[start:start + 7]
        first = week[0]
        title = escape(f"Week {first['week']} · {first['module']}")
        items = []
        for row in week:
            day, scheduled = int(row["day"]), row["date"]
            topic = escape(row["topic"])
            items.append(f'<li><a href="lessons/day-{day:03}.html">Day {day:03} · {topic}</a>'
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


class SiteMarkdownLinks(Treeprocessor):
    """Map parsed links from repository paths to their published routes."""

    def __init__(self, md, source, target, destinations):
        super().__init__(md)
        self.source = source
        self.target = target
        self.destinations = destinations

    def run(self, root):
        for node in root.iter("a"):
            parts = urlsplit(node.get("href", ""))
            if parts.scheme or parts.netloc or not parts.path:
                continue
            linked_source = (self.source.parent / unquote(parts.path)).resolve()
            if linked_source in self.destinations:
                published = self.destinations[linked_source]
                link = relpath(published, self.target.parent)
                node.set("href", urlunsplit(("", "", link, parts.query, parts.fragment)))


def render_markdown(source, target, destinations):
    renderer = markdown.Markdown(extensions=["fenced_code", "tables", "sane_lists"])
    processor = SiteMarkdownLinks(renderer, source, target, destinations)
    renderer.treeprocessors.register(processor, "published_links", 1)
    return renderer.convert(source.read_text(encoding="utf-8"))


def language_switch(lang, target, alternate):
    links = []
    for code, label in (("zh-CN", "中文"), ("en", "English")):
        if code == lang:
            links.append(f'<span lang="{code}" aria-current="page">{label}</span>')
        else:
            href = relpath(alternate, target.parent)
            links.append(f'<a href="{href}" lang="{code}" hreflang="{code}">{label}</a>')
    return f'<span class="language-switch" role="group" aria-label="{COPY[lang]["language"]}">{" ".join(links)}</span>'


def write_page(output, target, lang, title, body, nav):
    base = relpath("style.css", target.parent)
    path = output / target
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f'<!doctype html><html lang="{lang}"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>{escape(title)} · AI Infrastructure Academy</title>'
        f'<link rel="stylesheet" href="{base}"></head>'
        f'<body><main><nav aria-label="{COPY[lang]["navigation"]}">{nav}</nav>'
        f'<article class="article-body">{body}</article></main></body></html>',
        encoding="utf-8",
    )


def lesson_nav(lang, day, total):
    copy = COPY[lang]
    links = [f'<a href="../index.html">{copy["index"]}</a>',
             f'<a href="../guide.html">{copy["guide"]}</a>']
    if day > 1:
        links.append(f'<a href="day-{day-1:03}.html">{copy["previous"]}</a>')
    if day < total:
        links.append(f'<a href="day-{day+1:03}.html">{copy["next"]}</a>')
    return "".join(links)


def write_course(output, prefix, alternate, lang, plan, guide, destinations):
    copy = COPY[lang]
    index = prefix / "index.html"
    (output / prefix).mkdir(parents=True, exist_ok=True)
    template = Template((TEMPLATE / "index.html").read_text(encoding="utf-8"))
    (output / index).write_text(
        template.substitute(**copy, lang=lang, assets="../" if prefix.parts else "",
                            languages=language_switch(lang, index, alternate / index.name),
                            course_index=course_index(plan)),
        encoding="utf-8",
    )
    for day, row in enumerate(plan, 1):
        source = ROOT / row["lesson"]
        target = destinations[source]
        nav = lesson_nav(lang, day, len(plan))
        nav += language_switch(lang, target, alternate / "lessons" / target.name)
        write_page(output, target, lang, f"Day {day:03} · {row['topic']}",
                   render_markdown(source, target, destinations), nav)

    target = destinations[guide]
    nav = f'<a href="index.html">{copy["index"]}</a>'
    nav += language_switch(lang, target, alternate / target.name)
    write_page(output, target, lang, copy["guide"], render_markdown(guide, target, destinations), nav)


def build(output):
    plans = load_plans()
    prefixes = {"zh-CN": Path(), "en": Path("en")}
    guides = {"zh-CN": ROOT / "README.md", "en": ROOT / "README.en.md"}
    destinations = {source: prefixes[lang] / "guide.html" for lang, source in guides.items()}
    destinations[ROOT / "roadmap.csv"] = Path("roadmap.csv")
    for lang, plan in plans.items():
        for row in plan:
            source = ROOT / row["lesson"]
            name = source.with_suffix(".html").name
            destinations[source] = prefixes[lang] / "lessons" / name

    lab_pages = {}
    for source in (ROOT / "labs").rglob("*"):
        if not source.is_file():
            continue
        local = source.relative_to(ROOT)
        if source.name == "README.md":
            lab_pages[source] = "zh-CN"
            destinations[source] = local.with_suffix(".html")
        elif source.name == "README.en.md":
            lab_pages[source] = "en"
            destinations[source] = Path("en") / local.with_name("README.html")
        elif source.suffix in {".py", ".yaml", ".yml", ".cu", ".json", ".sh", ".promql"}:
            destinations[source] = local

    output.mkdir(parents=True, exist_ok=True)
    (output / ".nojekyll").touch()
    for name in ("app.js", "style.css"):
        shutil.copyfile(TEMPLATE / name, output / name)
    shutil.copyfile(ROOT / "roadmap.csv", output / "roadmap.csv")

    for lang, prefix in prefixes.items():
        alternate = prefixes["en" if lang == "zh-CN" else "zh-CN"]
        write_course(output, prefix, alternate, lang, plans[lang], guides[lang], destinations)

    with (output / "en" / "roadmap.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=plans["en"][0].keys())
        writer.writeheader()
        writer.writerows(plans["en"])

    for source, target in destinations.items():
        if target.parts[0] != "labs" and source not in lab_pages:
            continue
        if source in lab_pages:
            lang = lab_pages[source]
            copy = COPY[lang]
            index = relpath(prefixes[lang] / "index.html", target.parent)
            nav = f'<a href="{index}">{copy["index"]}</a>'
            counterpart = source.with_name("README.en.md" if lang == "zh-CN" else "README.md")
            if counterpart in lab_pages:
                nav += language_switch(lang, target, destinations[counterpart])
            write_page(output, target, lang, copy["lab"], render_markdown(source, target, destinations), nav)
        else:
            path = output / target
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, path)

    verify_internal_links(output)
    print(f"Rendered and checked {len(plans['zh-CN'])} lesson pairs at {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New or empty output directory")
    output = parser.parse_args().output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("Output directory must be empty")
    build(output)
