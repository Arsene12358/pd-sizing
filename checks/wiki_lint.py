#!/usr/bin/env python3
# Checks the wiki entries and the links of the harness pages. It reads Markdown files and nothing else.
#
#   python3 checks/wiki_lint.py [REPO_ROOT]
#
# For every wiki/*.md except README.md:
#   - line 1 is the title ("# ..."), the next non-empty line carries the three scores;
#   - the six parts are present, in order, and the cost part is followed by a line "值不值：...";
#   - the entry is listed in wiki/README.md and is not longer than MAX_LINES.
# For AGENTS.md, METHOD.md, stages/*.md and wiki/*.md: every relative Markdown link points at an existing file.
# Exit code 0 = clean, 1 = something to fix.
import os
import re
import sys

PARTS = [
    "## 它带来什么",
    "## 代价",
    "## 什么时候适用",
    "## 做什么，怎么算做完",
    "## 我们的例子",
    "## 依据和状态",
]
SCORES = re.compile(r"^对精度的影响 .+ · 建模难度 .+ · 机时 .+$")
LINK = re.compile(r"\]\(([^)#]+)(#[^)]*)?\)")
MAX_LINES = 55


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    wiki = os.path.join(root, "wiki")
    bad = []
    index = open(os.path.join(wiki, "README.md")).read()
    entries = sorted(
        f for f in os.listdir(wiki) if f.endswith(".md") and f != "README.md"
    )
    for f in entries:
        lines = open(os.path.join(wiki, f)).read().splitlines()
        body = [l for l in lines if l.strip()]
        if not body or not body[0].startswith("# "):
            bad.append(f"wiki/{f}: 第一行不是标题")
        if len(body) < 2 or not SCORES.match(body[1]):
            bad.append(f"wiki/{f}: 标题下面没有三个分数")
        at = -1
        for p in PARTS:
            # the example part may carry a suffix ("我们的例子和它的毛病")
            hit = [i for i, l in enumerate(lines) if l.startswith(p)]
            if not hit:
                bad.append(f"wiki/{f}: 缺“{p[3:]}”")
            elif hit[0] < at:
                bad.append(f"wiki/{f}: “{p[3:]}”的位置不对")
            else:
                at = hit[0]
        if not any(l.startswith("值不值：") for l in lines):
            bad.append(f"wiki/{f}: “代价”后面没有“值不值：”")
        if len(lines) > MAX_LINES:
            bad.append(f"wiki/{f}: {len(lines)} 行，超过 {MAX_LINES} 行")
        if f"]({f})" not in index:
            bad.append(f"wiki/{f}: 没有列在 wiki/README.md 里")
    for name in re.findall(r"\]\(([a-z0-9-]+\.md)\)", index):
        if name not in entries:
            bad.append(f"wiki/README.md: 列了不存在的条目 {name}")
    pages = [os.path.join(root, p) for p in ("AGENTS.md", "METHOD.md")]
    pages += [
        os.path.join(root, "stages", f)
        for f in sorted(os.listdir(os.path.join(root, "stages")))
        if f.endswith(".md")
    ]
    pages += [os.path.join(wiki, f) for f in entries + ["README.md"]]
    for p in pages:
        for target, _ in LINK.findall(open(p).read()):
            if "://" in target:
                continue
            if not os.path.exists(
                os.path.normpath(os.path.join(os.path.dirname(p), target))
            ):
                bad.append(f"{os.path.relpath(p, root)}: 链接指向不存在的文件 {target}")
    for b in bad:
        print(b)
    print(f"{len(entries)} 个条目，{len(pages)} 个页面，{len(bad)} 处要改")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
