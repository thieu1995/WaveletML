"""Verify local files, fragments and version navigation in a built Sphinx tree."""

from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
import sys


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.urls = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if "id" in attributes:
            self.ids.add(attributes["id"])
        for attr in ("href", "src"):
            if attributes.get(attr):
                self.urls.append(attributes[attr])


def check(root):
    pages = {}
    for page in root.rglob("*.html"):
        parser = Links()
        parser.feed(page.read_text(encoding="utf-8"))
        pages[page.resolve()] = parser
    errors = []
    for page, parser in pages.items():
        for link in parser.urls:
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            path = (page.parent / unquote(url.path)).resolve() if url.path else page
            if not path.is_file() or (
                url.fragment and path in pages and unquote(url.fragment) not in pages[path].ids
            ):
                errors.append(f"{page.relative_to(root)} -> {link}")
    for version in ("0.1.0", "0.2.0"):
        index = f"versions/{version}/index.html"
        if index not in pages[root / "index.html"].urls:
            errors.append(f"Missing version link for {version}")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Checked local links on {len(pages)} HTML pages.")


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())
