"""Render handbook equations locally and resolve links to source outside docs/."""

import subprocess
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit, urlunsplit

from latex2mathml.converter import convert
from markdown.extensions import Extension
from markdown.treeprocessors import Treeprocessor
from mkdocs.exceptions import BuildError
from pymdownx.slugs import slugify

heading_slug = slugify(case="lower")


class HandbookMarkup(Treeprocessor):
    def __init__(self, md, handbook):
        super().__init__(md)
        self.handbook = handbook

    def run(self, root):
        anchors = {element.get("id") for element in root.iter() if element.get("id")}
        for element in root.iter():
            if element.tag in {"h1", "h2", "h3", "h4", "h5", "h6"} and "id" not in element.attrib:
                # Match GitHub punctuation and repeated headings (heading, heading-1, ...).
                base = heading_slug("".join(element.itertext()), "-")
                anchor = base
                suffix = 0
                while anchor in anchors:
                    suffix += 1
                    anchor = f"{base}-{suffix}"
                element.set("id", anchor)
                anchors.add(anchor)
            if element.get("class") == "arithmatex":
                display = "block" if element.tag == "div" else "inline"
                element.text = self.md.htmlStash.store(convert(element.text, display=display))
            elif element.tag in {"a", "img"}:
                key = "href" if element.tag == "a" else "src"
                if url := element.get(key):
                    element.set(key, self.handbook.resolve_link(url, image=element.tag == "img"))


class Handbook(Extension):
    def __init__(self, config):
        super().__init__()
        self.docs = Path(config.docs_dir).resolve()
        self.root = Path(self.git("rev-parse", "--show-toplevel"))
        self.revision = self.git("rev-parse", "HEAD")
        self.repository_url = config.extra["repository_url"].rstrip("/")
        self.page = None
        self.sources = {}

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.docs, text=True).strip()

    def extendMarkdown(self, md):
        # Process parsed Markdown links before MkDocs resolves in-site links.
        md.treeprocessors.register(HandbookMarkup(md, self), "proximax_handbook", 8)

    def resolve_link(self, url, *, image):
        parts = urlsplit(url)
        if parts.scheme or parts.netloc or not parts.path or parts.path.startswith("/"):
            return url
        target = (self.page.parent / unquote(parts.path)).resolve()
        if target.is_relative_to(self.docs):
            return url
        if not target.is_relative_to(self.root) or not target.exists():
            raise BuildError(f"{self.page.relative_to(self.root)}: missing repository target {url!r}")
        kind = "tree" if target.is_dir() else "blob"
        path = target.relative_to(self.root).as_posix()
        self.sources[path] = kind
        view = "raw" if image else kind
        source = f"{self.repository_url}/{view}/{self.revision}/{quote(path)}"
        return urlunsplit(("", "", source, parts.query, parts.fragment))


def on_config(config):
    global handbook
    handbook = Handbook(config)
    config.markdown_extensions.append(handbook)


def on_page_markdown(markdown, *, page, **kwargs):
    handbook.page = Path(page.file.abs_src_path)


def on_post_build(config):
    # A local untracked file could otherwise produce a valid-looking GitHub link.
    objects = [f"{handbook.revision}:{path}" for path in handbook.sources]
    kinds = subprocess.check_output(
        ["git", "cat-file", "--batch-check=%(objecttype)"],
        cwd=handbook.root,
        input="".join(f"{obj}\n" for obj in objects),
        text=True,
    ).splitlines()
    for path, kind in zip(handbook.sources, kinds, strict=True):
        if kind != handbook.sources[path]:
            raise BuildError(f"Missing {handbook.sources[path]} at {handbook.revision}:{path}")
