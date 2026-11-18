"""Rebuild the standalone index.html from the editable page and method."""

from pathlib import Path
import re
import subprocess


root = Path(__file__).resolve().parent
source = root / "source"
template = (source / "page.html").read_text(encoding="utf-8")
marker = "<!-- METHOD_CONTENT -->\n"
if template.count(marker) != 1:
    raise SystemExit("Expected one METHOD_CONTENT marker in source/page.html.")

try:
    result = subprocess.run(
        ["pandoc", str(source / "method.md"), "--section-divs", "--mathml",
         "--wrap=none", "--to=html5"],
        check=True, capture_output=True, text=True, encoding="utf-8",
    )
except FileNotFoundError:
    raise SystemExit("Install Pandoc to rebuild. Open index.html to view the page.") from None
except subprocess.CalledProcessError as error:
    raise SystemExit(error.stderr.strip() or "Pandoc failed to typeset method.md.") from None

method = result.stdout.replace('<h3 class="proof-step">', "<h3>")
method = re.sub(r'<div class="worked">\s*<p>(.*?)</p>\s*</div>',
                r'<p class="worked">\1</p>', method, flags=re.DOTALL)
method = re.sub(r'<p>(<math display="block".*?</math>)</p>',
                r'<div class="equations"><div class="eq-line">\1</div></div>', method)
method = method.replace('</div></div>\n<div class="equations"><div class="eq-line">',
                        '</div>\n<div class="eq-line">')
html = template.replace(marker, method)

style = (source / "page.css").read_text(encoding="utf-8")
html = html.replace('<link rel="stylesheet" href="page.css">', f"<style>{style}</style>")
script_tags = re.compile(r'<script defer src="([^"]+)"></script>')
scripts = "\n".join((source / name).read_text(encoding="utf-8")
                    for name in script_tags.findall(html))
html = script_tags.sub("", html).replace("</body>", f"<script>{scripts}</script></body>")
(root / "index.html").write_text(html, encoding="utf-8")
print("Built index.html")
