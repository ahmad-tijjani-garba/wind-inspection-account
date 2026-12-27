"""Minimal .xlsx reader (stdlib only): first sheet -> list of rows of str/float/None."""
import re, zipfile, html
def read(fobj):
    z = zipfile.ZipFile(fobj); ss = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in re.findall(r"<si>(.*?)</si>|<si/>", z.read("xl/sharedStrings.xml").decode("utf8"), re.S): ss.append(html.unescape("".join(re.findall(r"<t[^>]*>(.*?)</t>", si, re.S))))
    x = z.read(sorted(n for n in z.namelist() if n.startswith("xl/worksheets/sheet"))[0]).decode("utf8")
    cell = re.compile(r'<c r="([A-Z]+)\d+"([^>]*?)(?:/>|>(.*?)</c>)', re.S); col = {}
    def ci(s):
        if s not in col:
            k = 0
            for ch in s: k = k * 26 + ord(ch) - 64
            col[s] = k - 1
        return col[s]
    for row in re.finditer(r"<row[^>]*>(.*?)</row>", x, re.S):
        r = {}
        for c, at, body in cell.findall(row.group(1)):
            m = re.search(r"<v>(.*?)</v>", body, re.S) or re.search(r"<t[^>]*>(.*?)</t>", body, re.S)
            if not m: continue
            v = m.group(1); r[ci(c)] = ss[int(v)] if 't="s"' in at else html.unescape(v) if 't="' in at and 't="n"' not in at else float(v)
        yield [r.get(j) for j in range(max(r) + 1)] if r else []
