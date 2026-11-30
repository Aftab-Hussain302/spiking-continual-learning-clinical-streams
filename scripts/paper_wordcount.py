#!/usr/bin/env python3
"""Count words the way the journal does and check the limits of a Nature Machine Intelligence Article.

    python3 scripts/paper_wordcount.py --paper <manuscript folder>

Main text = introduction + Results + Discussion of main.tex, without the abstract, Methods, references and figure
legends (limit 3,500). Abstract limit 150. Display items of the main text: 6. Extended Data items: 10.
References: a guide value of about 50."""
import argparse, os, re, sys


def strip(tex):
    tex = re.sub(r"(?<!\\)%.*", "", tex)                                     # comments
    tex = re.sub(r"\\begin\{(equation|aligned|figure\*?|table\*?)\}.*?\\end\{\1\}", " ", tex, flags=re.S)
    tex = re.sub(r"\\(cite|ref|label|input|url)\{[^}]*\}", " ", tex)
    tex = re.sub(r"\\(section|subsection)\*?\{([^}]*)\}", r" \2 ", tex)
    tex = re.sub(r"\$[^$]*\$", " X ", tex)                                    # a formula counts as one word
    tex = re.sub(r"\\v[A-Z][A-Za-z]*(\{\})?", " N ", tex)                     # a value macro counts as one word
    tex = re.sub(r"\\[A-Za-z]+\*?(\[[^\]]*\])?", " ", tex)                    # other commands
    tex = re.sub(r"[{}~]", " ", tex)
    return [w for w in re.split(r"\s+", tex) if re.search(r"[A-Za-z0-9]", w)]


def between(s, a, b):
    i = s.index(a) + len(a); return s[i:s.index(b, i)]


def braces(s, start):
    d = 0
    for j in range(start, len(s)):
        if s[j] == "{" and s[j - 1] != "\\": d += 1
        elif s[j] == "}" and s[j - 1] != "\\": d -= 1
        if d == 0: return s[start + 1:j]
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--paper", default=".", help="folder that holds main.tex")
    ROOT = ap.parse_args().paper; s = open(os.path.join(ROOT, "main.tex"), encoding="utf-8").read(); nocomment = re.sub(r"(?<!\\)%.*", "", s)
    parts = {"introduction": between(s, "\\linenumbers", "\\section{Results}"), "results": between(s, "\\section{Results}", "\\section{Discussion}"),
             "discussion": between(s, "\\section{Discussion}", "\\section{Methods}")}
    n = {k: len(strip(v)) for k, v in parts.items()}; n["results"] -= 1; n["discussion"] -= 0     # the heading "Results" is not text
    abstract = len(strip(braces(s, s.index("\\abstract{") + len("\\abstract")))); methods = len(strip(between(s, "\\section{Methods}", "\\subsection*{Data availability}")))
    body, ed = nocomment.split("\\extendeddata")[0], nocomment.split("\\extendeddata")[1]
    items = len(re.findall(r"\\begin\{(?:figure|table)\*?\}", body)); eds = len(re.findall(r"\\begin\{(?:figure|table)\*?\}", ed))
    bbl = os.path.join(ROOT, "main.bbl")
    refs = len(re.findall(r"\\bibitem", open(bbl, encoding="utf-8").read())) if os.path.exists(bbl) else len({k.strip() for g in re.findall(r"\\cite\{([^}]*)\}", nocomment) for k in g.split(",")})
    total = sum(n.values()); bad = 0

    def line(name, value, limit=None, hard=True):
        nonlocal bad
        if limit is None: print("%-46s %6d" % (name, value)); return
        ok = value <= limit; bad += (not ok) and hard
        print("%-46s %6d / %d  %s" % (name, value, limit, "ok" if ok else ("OVER THE LIMIT" if hard else "above the guide value")))
    line("Abstract", abstract, 150); line("Main text", total, 3500)
    for k in ("introduction", "results", "discussion"): line("  " + k, n[k])
    line("Methods (no limit; be concise)", methods); line("Display items, main text", items, 6); line("Extended Data items", eds, 10)
    line("References (guide value)", refs, 50, hard=False)
    return 1 if bad else 0


if __name__ == "__main__": sys.exit(main())
