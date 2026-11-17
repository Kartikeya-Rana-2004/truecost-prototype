"""Match every number in the paper against saved analysis artifacts (JSON values and numbers in RESULTS/markdown).
A paper number matches if some artifact value, possibly x100 (percent), rounds to it at the paper's precision."""
import json, re, glob, math, sys
P = open('paper/TrueCost_Paper.tex').read()
body = P.split('\\begin{document}')[1].split('\\begin{thebibliography}')[0]
SRC = (glob.glob('analysis_*/*.json') + glob.glob('audit_development_studies/*.json') + glob.glob('prototype/artifacts/model_card.json')
       + glob.glob('prototype/artifacts/versions/*/model_card.json'))
MD = []  # JSON only in this pass
vals = {}
def walk(x, src, path=''):
    if isinstance(x, bool): return
    if isinstance(x, (int, float)):
        vals.setdefault(float(x), set()).add(f'{src}:{path}')
    elif isinstance(x, dict):
        for k, v in x.items(): walk(v, src, f'{path}.{k}')
    elif isinstance(x, list) and len(x) <= 40:
        for i, v in enumerate(x): walk(v, src, f'{path}[{i}]')
for f in SRC:
    try: walk(json.load(open(f)), f)
    except Exception as e: print('skip', f, e, file=sys.stderr)
for f in MD:
    for m in re.finditer(r'-?\d[\d,]*\.?\d*', open(f, errors='ignore').read()):
        try: vals.setdefault(float(m.group().replace(',', '')), set()).add(f'{f}:text')
        except ValueError: pass
keys = sorted(vals)
import bisect
def match(num, dec):
    tol = 0.5 * 10 ** (-dec) + 1e-9
    hits = set()
    for target in (num, num / 100, -num):
        t = tol if target is not num / 100 else tol / 100
        i = bisect.bisect_left(keys, target - t)
        while i < len(keys) and keys[i] <= target + t:
            hits |= vals[keys[i]]; i += 1
    return hits
txt = re.sub(r'%.*', '', body)
txt = txt.replace('{,}', ',').replace('$-$', '-').replace('$', '')
lines = txt.split('\n'); out = []
for ln, line in enumerate(lines, 1):
    for m in re.finditer(r'(?<![\w.\\])-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.\\])-?\d+(?:\.\d+)?', line):
        s = m.group(); n = float(s.replace(',', '')); dec = len(s.split('.')[1]) if '.' in s else 0
        if abs(n) < 10 and dec == 0: continue  # section numbers, k, small counts: checked by hand
        h = match(n, dec)
        out.append((ln, s, len(h), sorted(h)[:2], line.strip()[:60]))
un = [o for o in out if o[2] == 0]
print('numbers checked', len(out), 'matched', len(out) - len(un), 'unmatched', len(un))
for o in un: print(f'UNMATCHED body-line {o[0]:4d} {o[1]:>10s} | {o[4]}')
json.dump([dict(line=o[0], value=o[1], n_sources=o[2], example_sources=o[3]) for o in out], open('paper/audit/number_matches.json', 'w'), indent=1)
