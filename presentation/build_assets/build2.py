import json, sys
B = json.load(open(sys.argv[5]))
BLOCKS = B
exec(B["head"])
exec(open(sys.argv[6]).read())
sldIdLst = prs.slides._sldIdLst
ids = list(sldIdLst)
front, drop, back = ids[:4], ids[4:12], ids[12:15]
new_ids = ids[15:]
main, backup = new_ids[:MAIN_COUNT], new_ids[MAIN_COUNT:]
for el in ids: sldIdLst.remove(el)
for el in front + main + back + backup: sldIdLst.append(el)
for el in drop: prs.part.drop_rel(el.get(qn("r:id")))
for n, sl in enumerate(prs.slides, start=1):
    if n == 1: continue
    for sh in sl.shapes:
        if sh.has_text_frame and sh.text_frame.text.strip().isdigit() and sh.left > Inches(11) and sh.top > Inches(6.9):
            sh.text_frame.paragraphs[0].runs[0].text = f"{n:02d}"
prs.save(OUT)
print("slides:", len(prs.slides), "main:", MAIN_COUNT)
