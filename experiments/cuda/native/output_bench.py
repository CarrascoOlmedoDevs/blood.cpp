from bloodflow import suite,root,json
rows=[]
for b in (16,8,1):
    rows+=suite(5,b,24,'base OUTPUT',5)
    (root/'output.json').write_text(json.dumps(rows,indent=1))
