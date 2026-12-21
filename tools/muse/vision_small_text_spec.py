# Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
# Writes spec.txt (lines of text at 10, 12 and 14 px, Korean and English, for vision_small_text_draw.swift) and facts.json
# (what vision_prompts.py --score-small looks for). Run in an empty folder.
import random, json
random.seed(7)
W,H=1600,1200
rows=[]; facts={}
blocks=[("A",10),("B",12),("C",14)]
y=20
spec=[]
for name,size in blocks:
    spec.append((size+4,30,y,f"Block {name} ({size} px text)")); y+=size+14
    facts[name]=[]
    for i in range(1,7):
        code=f"{random.choice('QKXZ')}{random.choice('PRTW')}-{random.randint(1000,9999)}"
        order=random.randint(10000,99999)
        amt=random.randint(10,999)*100+random.randint(0,9)*10
        ko=f"{i}. 주문번호 {order} 수령인 {random.choice(['김서연','이도윤','박지후','최하은','정우진'])} 금액 {amt:,}원"
        en=f"{i}. Ref {code} owner {random.choice(['Hanna','Marcus','Priya','Tobias','Lena'])} total {amt/100:,.2f} USD"
        spec.append((size,30,y,ko)); y+=size+6
        spec.append((size,30,y,en)); y+=size+6
        facts[name].append({"ko_order":str(order),"ko_amt":f"{amt:,}","en_ref":code,"en_amt":f"{amt/100:,.2f}"})
    y+=40
open('spec.txt','w').write("\n".join(f"{s}\t{x}\t{yy}\t{t}" for s,x,yy,t in spec)+"\n")
json.dump(facts,open('facts.json','w'),ensure_ascii=False,indent=1)
print(y)
