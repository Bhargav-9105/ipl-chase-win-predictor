import json
L=json.load(open("../lab_data.json")); base=json.load(open("base.json"))
r=lambda a,n=5:[round(x,n) for x in a]
models=[{k:([r(row) for row in m[k]] if k=="W0" else r(m[k]) if isinstance(m[k],list) else round(m[k],5)) for k in ("W0","b0","W1","b1")} for m in L["models"]]
V=[
("wankhede","Wankhede Stadium","Mumbai",173,130,64,1.0,["#6e2f2a","#e0665c"],6,True,["#2d6a3f","#37804c"]),
("eden","Eden Gardens","Kolkata",172,98,72,1.05,["#43366f","#9a86e0"],8,True,["#2d6a3f","#37804c"]),
("chepauk","MA Chidambaram Stadium","Chennai",166,96,66,1.0,["#a88717","#f2d45c"],6,False,["#33703f","#3d8650"]),
("chinnaswamy","M Chinnaswamy Stadium","Bengaluru",178,79,58,.95,["#8a1f2c","#e65b6c"],6,False,["#2d6a3f","#37804c"]),
("narendra","Narendra Modi Stadium","Ahmedabad",185,40,80,1.08,["#2f5c58","#7fcdbb"],8,True,["#2f7a45","#3a9054"]),
("arun","Arun Jaitley Stadium","Delhi",173,98,60,.98,["#8f3f25","#e89a6e"],6,False,["#2d6a3f","#37804c"]),
("sms","Sawai Mansingh Stadium","Jaipur",169,67,64,1.0,["#a0466a","#f2a8c6"],6,False,["#35753f","#3f8a4d"]),
("rajiv","Rajiv Gandhi International Stadium","Hyderabad",170,86,68,1.02,["#a85a14","#f6ae5a"],6,True,["#2d6a3f","#37804c"]),
("brabourne","Brabourne Stadium","Mumbai",179,27,56,.96,["#4d5c6a","#b9c8d6"],4,False,["#2d6a3f","#37804c"]),
("vizag","Dr. Y.S. Rajasekhara Reddy ACA-VDCA Stadium","Visakhapatnam",172,15,62,1.0,["#256a4f","#7fd6ac"],6,False,["#2f7a45","#3a9054"]),
]
venues=[dict(key=a,name=b,city=c,par=d,n=e,R=f,ez=g,stand=h,towers=i,roof=j,grass=k,tiers=3) for a,b,c,d,e,f,g,h,i,j,k in V]
E={"Chennai Super Kings":(1483,"CSK"),"Mumbai Indians":(1474,"MI"),"Royal Challengers Bengaluru":(1593,"RCB"),"Kolkata Knight Riders":(1524,"KKR"),"Delhi Capitals":(1495,"DC"),"Punjab Kings":(1501,"PBKS"),"Rajasthan Royals":(1486,"RR"),"Sunrisers Hyderabad":(1538,"SRH"),"Gujarat Titans":(1566,"GT"),"Lucknow Super Giants":(1473,"LSG")}
teams=[dict(name=k,elo=v[0],code=v[1]) for k,v in E.items()]
vmap=["narendra","brabourne","sms","vizag"]
paths=[]
for p,v in zip(L["paths"],vmap):
    q={k:p[k] for k in ("name","target","chasing","defending","in_test","won","legal","runs","wk","p","bat","bowl","br","wb")}
    q["chasing"]=q["chasing"].replace("Royal Challengers Bangalore","Royal Challengers Bengaluru"); q["venue"]=v; q["p"]=[round(x,4) for x in q["p"]]; paths.append(q)
paths=[paths[3],paths[1],paths[0],paths[2]]
D=dict(mean=r(L["mean"],6),std=r(L["std"],6),models=models,venues=venues,teams=teams,paths=paths,base={int(k):v for k,v in base.items()})
D["base"]={str(k):v for k,v in D["base"].items()}
D["base"]={int(k):{kk:vv for kk,vv in v.items()} for k,v in D["base"].items()}
MJ=json.load(open("models.json")); D["M"]=MJ["m"]; D["acc"]=MJ["acc"]
s=open("template3.html").read().replace("__CSS__",open("light.css").read()).replace("__MJ__",open("models_js.js").read()).replace("__DATA__",json.dumps(D,separators=(",",":")))
open("index.html","w").write(s); print(len(s)//1024,"KB")
