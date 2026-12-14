from pathlib import Path
from functools import lru_cache
import json
import math

import contourpy
import numpy as np
import skia

ROOT = Path(__file__).resolve().parent
STORY = json.loads((ROOT / "story.json").read_text())["chapters"]
DATA = json.loads((ROOT / "evidence.json").read_text())
W, H = 1200, 900
BG = "#F8F6EF"
INK = "#192F32"
MUTED = "#486260"
RULE = "#BACAC0"
SOFT = "#E6ECE2"
WHITE = "#FFFDF8"
TEAL = "#006B60"
MINT = "#CAE4D7"
RUST = "#A9492D"
ROSE = "#F3DDCF"
BLUE = "#466785"
GOLD = "#966320"
FM = skia.FontMgr.RefDefault()

def rgb(h):
    return tuple(int(h[i:i+2],16) for i in (1,3,5))

def blend(a,b,q):
    return "#%02x%02x%02x" % tuple(round(x*(1-q)+y*q) for x,y in zip(rgb(a),rgb(b)))

def paint(h, alpha=1, stroke=None):
    p=skia.Paint(AntiAlias=True, Color=skia.ColorSetARGB(round(255*max(0,min(1,alpha))),*rgb(h)))
    if stroke is not None:
        p.setStyle(skia.Paint.kStroke_Style)
        p.setStrokeWidth(stroke)
        p.setStrokeCap(skia.Paint.kRound_Cap)
        p.setStrokeJoin(skia.Paint.kRound_Join)
    return p

@lru_cache(maxsize=180)
def font(role, size):
    family = "Georgia" if role in ("serif","italic") else ("Menlo" if role=="mono" else "Avenir Next")
    style = skia.FontStyle.Bold() if role=="bold" else (skia.FontStyle.Italic() if role=="italic" else skia.FontStyle.Normal())
    result=skia.Font(FM.matchFamilyStyle(family,style),size)
    result.setSubpixel(True)
    result.setEdging(skia.Font.Edging.kAntiAlias)
    return result

def tx(c,s,x,y,size=29,color=INK,role="sans",align="left",alpha=1,maxw=None):
    if alpha<=0: return
    s=str(s)
    f=font(role,size)
    if maxw and f.measureText(s)>maxw:
        f=font(role,round(size*maxw/f.measureText(s),1))
    width=f.measureText(s)
    if align=="right": x-=width
    if align=="center": x-=width/2
    c.drawString(s,x,y,f,paint(color,alpha))

def wrap(s,width,size,role="sans"):
    words=s.split()
    lines=[]
    current=""
    for word in words:
        candidate=current+" "+word if current else word
        if current and font(role,size).measureText(candidate)>width:
            lines.append(current); current=word
        else: current=candidate
    if current: lines.append(current)
    return lines

def label(c,s,x,y,alpha=1,color=MUTED,size=19):
    tx(c,s.upper(),x,y,size,color,"bold",alpha=alpha)

def seg(c,x1,y1,x2,y2,color=RULE,width=2,alpha=1):
    if alpha>0: c.drawLine(x1,y1,x2,y2,paint(color,alpha,width))

def circ(c,x,y,r,fill,alpha=1,outline=False,w=2):
    if alpha>0 and r>0: c.drawCircle(x,y,r,paint(fill,alpha,w if outline else None))

def rect(c,x,y,w,h,col,alpha=1,r=0,stroke=None):
    if alpha<=0 or w<=0 or h<=0: return
    rr=skia.Rect.MakeXYWH(x,y,w,h)
    if r: c.drawRoundRect(rr,r,r,paint(col,alpha,stroke))
    else: c.drawRect(rr,paint(col,alpha,stroke))

def path(c,pts,col,width=2,alpha=1,closed=False,fill=False):
    if len(pts)<2 or alpha<=0: return
    p=skia.Path(); p.moveTo(float(pts[0][0]),float(pts[0][1]))
    for x,y in pts[1:]: p.lineTo(float(x),float(y))
    if closed: p.close()
    c.drawPath(p,paint(col,alpha,None if fill else width))

def ramp(t,start,duration):
    z=min(1,max(0,(t-start)/duration))
    return z*z*(3-2*z)

def check(c,x,y,s=1,alpha=1):
    path(c,[(x-8*s,y),(x-2*s,y+6*s),(x+10*s,y-8*s)],TEAL,3*s,alpha)

def chrome(c,sc,t):
    c.clear(skia.ColorSetRGB(*rgb(BG)))
    rect(c,62,48,35,4,TEAL)
    label(c,sc["section"],111,58,size=20)
    tx(c,sc["ref"],1138,59,22,MUTED,"sans","right")
    seg(c,62,87,1138,87)
    tx(c,sc["title"],59,164,57,INK,"serif",maxw=1080)
    for j,line in enumerate(wrap(sc["subtitle"],1070,26)):
        tx(c,line,63,213+j*33,26,MUTED)

def footer(c,sc,t):
    seg(c,62,767,1138,767)
    b=max(i for i,v in enumerate(sc["beats"]) if v["at"]<=t+1e-8)
    opacity=1 if b==0 else ramp(t,sc["beats"][b]["at"],.48)
    cap=sc["beats"][b]["caption"]
    lines=wrap(cap,1070,29)
    for j,line in enumerate(lines):
        tx(c,line,63,817+j*35,29,INK,"sans",alpha=opacity)
    if sc["key"]=="forest" and b==0 and len(lines)==1:
        tx(c,"Abhi Wadhwa  /  Revisiting Reward Learning in Neural Bandit Committees",63,858,19,MUTED)

@lru_cache(maxsize=1)
def terrain():
    # An expressly illustrative terrain field, independent of course observations.
    w,h=480,392
    u,v=np.meshgrid(np.linspace(0,1,510),np.linspace(0,1,408))
    z=(1.4*np.exp(-((u-.25)**2/.06+(v-.3)**2/.22))+
       1.0*np.exp(-((u-.86)**2/.07+(v-.72)**2/.13))+
       .30*np.sin(9*u+3*v)+.12*np.cos(12*v-6*u)+.07*np.sin(14*u+13*v))
    z=(z-z.min())/(z.max()-z.min())
    base=np.array([224,233,206]); dark=np.array([112,162,133])
    light=np.clip(z*.85+.06,0,1)[...,None]
    a=np.zeros((*z.shape,4),np.uint8)
    a[:,:,:3]=(base*(1-light)+dark*light).astype(np.uint8); a[:,:,3]=255
    field=skia.Image.fromarray(a,skia.ColorType.kRGBA_8888_ColorType)
    surf=skia.Surface(w*2,h*2); c=surf.getCanvas(); c.scale(2,2)
    c.drawImageRect(field,skia.Rect.MakeWH(w,h),skia.SamplingOptions(skia.FilterMode.kLinear))
    cg=contourpy.contour_generator(x=np.linspace(0,w,510),y=np.linspace(0,h,408),z=z)
    for i,level in enumerate(np.linspace(.025,.98,30)):
        for pts in cg.lines(level):
            path(c,pts[::2] if len(pts)>8 else pts,"#416F59",1.45 if i%4==0 else .65,.69 if i%4==0 else .51)
    for x in range(40,w,80): seg(c,x,0,x,h,"#6D8A72",.6,.34)
    for y in range(35,h,70): seg(c,0,y,w,y,"#6D8A72",.6,.34)
    return surf.makeImageSnapshot()

def forest(c,t):
    a=ramp(t,0,2.1); choose=ramp(t,9,2.1); feedback=ramp(t,18,2)
    x,y,w,h=64,291,480,392
    label(c,"Illustrative forest plot",x,272)
    c.save(); c.clipRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(x,y,w,h),7,7),doAntiAlias=True)
    c.drawImageRect(terrain(),skia.Rect.MakeXYWH(x,y,w,h),skia.SamplingOptions(skia.FilterMode.kLinear))
    px=x+246; py=y+183
    circ(c,px,py,27+17*(1-a),WHITE,.88,True,3)
    circ(c,px,py,8,INK)
    seg(c,px+17,py-19,px+74,py-73,INK,2)
    rect(c,px+70,py-97,131,33,BG,.95,3)
    tx(c,"Sample plot",px+81,py-73,19,INK,"bold")
    c.restore()
    tx(c,"Features include elevation, slope and soil.",x,720,23,MUTED,maxw=483)
    label(c,"Possible cover type",592,272)
    tx(c,"Feedback",1137,272,20,MUTED,"bold","right")
    names=["Spruce / fir","Lodgepole pine","Ponderosa pine","Cottonwood / willow","Aspen","Douglas-fir","Krummholz"]
    for i,name in enumerate(names):
        yy=292+i*57
        if i==1 and choose: rect(c,580,yy-1,559,49,MINT,choose,5)
        circ(c,605,yy+24,8,TEAL if i==1 and choose else MUTED,.85,not(i==1 and choose),2)
        tx(c,name,630,yy+32,26,INK,"bold" if i==1 and choose else "sans")
        if i==1 and feedback:
            tx(c,"0",1120,yy+32,29,RUST,"bold","right",feedback)
        else:
            tx(c,"?",1120,yy+32,27,MUTED,"sans","right",.69)
    tx(c,"Example feedback",1138,720,20,MUTED,"sans","right",feedback)

def committee(c,t):
    choose=ramp(t,10,2.4); back=ramp(t,22,2.4)
    x0,y0=159,363; sx,sy=112,85
    label(c,"Hidden units",x0,295)
    for j,v in enumerate(["1","5","25","50","100"]):
        tx(c,v,x0+j*sx+45,338,24,MUTED,"bold","center")
    for row,rate in enumerate([".001",".01",".1"]):
        tx(c,rate,134,y0+row*sy+38,25,INK,"sans","right")
        for col in range(5):
            x=x0+col*sx; y=y0+row*sy
            drawn=.38+.62*ramp(t,.06*(col+row),1.25)
            active=col==3 and row==1
            rect(c,x,y,94,57,blend(SOFT,MINT,choose) if active else SOFT,drawn,6)
            rect(c,x,y,94,57,TEAL if active and choose else RULE,drawn,6,3 if active and choose else 1.3)
            for k in range(7):
                hi=back if k==4 else 0
                rect(c,x+10+k*10.6,y+17,6.3,23,blend("#82998C",TEAL,hi),drawn*(1 if k==4 else 1-.52*back),2)
    tx(c,"Learning rate",65,644,22,MUTED)
    tx(c,"Each group of seven marks is one member.",65,702,24,MUTED)
    seg(c,746,300,746,706)
    label(c,"Selected member",791,349,alpha=.45+.55*choose)
    tx(c,"Width 50",790,412,46,TEAL,"serif",alpha=choose)
    tx(c,"Learning rate .01",793,453,26,INK,alpha=choose)
    seg(c,793,494,1128,494)
    tx(c,"Action 4",791,554,39,INK,"serif",alpha=choose)
    tx(c,"Reward 0",791,603,31,RUST,"bold",alpha=back)
    if back:
        rect(c,792,644,8,23,TEAL,back,2)
        tx(c,"Network for action 4",813,663,23,MUTED,alpha=back)
    if not choose:
        tx(c,"EXP3 samples one",791,419,29,MUTED)
        tx(c,"configuration.",791,458,29,MUTED)

def weights(c,t):
    grid=ramp(t,0,2.3); hit=ramp(t,12,2.2); compare=ramp(t,25,2.8)
    x,y=65,323; spacing=25
    label(c,"140 equally likely tickets",65,291)
    for j in range(20):
        for i in range(7):
            exp=j==19
            color=TEAL if exp else "#CAD4C8"
            if exp and i==4: color=blend(TEAL,RUST,hit)
            rect(c,x+j*spacing,y+i*spacing,18,18,color,.30+.70*grid,3)
    circ(c,x+19*spacing+9,y+4*spacing+9,17,RUST,hit,True,2.7)
    rect(c,65,546,16,16,"#CAD4C8",1,2);tx(c,"133 exploit",92,562,24,INK)
    rect(c,258,546,16,16,TEAL,1,2);tx(c,"7 explore",285,562,24,INK)
    tx(c,"Exploration share per action",63,646,24,MUTED)
    tx(c,"0.05 ÷ 7",63,703,44,INK,"serif")
    seg(c,628,283,628,717)
    label(c,"Chance of action 4",668,302)
    tx(c,"1 in 140",664,390,67,INK,"serif",alpha=hit)
    if hit<1: tx(c,"5% explore",665,390,55,TEAL,"serif",alpha=1-hit)
    seg(c,667,426,1137,426)
    label(c,"Gradient multiplier",667,469,alpha=.4+.6*compare)
    for i,(name,num,col) in enumerate([("Matched NB2","140×",RUST),("Unweighted","1×",TEAL)]):
        yy=555+108*i
        tx(c,name,668,yy,28,INK,alpha=compare)
        tx(c,num,1136,yy+6,55,col,"serif","right",compare)
        if i==0: seg(c,668,yy+37,1138,yy+37,RULE,1.5,compare)
    if compare<.98: tx(c,"Each model’s own gradient",668,571,26,MUTED,alpha=1-compare)

def design(c,t):
    pair=ramp(t,10,2.2); total=ramp(t,19,2.8)
    label(c,"Short demo, seed 0, round 38",64,284)
    circ(c,199,457,77,MINT);circ(c,199,457,77,TEAL,1,True,2)
    tx(c,"Same",199,451,29,TEAL,"bold","center")
    tx(c,"context",199,487,29,TEAL,"bold","center")
    for idx,(yy,method,act,col) in enumerate([(375,"Matched NB2","5",RUST),(535,"Unweighted","2",TEAL)]):
        pts=[(276,457),(345,457),(406,yy),(463,yy)]
        path(c,pts,col,3,.62)
        q=ramp(t,10,1.7) if idx==0 else ramp(t,10.25,1.7)
        if 0<q<1:
            sx=276+q*187; sy=457+(yy-457)*q; circ(c,sx,sy,8,col)
        tx(c,method,478,yy+8,30,col,"bold")
        tx(c,"Action "+act,774,yy+8,28,INK,alpha=pair)
        tx(c,"Reward 0",1137,yy+8,27,MUTED,"sans","right",pair)
    seg(c,63,624,1138,624)
    label(c,"Six-task comparison",64,668,alpha=.4+.6*total)
    tx(c,"5 methods  ×  6 tasks  ×  20 seeds  =  600 runs",64,729,39,INK,"serif",alpha=total,maxw=1070)

def reference(c,t):
    f1=ramp(t,9,2.8);f2=ramp(t,18,2.8)
    left,right=269,1104
    def xx(val):return left+(val-60)/20*(right-left)
    label(c,"Final-window accuracy",63,290)
    circ(c,689,280,8,BG);circ(c,689,280,8,INK,1,True,2.5)
    tx(c,"2014 report",707,287,23,MUTED)
    circ(c,914,280,8,TEAL)
    tx(c,"Reconstruction",932,287,23,MUTED)
    for v in [60,65,70,75,80]:
        x=xx(v);seg(c,x,329,x,628,RULE,1.3,.8)
        tx(c,str(v)+"%",x,670,23,MUTED,"sans","center")
    for y,name,old,new,q in [(405,"NeuralBandit2",76,63.17,f1),(542,"LinUCB",72,72.06,f2)]:
        tx(c,name,64,y+9,27,INK,"bold")
        ox=xx(old); nx=xx(new); cur=ox+(nx-ox)*q
        seg(c,min(ox,cur),y,max(ox,cur),y,TEAL,5,q)
        circ(c,ox,y,13,BG);circ(c,ox,y,13,INK,1,True,2.8)
        tx(c,str(old)+"%",ox,y-25,27,INK,"bold","center")
        circ(c,cur,y,8.3,TEAL,q)
        tx(c,f"{new:.2f}%",nx,y+45,30,TEAL,"bold","center",q)
    tx(c,"Reconstruction means over ten seeds per method.",64,725,23,MUTED)

def poly_to(data, frac):
    target=20000*frac
    points=[]
    for i,(x,y) in enumerate(data):
        if x<=target: points.append((x,y))
        else:
            if i:
                x0,y0=data[i-1]; q=(target-x0)/(x-x0)
                points.append((target,y0+(y-y0)*q))
            break
    return points

def primary(c,t):
    grow=ramp(t,9,6.0); benefit=ramp(t,25,2.6); wins=ramp(t,38,2.7)
    L,T,R,B=125,302,837,589
    def xx(v):return L+(R-L)*v/20000
    def yy(v):return B-(B-T)*v/4500
    label(c,"Mean cumulative regret",64,274)
    for val in [0,1000,2000,3000,4000]:
        y=yy(val);seg(c,L,y,R,y,RULE,1.4);tx(c,"0" if val==0 else str(val//1000)+"k",L-12,y+7,22,MUTED,"sans","right")
    for val in [0,5000,10000,15000,20000]:
        x=xx(val);seg(c,x,B,x,B+7,MUTED,1.5)
        tx(c,"0" if val==0 else str(val//1000)+"k",x,B+31,21,MUTED,"sans","center")
    tx(c,"Decisions",R,B+60,20,MUTED,"sans","right")
    setups=[("nb2_original","Matched NB2",RUST,323),("unweighted_mse","Unweighted",TEAL,407),("linucb","LinUCB",BLUE,495)]
    for k,name,col,ly in setups:
        series=poly_to(DATA["curves"][k],grow)
        pts=[(xx(x),yy(y)) for x,y in series]
        if len(pts)>1: path(c,pts,col,4.6)
        if pts: circ(c,*pts[-1],5.5,col,max(.2,grow))
        a=ramp(t,13.6,1.3)
        if a:
            y=yy(DATA["means"][k]); path(c,[(R,y),(R+16,y),(884,ly+8)],col,1.8,a)
            tx(c,name,899,ly,23,col,"bold",alpha=a)
            tx(c,f"{DATA['means'][k]:,.0f}",899,ly+38,36,col,"serif",alpha=a)
    if grow<.05:
        tx(c,"Each choice adds its expected reward gap.",L+27,T+99,27,MUTED,alpha=1-grow/.05)
    seg(c,64,659,1138,659)
    tx(c,"22.36% less regret",64,722,42,TEAL,"serif",alpha=benefit,maxw=435)
    for i,val in enumerate(DATA["pairs"]):
        x=540+i*14; height=val/1800*38
        rect(c,x,717-height,8,height,TEAL,wins,2)
    tx(c,"20 / 20 wins",1136,716,29,TEAL,"bold","right",wins)
    if benefit>.98 and wins<1: tx(c,"919.27 fewer regret units",1136,716,27,MUTED,"sans","right",1-wins)

def exception(c,t):
    seen=ramp(t,0,2.5); last=ramp(t,11,2.7); magnify=ramp(t,21,2.7)
    label(c,"Task",64,288);label(c,"Best mean",412,288)
    names=["Stationary, default","Irregular, default","Stationary, high scale","Irregular, high scale","CoverType, stationary","CoverType, changing"]
    for i,name in enumerate(names):
        y=346+i*60
        if i==5:rect(c,53,y-36,566,49,blend(SOFT,MINT,last),.95,4)
        else:seg(c,64,y+19,610,y+19,RULE,1.2)
        tx(c,name,64,y,24,INK,"bold" if i==5 else "sans",maxw=329)
        val="Marginal IPS" if i==5 else "LinUCB"; col=GOLD if i==5 else BLUE
        tx(c,val,412,y,24,col,"bold",alpha=last if i==5 else ramp(t,i*.16,1.2))
    seg(c,649,280,649,704)
    label(c,"Changing CoverType",688,292,alpha=.48+.52*last)
    tx(c,"Mistakes in 50,000 rounds",688,336,27,INK,alpha=last,maxw=446)
    for j,(k,title,col) in enumerate([("v2_marginal","Marginal IPS",GOLD),("unweighted_mse","Unweighted",TEAL),("nb2_original","Matched NB2",RUST)]):
        y=412+j*107; val=DATA["changing"][k]
        tx(c,title,689,y,25,col,"bold",alpha=magnify);tx(c,f"{val:,.0f}",1136,y,30,INK,"bold","right",magnify)
        rect(c,689,y+19,448,9,SOFT,magnify,3)
        rect(c,689,y+19,448*val/30000*magnify,9,col,magnify,3)
    if last<.96: tx(c,"Four synthetic settings",689,451,28,MUTED,alpha=1-last);tx(c,"Two forest streams",689,495,28,MUTED,alpha=1-last)
    if last>.97 and magnify<.95: tx(c,"One new label mapping",688,462,27,MUTED,alpha=1-magnify);tx(c,"every 10,000 rounds",688,503,27,MUTED,alpha=1-magnify)
    tx(c,"IPS = inverse-probability weighting",64,727,22,MUTED,alpha=last)

def size(c,t):
    small=ramp(t,8,2.8); test=ramp(t,18,2.6)
    label(c,"Full committee",64,290)
    label(c,"Three-member committee",675,290,alpha=.4+.6*small)
    for col in range(5):
        for row in range(3):
            x=95+col*76; y=361+row*62
            clr=TEAL if col==2 and small else "#769386"
            circ(c,x,y,18,clr,1 if col==2 else 1-.65*small)
            if col==2 and small:
                x2=248+(730+row*75-248)*small; y2=y+(424-y)*small
                circ(c,x2,y2,19,TEAL,small)
    if small>.05:
        for row in range(3):tx(c,[".001",".01",".1"][row],730+row*75,484,22,MUTED,"sans","center",small)
        tx(c,"Width 25, three learning rates",675,535,24,MUTED,alpha=small,maxw=465)
    tx(c,"79,821",65,586,56,INK,"serif")
    tx(c,"11,025",675,586,56,TEAL,"serif",alpha=small)
    tx(c,"trainable reward weights",66,622,23,MUTED)
    tx(c,"86.19% fewer weights",675,622,25,TEAL,"bold",alpha=small)
    seg(c,64,650,1138,650)
    for i,val in enumerate(DATA["sizeEffects"]):
        x=81+i*29; circ(c,x,704,8,TEAL if val>0 else RUST,test)
    tx(c,"8 / 10 seed groups",398,714,28,INK,"bold",alpha=test)
    tx(c,"Sign-test p = .1094",1137,714,26,MUTED,"sans","right",test)

def scale(c,t):
    saturation=ramp(t,7,2.4); regret=ramp(t,15,2.4)
    label(c,"Reward update",65,327);label(c,"Extreme saturation",505,327);label(c,"Mean regret",926,327)
    for i,(name,sat,cum,col) in enumerate([("Marginal IPS","4.55%","3,841",GOLD),("Normalized IPS","0.00%","3,894",BLUE),("Unweighted","0.00%","3,186",TEAL)]):
        y=412+i*108
        seg(c,62,y+38,1138,y+38,RULE,1.5)
        tx(c,name,65,y,31,col,"bold")
        tx(c,sat,509,y,42,INK,"serif",alpha=saturation)
        tx(c,cum,931,y,42,col,"serif",alpha=regret)
    tx(c,"Normalized IPS uses 1 / (7p).",65,711,30,MUTED)

def sign(c,t):
    avg=ramp(t,8,2.4); pr=ramp(t,15,2.4)
    L,R=106,1094
    def xx(v):return L+(R-L)*(v+350)/800
    y=469
    for val in [-300,-200,-100,0,100,200,300,400]:
        x=xx(val);seg(c,x,370,x,540,INK if val==0 else RULE,2 if val==0 else 1.2);tx(c,str(val),x,577,21,MUTED,"sans","center")
    label(c,"Full bank minus small bank, regret units",64,298)
    for i,v in enumerate(DATA["sizeEffects"]):
        level=[-33,16,0,31,-15,0,20,-23,3,38][i]
        circ(c,xx(v),y+level,12.5,TEAL if v>0 else RUST,ramp(t,i*.11,1.0))
    if avg:
        x=xx(142.63);line_y=343
        seg(c,xx(14.66),line_y,xx(250.05),line_y,TEAL,4,avg)
        circ(c,x,line_y,7,TEAL,avg)
        tx(c,"Mean 142.63",x,line_y-17,23,TEAL,"bold","center",avg)
    tx(c,"8 favor the small bank",64,678,32,TEAL,"bold",alpha=pr)
    tx(c,"2 favor the full bank",1138,678,32,RUST,"bold","right",pr)

ART={f.__name__:f for f in (forest,committee,weights,design,reference,primary,exception,size,scale,sign)}

def frame(scene,t,scale_factor=1.2):
    surf=skia.Surface(round(W*scale_factor),round(H*scale_factor))
    c=surf.getCanvas()
    c.scale(scale_factor,scale_factor)
    chrome(c,scene,t)
    ART[scene["key"]](c,t)
    footer(c,scene,t)
    return surf.makeImageSnapshot()
