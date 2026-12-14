from argparse import ArgumentParser
from pathlib import Path
from xml.sax.saxutils import escape
import json
from reportlab.lib.pagesizes import letter
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.pdfgen import canvas
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph

root=Path(__file__).resolve().parent
chapters=json.loads((root/"story.json").read_text())["chapters"]
faces={"Body":"Arial.ttf","Demi":"Arial Bold.ttf","Figure":"Georgia.ttf"}
for f,file in faces.items():pdfmetrics.registerFont(TTFont(f,str(Path("/System/Library/Fonts/Supplemental")/file)))
pdfmetrics.registerFontFamily("Body",normal="Body",bold="Demi")
ink=colors.HexColor("#192F32"); teal=colors.HexColor("#006B60"); muted=colors.HexColor("#496461"); rule=colors.HexColor("#B8CCC2"); pale=colors.HexColor("#E7F0E9")
parser=ArgumentParser()
parser.add_argument("--output",type=Path,default=root/"Paper walkthrough — speaker guide.pdf")
output=parser.parse_args().output
output.parent.mkdir(parents=True,exist_ok=True)
pdf=canvas.Canvas(str(output),pagesize=letter)
pdf.setTitle("Neural Bandit Committees | Animated walkthrough speaker guide")
pdf.setAuthor("Presentation notes for Abhi Wadhwa")
L,R=44,568

def text(s,x,y,f="Body",pt=10,col=ink,right=False):
    pdf.setFont(f,pt);pdf.setFillColor(col)
    if right: pdf.drawRightString(x,y,s)
    else: pdf.drawString(x,y,s)

def para(s,x,top,w,pt=10.8,leading=14.6,col=ink):
    style=ParagraphStyle("guide",fontName="Body",fontSize=pt,leading=leading,textColor=col)
    p=Paragraph(s,style);_,h=p.wrap(w,1000);p.drawOn(pdf,x,top-h);return top-h

def head(n,title,sub):
    text("Deep Learning   /   Animated paper walkthrough",L,753,"Demi",9.4,teal)
    text("Abhi Wadhwa",R,753,"Body",9.4,muted,True)
    text(title,L,718,"Figure",26)
    text(sub,L,693,"Body",10.8,muted)
    pdf.setStrokeColor(rule);pdf.line(L,680,R,680)
    text(str(n)+" / 3",R,24,"Body",8.2,muted,True)

def hm(s):return f"{int(s)//60}:{int(s)%60:02d}"

names=["The forest example","Who chooses and who learns","Why the update weighs 140 or 1","What a paired seed holds fixed","The historical accuracy gap","The 22.36% regret reduction","The changing-label counterexample","The three-member committee"]
anchors=["§1, p. 1","§3.1, p. 2","Eqs. 3 and 5, p. 2","§4, p. 3","Table 2, p. 5","Tables 5–6, p. 7","Table 5, p. 7","Table 7, p. 7"]

def block(i,y):
    s=chapters[i]
    text(hm(s["start"])+"–"+hm(s["start"]+s["length"]),L,y-11,"Demi",10.5,teal)
    text(anchors[i],L,y-28,"Body",8.9,muted)
    text(names[i],L+91,y-11,"Demi",12.5)
    return para(escape(s["speech"]),L+91,y-18,R-L-91)-15

head(1,"Background and method","Timed narration for the 4:36 movie. The live presenter lets you set the pace.")
pdf.setFillColor(pale);pdf.roundRect(L,577,R-L,87,6,fill=1,stroke=0)
text("Presenting live",L+13,645,"Demi",11.5,teal)
para("Open <b>Neural Bandit Presenter</b> and share its window. The right and left arrows advance and rewind the visuals. <b>H</b> hides the controls. <b>Play through</b> runs the timed talk. For the same timing in a video player, open <b>Paper and animations.mp4</b>. Both versions show the paper alongside the figures.",L+13,633,R-L-26,10.4,14)
y=558
for i in range(4):y=block(i,y)
assert y>57, y
pdf.setStrokeColor(rule);pdf.line(L,42,R,42)
text("The terrain is an illustration. Forest labels and feature definitions come from the UCI Covertype dataset.",L,25,"Body",8.1,muted)
pdf.linkURL("https://archive.ics.uci.edu/dataset/31/covertype",(L,21,524,36),relative=0)
pdf.showPage()

head(2,"Findings and professor Q&A","The timed talk ends at 4:36. Both Q&A animations are available from the chapter menu.")
y=664
for i in range(4,8):y=block(i,y)
text("For the professor’s questions",L,y-6,"Demi",12,teal);y-=17
y=para("<b>Could a smaller learning rate explain it?</b> In the earlier weighting study, dividing marginal weights by seven removed measured extreme saturation. Unweighted fitting still had lower regret. A separate learning-rate search would test the broader explanation.",L,y,R-L,10.4,13.6)-6
y=para("<b>How can eight wins miss the rule?</b> The interval measures the average benefit. The two-sided sign test counts wins and losses. Eight of ten gave p = .1094. The protocol required both criteria.",L,y,R-L,10.4,13.6)
assert y>47, y
pdf.setStrokeColor(rule);pdf.line(L,42,R,42)
text("Historical benchmark by Allesiardo, Féraud and Bouneffouf (2014). Experimental results are from the class paper.",L,25,"Body",8.1,muted)
pdf.linkURL("https://arxiv.org/pdf/1409.8191",(L,21,330,36),relative=0)
pdf.showPage()

head(3,"Questions to rehearse","Short answers with the equation, section or table you can point to in the paper.")
questions=[
    ("What did you contribute?", "§3.1, p. 2  ·  §5.3, p. 4",
     "Ordinary squared-error fitting already exists. My contribution was testing what happens when you change the weight on each observed reward. I kept the network bank, exploration rule and model-selection rule fixed in the direct neural comparison."),
    ("Why could inverse weighting hurt?", "§3.2, p. 2  ·  Eqs. 7–10",
     "Marginal inverse weighting gives rare actions more influence. In expectation at a fixed model state, it recovers the sum of the action gradients. Unweighted training emphasizes actions the policy actually samples. The online evaluation asks which update leads to better decisions over time."),
    ("How can you measure regret if only one reward is observed?", "Eq. 1, p. 1  ·  §4.1, p. 3",
     "The simulator’s evaluator knows the expected reward of every action. It scores the gap between the best action and the one the learner played. On CoverType the evaluator knows the true label, so a wrong choice costs one mistake. The learner sees only its chosen reward."),
    ("How strong is the primary result?", "Table 6, p. 7",
     "The unit of comparison is one paired seed. All twenty favored unweighted fitting. The mean benefit was 919.27 regret units, with a paired 95% bootstrap interval from 815.17 to 1,036.06. The 20,000 decisions describe the length of each run."),
    ("Why keep LinUCB in a deep-learning study?", "§4.2, p. 3  ·  Table 5, p. 7",
     "It gives me a simpler control. LinUCB fits a linear reward model per action and explores using an uncertainty bonus. It achieved the best mean on five tasks. My positive claim concerns the improvement within the neural committee. Both forest streams come from one dataset."),
    ("Does the update explain the gap with the 2014 paper?", "§2, pp. 1–2  ·  Table 2, p. 5",
     "The cause is still open. I had to interpret details of the historical implementation without its source code. The later experiment matched settings between its neural methods and used its own learning rates and exploration. It answers a separate question.")
]
y=665
for q,anchor,answer in questions:
    text(q,L,y-9,"Demi",12.1)
    text(anchor,L,y-25,"Body",8.6,teal)
    y=para(escape(answer),L,y-33,R-L,10.5,13.8)-17
assert y>45, y
pdf.setStrokeColor(rule);pdf.line(L,42,R,42)
text("The chapter menu contains the learning-rate and committee-size animations for live questions.",L,25,"Body",8.1,muted)
pdf.showPage();pdf.save()
