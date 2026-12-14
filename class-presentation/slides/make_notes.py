from argparse import ArgumentParser
from pathlib import Path
from xml.sax.saxutils import escape
import json

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

data = json.loads(Path(__file__).with_name("rehearsal.json").read_text())
paper_w, paper_h = letter
left = 45
right = paper_w - left
font_dir = Path("/System/Library/Fonts/Supplemental")
for face, name in (("Body", "Arial.ttf"), ("BodyBold", "Arial Bold.ttf"), ("Display", "Georgia.ttf")):
    pdfmetrics.registerFont(TTFont(face, str(font_dir / name)))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="BodyBold")

ink = colors.HexColor("#172B36")
muted = colors.HexColor("#4D6470")
teal = colors.HexColor("#17625C")
rule = colors.HexColor("#B7CDCB")
shade = colors.HexColor("#ECF4F2")

parser = ArgumentParser()
parser.add_argument("--output", type=Path, default=Path("class-presentation-cues.pdf"))
output = parser.parse_args().output
output.parent.mkdir(parents=True, exist_ok=True)
out = canvas.Canvas(str(output), pagesize=letter)
out.setTitle("Revisiting Reward Learning in Neural Bandit Committees — Five-minute talk and Q&A")
out.setAuthor("Presentation notes for Abhi Wadhwa")
out.setSubject("Timed script and professor Q&A")

def line(text, x, y, face, pts, color=ink, align="left"):
    out.setFont(face, pts)
    out.setFillColor(color)
    if align == "right":
        out.drawRightString(x, y, text)
    else:
        out.drawString(x, y, text)

def para(text, x, top, width, pts=10.7, leading=13.7, color=ink, face="Body"):
    style = ParagraphStyle("text", fontName=face, fontSize=pts, leading=leading, textColor=color)
    block = Paragraph(text, style)
    _, h = block.wrap(width, 1200)
    block.drawOn(out, x, top-h)
    return top-h

def head(title, sub, page):
    line("Deep Learning  /  Revisiting Reward Learning in Neural Bandit Committees", left, 754, "BodyBold", 9, teal)
    line("Abhi Wadhwa", right, 754, "Body", 9, muted, "right")
    line(title, left, 718, "Display", 24)
    line(sub, left, 696, "Body", 10.6, muted)
    out.setStrokeColor(rule)
    out.line(left, 684, right, 684)
    line(str(page) + " / 2", right, 25, "Body", 8.5, muted, "right")

def foot(text):
    out.setStrokeColor(rule)
    out.line(left, 39, right, 39)
    line(text, left, 25, "Body", 8.2, muted)

clock = [("0:00", "0:35"), ("0:35", "1:20"), ("1:20", "2:30"), ("2:30", "3:40"), ("3:40", "4:30")]
head("The five-minute talk", "Aim to finish at 4:30. The remaining 30 seconds cover pauses and slide changes.", 1)
y = 668
for index, item in enumerate(data["talk"]):
    start, stop = clock[index]
    line("Slide " + str(index+1), left, y-11, "BodyBold", 10, teal)
    line(start+"–"+stop, left, y-27, "Body", 9, muted)
    line(item["title"], left+67, y-11, "BodyBold", 12.3)
    y = para(escape(item["body"]), left+67, y-17, right-left-67) - 9

cut = "If you reach slide 5 after 4:20, use the short close. “Unweighted training beat matched NB2 on all six tasks. LinUCB won five overall, and marginal weighting won on changing CoverType.”"
box_top = y+1
test_style = ParagraphStyle("small", fontName="Body", fontSize=10.1, leading=13.3)
b = Paragraph(escape(cut), test_style)
_, height = b.wrap(right-left-22, 1000)
box_bottom = box_top-height-15
assert box_bottom >= 48, f"First page bottom {box_bottom:.1f}"
out.setFillColor(shade)
out.roundRect(left, box_bottom, right-left, height+15, 4, fill=1, stroke=0)
para("<b>If you reach slide 5 after 4:20, use the short close.</b> " + escape(cut.split("close. ",1)[1]), left+11, box_top-7, right-left-22, pts=10.1, leading=13.3)
foot("Slide numbers refer to the five-slide version. Numbers in the script are rounded for speech.")
out.showPage()

head("Five minutes with the professor", "Rehearse the first three questions first. Give the short answer, then pause for the follow-up.", 2)
y = 667
for question, answer in data["qa"]:
    y = para(escape(question), left, y, right-left, pts=11.8, leading=14, color=teal, face="BodyBold") - 3
    y = para(escape(answer), left, y, right-left, pts=10.5, leading=13.4) - 10
assert y+10 > 46, f"Second page bottom {y+10:.1f}"
foot("Paper Tables 2 and 4–7. Demo seed 0, round 30. Code in src/neuralbandit/agents/committee.py, gradients().")
out.showPage()
out.save()
print("Body area bottoms", round(box_bottom), round(y+10))
