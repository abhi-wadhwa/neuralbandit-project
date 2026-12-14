from argparse import ArgumentParser
from pathlib import Path
import plistlib
import shutil
import subprocess
from PIL import Image
import skia
from art import paint, path, circ, rect

ROOT=Path(__file__).resolve().parent
parser=ArgumentParser()
parser.add_argument("--output-dir",type=Path,default=ROOT)
parser.add_argument("--media-dir",type=Path)
parser.add_argument("--paper",type=Path,default=ROOT.parents[1]/"submission"/"paper.pdf")
args=parser.parse_args()
build=args.output_dir.resolve()
media=(args.media_dir or build).resolve()
bundle=build/"Neural Bandit Presenter.app"
contents=bundle/"Contents"
resources=contents/"Resources"
exe=contents/"MacOS"/"PaperWalkthrough"
resources.mkdir(parents=True,exist_ok=True)
exe.parent.mkdir(parents=True,exist_ok=True)
subprocess.run(["lipo","-create",str(build/"player-arm64"),str(build/"player-x64"),"-output",str(exe)],check=True)
exe.chmod(0o755)
for source, name in [(media/"NeuralBandit — animated walkthrough.mp4","talk.mp4"),(media/"Professor questions.mp4","questions.mp4"),
                     (args.paper,"paper.pdf"),(ROOT/"story.json","story.json")]:
    destination=resources/name
    if destination.exists(): destination.unlink()
    shutil.copy2(source,destination)
info=dict(CFBundleIdentifier="local.abhi.neuralbandit-paper-walkthrough",CFBundleExecutable="PaperWalkthrough",
          CFBundleName="Neural Bandit Presenter",CFBundleDisplayName="Neural Bandit Presenter",CFBundleVersion="1",
          CFBundleShortVersionString="1.0",CFBundlePackageType="APPL",LSMinimumSystemVersion="13.0",
          NSHighResolutionCapable=True,NSPrincipalClass="NSApplication",CFBundleIconFile="Walkthrough")
(contents/"Info.plist").write_bytes(plistlib.dumps(info))
surf=skia.Surface(1024,1024); c=surf.getCanvas();c.clear(skia.ColorTRANSPARENT)
rect(c,64,64,896,896,"#154740",1,194)
for i in range(6):
    off=i*40
    pts=[(115,510+off),(255,475+off),(377,425+off),(507,447+off),(608,393+off),(752,337+off),(907,220+off)]
    path(c,pts,"#B4D6B9",6,.24+i*.05)
path(c,[(182,715),(310,645),(437,677),(571,536),(712,478),(837,341)],"#F5EAD3",26)
circ(c,710,477,32,"#E9AD78");circ(c,710,477,43,"#154740",1,True,6)
iconfolder=build/"walkthrough.iconset";iconfolder.mkdir(exist_ok=True)
pixels=surf.makeImageSnapshot().toarray(colorType=skia.ColorType.kRGBA_8888_ColorType)
icon=Image.fromarray(pixels)
for k in [16,32,128,256,512]:
    for mult in [1,2]:
        suffix="@2x" if mult==2 else ""
        icon.resize((k*mult,k*mult),Image.Resampling.LANCZOS).save(iconfolder/f"icon_{k}x{k}{suffix}.png")
subprocess.run(["iconutil","-c","icns",str(iconfolder),"-o",str(resources/"Walkthrough.icns")],check=True)
subprocess.run(["codesign","--force","--sign","-","--identifier",info['CFBundleIdentifier'],str(bundle)],check=True)
subprocess.run(["codesign","--verify","--deep","--strict",str(bundle)],check=True)
print(bundle,flush=True)
