from pathlib import Path
from fractions import Fraction
import argparse, json, subprocess
import av
import imageio_ffmpeg
import skia
from art import STORY,frame

ROOT=Path(__file__).resolve().parent
FPS=24

def encode(group, output_dir=ROOT):
    output_dir.mkdir(parents=True, exist_ok=True)
    base=output_dir/(group+"-raw.mp4")
    output=output_dir/("NeuralBandit — animated walkthrough.mp4" if group=="talk" else "Professor questions.mp4")
    scenes=[s for s in STORY if s["group"]==group]
    container=av.open(str(base),"w")
    stream=container.add_stream("libx264",rate=FPS)
    stream.width=1440;stream.height=1080; stream.pix_fmt="yuv420p"
    stream.codec_context.time_base=Fraction(1,FPS);stream.time_base=Fraction(1,FPS)
    stream.codec_context.max_b_frames=0
    stream.codec_context.thread_count=4
    stream.options={"crf":"17","preset":"veryfast","tune":"animation","x264-params":"keyint=96:min-keyint=1:scenecut=0"}
    for s in scenes:
        count=0
        wanted=set(range(0,s["length"]*FPS,FPS))
        wanted.add(s["length"]*FPS-1)
        for b in s["beats"]:
            start=round(b["at"]*FPS); end=round((b["settle"]+.25)*FPS)
            wanted.update(range(start,min(end,s["length"]*FPS)))
        previous_hold=None
        for i in sorted(wanted):
            sec=i/FPS
            active=any(b["at"]<=sec<=b["settle"]+.22 for b in s["beats"])
            if active or previous_hold is None:
                img=frame(s,sec)
                pixels=img.toarray(colorType=skia.ColorType.kRGBA_8888_ColorType)
                previous_hold=None if active else pixels
            else:
                pixels=previous_hold
            vf=av.VideoFrame.from_ndarray(pixels,format="rgba")
            vf.pts=s["start"]*FPS+i; vf.time_base=Fraction(1,FPS)
            if i%int(2*FPS)==0 or any(i==round(b["at"]*FPS) for b in s["beats"]):
                vf.pict_type=av.video.frame.PictureType.I
            for packet in stream.encode(vf):container.mux(packet)
            count+=1
        print(s["key"],count,"encoded samples",flush=True)
    for packet in stream.encode():container.mux(packet)
    container.close()
    meta=[";FFMETADATA1","title=Revisiting Reward Learning in Neural Bandit Committees","artist=Abhi Wadhwa","comment=Silent visual companion for live narration"]
    for s in scenes:
        title=s['title'].replace('=','\\=')
        meta.extend(["[CHAPTER]","TIMEBASE=1/1000",f"START={s['start']*1000}",f"END={(s['start']+s['length'])*1000}","title="+title])
    metadata=output_dir/(group+"-chapters.txt");metadata.write_text("\n".join(meta)+"\n")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-hide_banner","-loglevel","error","-y","-i",str(base),"-f","ffmetadata","-i",str(metadata),"-map","0:v:0","-map_metadata","1","-map_chapters","1","-c","copy","-movflags","+faststart",str(output)],check=True)
    verify=av.open(str(output))
    observed=verify.duration/av.time_base
    expected=sum(s['length'] for s in scenes)
    assert abs(observed-expected)<.09,(observed,expected)
    assert len(verify.chapters())==len(scenes)
    assert verify.streams.video[0].width==1440 and verify.streams.video[0].height==1080
    print(output.name,observed,"seconds",len(verify.chapters()),"chapters",output.stat().st_size,flush=True)
    verify.close()
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("group",choices=("talk","questions"))
    parser.add_argument("--output-dir",type=Path,default=ROOT)
    args=parser.parse_args()
    encode(args.group,args.output_dir)
