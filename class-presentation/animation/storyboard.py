from pathlib import Path
from collections import defaultdict
from statistics import mean
import csv
import json
import sys

SOURCE_DIR = Path(__file__).resolve().parent
PAPER_ROOT = Path(sys.argv[1]) if __name__ == "__main__" and len(sys.argv) > 1 else SOURCE_DIR.parents[1]


def beat(at, settle, caption, page, rect, passage):
    return dict(at=at, settle=settle, caption=caption, page=page, rect=rect, passage=passage)


def scene(key, title, subtitle, section, ref, length, beats, speech, group="talk"):
    return dict(key=key, title=title, subtitle=subtitle, section=section, ref=ref, length=length,
                beats=beats, speech=speech, group=group)


scenes = [
    scene("forest", "What can one guess teach us?", "A forest plot, seven possible cover types, one observed reward.",
          "Introduction", "§1   /   p. 1", 28, [
        beat(0,2.6,"The plot’s elevation, slope and soil are visible before the decision.",1,[49,496,300,603],"Introduction · partial feedback"),
        beat(9,12,"The learner chooses one cover type for this plot.",1,[49,496,300,603],"Introduction · partial feedback"),
        beat(18,21,"A wrong guess earns zero. The other six rewards stay hidden.",1,[49,496,300,603],"Introduction · partial feedback")],
          "Imagine guessing the cover type of a forest plot. You can see its terrain and soil. You choose one of seven labels and learn only whether you were right. A wrong guess leaves six possible answers. My paper asks how much a neural network should learn from that single bit of feedback."),
    scene("committee","How the neural committee learns","Fifteen configurations, each with a separate reward network for every action.",
          "Model", "§3.1   /   p. 2",34,[
        beat(0,3.3,"Five hidden widths cross with three learning rates.",2,[50,346,300,430],"§3.1 · reward networks"),
        beat(10,13.5,"The selector samples one member. Its policy chooses an action.",2,[50,431,301,514],"§3.1 · policy, equations 2–4"),
        beat(22,25.5,"Every member trains its network for the chosen action.",2,[50,519,301,594],"§3.1 · selected-action update")],
          "NeuralBandit2 has fifteen configurations, formed by crossing five widths with three learning rates. Each configuration predicts rewards for all seven actions using one-hidden-layer networks. At each round the selector samples one configuration, and its policy chooses an action. Here’s the important detail. Every member learns from that reward, but only its network for the action that was actually played receives the update."),
    scene("weights","One reward, two gradient weights","Recorded synthetic demo, seed 0, round 30. Both methods chose action 4 and received 0.",
          "Reward update","§3.1   /   p. 2",45,[
        beat(0,3,"With 5% uniform exploration, seven of these 140 tickets explore.",2,[51,434,299,510],"§3.1 · action probabilities"),
        beat(12,15.5,"One ticket selects this particular non-greedy action. Its probability is 1/140.",2,[51,456,299,509],"§3.1 · equation 3"),
        beat(25,29,"Matched NB2 uses the reciprocal of that probability. Unweighted fitting uses one.",2,[51,520,299,642],"§3.1 · equation 5 and reward weights")],
          "In one recorded round, both versions chose the same action and got zero. A zero still gives a training signal because the networks predicted some chance of success. Think of the exploration rule as 140 tickets. Seven explore, one for each action. This particular non-greedy choice gets exactly one ticket. The matched baseline therefore multiplies its gradient by 140. My version uses one. I kept the selector and exploration rule fixed. I changed how much influence that observation has on training."),
    scene("design","What makes a fair comparison?","One seed supplies the same underlying world to every method.",
          "Experimental design","§4   /   p. 3",30,[
        beat(0,3,"Methods share contexts and potential outcomes within each task and seed.",3,[50,415,301,499],"§4.1 · shared environments"),
        beat(10,13.2,"Different choices can reveal different feedback in the same world.",3,[50,415,301,499],"§4.1 · what the learner sees"),
        beat(19,22.5,"Four synthetic settings and two streams from one forest dataset make six tasks.",3,[314,160,564,273],"§4.2 · six-task comparison")],
          "I compared five methods on six tasks using twenty seeds per task. The methods faced the same underlying world for each seed. They could still collect different training examples because they made their own choices. Four settings used simulated rewards. The other two came from the same forest dataset, with fixed labels in one stream and rotating labels in the other."),
    scene("reference","The original benchmark, revisited","Stationary CoverType accuracy on the final 100,000 predictions.",
          "Historical result","Table 2   /   p. 5",29,[
        beat(0,2.6,"The 2014 paper reported higher accuracy for the neural committee.",5,[156,126,455,204],"Table 2 · historical accuracy"),
        beat(9,12.2,"Reconstructed NeuralBandit2 accuracy was 12.83 percentage points below the report.",5,[156,126,455,204],"Table 2 · NeuralBandit2"),
        beat(18,21.2,"LinUCB reached 72.06%, close to the reported 72%.",5,[156,126,455,204],"Table 2 · LinUCB")],
          "First I reconstructed the original benchmark. The paper reported 76 percent accuracy for NeuralBandit2 and 72 percent for LinUCB. My neural committee reached about 63 percent, while the linear baseline came back at 72. The original code was unavailable, so the cause of that gap remains open. The next figure comes from a separate, matched experiment."),
    scene("primary","Regret on the primary task","Default-scale synthetic stream with irregular changes. Lower cumulative regret is better.",
          "Direct comparison","Tables 5–6   /   p. 7",50,[
        beat(0,3,"Regret adds up the expected reward forgone at each decision.",7,[119,126,493,182],"Table 5 · primary synthetic task"),
        beat(9,16,"These are the archived mean trajectories over 20 paired seeds.",7,[119,126,493,182],"Table 5 · matched methods"),
        beat(25,29,"Unweighted fitting saved 919.27 regret units, a 22.36% reduction versus matched NB2.",7,[127,272,486,316],"Table 6 · predeclared primary comparison"),
        beat(38,41.5,"All 20 seeds favored unweighted fitting. LinUCB still had the lowest mean regret.",7,[127,272,486,316],"Table 6 · paired evidence")],
          "On the primary synthetic task the reward pattern changed at irregular intervals. Regret is the expected reward we give up relative to the best action at each step. Watch what happens over twenty thousand decisions. The matched neural method ends around 4,111. Unweighted training ends around 3,192. That’s a 22 percent reduction, and all twenty paired seeds favored the change. The linear method still finishes lower, around 2,894. Improving this neural committee and finding the best method are two different comparisons."),
    scene("exception","Who won across the six tasks?","Unweighted fitting beat matched NB2 on all six. The overall winner depended on the task.",
          "Direct comparison","Table 5   /   p. 7",32,[
        beat(0,3.2,"LinUCB led on the four synthetic tasks and on stationary CoverType.",7,[119,127,493,215],"Table 5 · all six tasks"),
        beat(11,14.4,"Changing CoverType rotated the seven labels every 10,000 predictions.",7,[119,127,493,215],"Table 5 · changing CoverType"),
        beat(21,24.4,"Marginal weighting uses the action probability across the whole committee.",7,[119,127,493,215],"Table 5 · marginal weighting")],
          "The unweighted rule beat the matched neural baseline on every task. LinUCB won five overall. When I rotated the forest labels, the best method used inverse weights calculated from the action probability across the whole committee. It made about fourteen hundred fewer mistakes than unweighted training. Even within one dataset, the choice of which probability to use mattered."),
    scene("size","Can three members replace fifteen?","Separate committee-size confirmation on four synthetic tasks.",
          "Committee size","Table 7   /   p. 7",28,[
        beat(0,2.7,"The full unweighted committee uses 79,821 trainable reward weights.",7,[160,415,452,484],"Table 7 · full committee"),
        beat(8,11.5,"Three width-25 members use 11,025 weights, an exact saving of 86.19%.",7,[160,415,452,484],"Table 7 · three-member committee"),
        beat(18,21.3,"Eight of ten seed groups favored the smaller committee. Superiority remained open.",7,[160,416,452,484],"Table 7 · separate size study")],
          "Finally, three members used 86 percent fewer trainable weights. Their regret was lower in eight of ten seed groups, short of my superiority rule. I can defend the parameter saving. For the larger committee, changing the weight of each observed reward improved the matched neural model on all six tasks."),
    scene("scale","Could a smaller learning rate explain it?","Earlier weighting experiment on the irregular stream, 20 fresh seeds.",
          "Professor Q&A","Tables 3–4   /   pp. 5–6",24,[
        beat(0,2.5,"Normalized marginal weighting divides every marginal weight by seven.",5,[140,505,477,591],"Table 3 · scale control"),
        beat(7,10.2,"Normalized and unweighted fits both showed 0.00% extreme saturation at the measured threshold.",6,[50,82,300,219],"Table 4 · saturation diagnostic"),
        beat(15,18.2,"Their regret still differed. Other learning-rate choices remain an open comparison.",5,[140,505,477,591],"Table 3 · irregular regret")],
          "Dividing every marginal weight by seven tested one global learning-rate rescaling. The measured extreme saturation fell to zero, yet unweighted training still achieved lower regret. That tests one scale. It would take separate tuning on fresh development seeds to test the broader learning-rate explanation.","questions"),
    scene("sign","How can 8 of 10 miss the rule?","Full bank minus smaller bank. Each dot averages the four tasks for one seed group.",
          "Professor Q&A","§5.4   /   p. 4",22,[
        beat(0,3,"A positive difference favors the three-member bank.",4,[313,518,564,633],"§5.4 · committee-size confirmation"),
        beat(8,11,"The mean benefit was 142.63 regret units. The paired mean interval was 14.66 to 250.05.",4,[313,518,564,633],"§5.4 · mean effect and interval"),
        beat(15,18,"The two-sided sign test gave p = .1094. The protocol required it to be below .05.",4,[313,518,564,633],"§5.4 · sign test and decision")],
          "The bootstrap interval describes the average size of the paired benefit. The sign test counts how many groups favored each method. Eight wins out of ten gave a two-sided p-value of .1094. My protocol required both criteria. A claim that three members preserve performance would need a separate noninferiority test.","questions")
]

def read_rows(path):
    with path.open(newline="") as stream: return list(csv.DictReader(stream))

def make():
    raw = PAPER_ROOT / "artifacts"
    direct = raw/"extension_v4_analysis"
    rows = read_rows(direct/"per_seed.csv")
    outcomes = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        outcomes[row["environment"]][row["method"]][row["seed"]] = float(row["regret"])
    assert len(rows)==600 and all(len(m)==5 and all(len(v)==20 for v in m.values()) for m in outcomes.values())
    for task, methods in outcomes.items():
        assert all(methods["nb2_original"][s]>v for s,v in methods["unweighted_mse"].items())
        assert min(methods,key=lambda k:mean(methods[k].values()))==("v2_marginal" if task=="covtype_abrupt_extension" else "linucb")
    primary=outcomes["synthetic_irregular_default"]
    means={m:mean(v.values()) for m,v in primary.items()}
    curves=defaultdict(list)
    for r in read_rows(direct/"curve_data.csv"):
        if r["environment"]=="synthetic_irregular_default" and r["method"] in ("linucb","nb2_original","unweighted_mse"):
            curves[r["method"]].append([int(r["round"]),float(r["mean"])])
    for k,vec in curves.items():
        vec.sort()
        assert abs(vec[-1][1]-means[k])<1e-6
        vec.insert(0,[0,0])
    pairs=[primary["nb2_original"][s]-primary["unweighted_mse"][s] for s in sorted(primary["nb2_original"])]
    tests=read_rows(direct/"paired_comparisons.csv")
    test=next(x for x in tests if x["primary"]=="True")
    assert round(float(test["mean_benefit"]),2)==919.27 and round(float(test["percent_benefit"]),2)==22.36
    v5=next(x for x in read_rows(raw/"optimization_v5_confirmation_analysis"/"paired_comparisons.csv") if x["primary"]=="True")
    ten=[float(v) for v in v5["seed_benefits"].split(";")]
    assert len(ten)==10 and sum(v>0 for v in ten)==8
    ddir=SOURCE_DIR/"demo"/"runs"
    examples={}
    for e in json.loads((ddir/"sweep_manifest.json").read_text())["expected"]:
        if e["seed"]==0 and e["algorithm"] in ("matched_nb2","full15_unweighted"):
            tr=read_rows(ddir/e["run_id"]/"trace.csv")
            examples[e["algorithm"]]={str(n):tr[n-1] for n in (30,38)}
    assert [examples[k]["30"]["action"] for k in ("matched_nb2","full15_unweighted")]==["4","4"]
    assert all(examples[k]["30"]["reward"]=="0.0" for k in examples)
    assert [round(1/float(examples[k]["30"]["network_update_propensity"])) for k in ("matched_nb2","full15_unweighted")]==[140,1]
    assert [examples[k]["38"]["action"] for k in ("matched_nb2","full15_unweighted")]==["5","2"]
    changing={m:mean(v.values()) for m,v in outcomes["covtype_abrupt_extension"].items()}
    result=dict(curves=curves,means=means,pairs=pairs,changing=changing,sizeEffects=ten,example=examples)
    (SOURCE_DIR/"evidence.json").write_text(json.dumps(result))
    starts={"talk":0,"questions":0}
    for chapter in scenes:
        chapter["start"]=starts[chapter["group"]]
        starts[chapter["group"]]+=chapter["length"]
    assert starts=={"talk":276,"questions":46}
    (SOURCE_DIR/"story.json").write_text(json.dumps(dict(chapters=scenes),ensure_ascii=False,indent=2))

if __name__=="__main__": make()
