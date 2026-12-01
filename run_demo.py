from pathlib import Path
import sys,json,argparse,time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from data.generate import generate
from src.core import *
def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,default=ROOT/"outputs");args=p.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True);cfg=json.loads((ROOT/"config.json").read_text())
    torch.set_num_threads(cfg["threads"]);torch.manual_seed(cfg["seed"])
    if not (ROOT/"data/sample.npz").exists():generate(ROOT/"data")
    data=np.load(ROOT/"data/sample.npz",allow_pickle=False);start=time.perf_counter()
    model,loss=train_forecaster(data["train"],cfg);cal=calibration_centers(model,data["calibration"],cfg)
    before={k:v.clone() for k,v in model.state_dict().items()};cache=None;results={}
    for kind,delay,name in [("ECI",0,"eci_6_lanes"),("OGD",0,"ogd_6_lanes"),("ECI",cfg["additional_delay"],"eci_8_lanes")]:
        outputs,alarms,state,cache=replay(model,data["test_stream"],cal,cfg,delay,kind,cache)
        metrics=evaluate(data["test_stream"],outputs,alarms,cfg)
        metrics.update(lanes=state.D,updates=len(state.updates),expired=len(state.expired),
                       unresolved_at_stream_end=len(state.pending),feedback_identity_error=state.identity_error(),
                       early_updates=sum(r["arrival"]<r["due"] for r in state.updates))
        results[name]=metrics
        (out/(name+"_predictions.json")).write_text(json.dumps(outputs,indent=2),encoding="utf-8")
        (out/(name+"_feedback.json")).write_text(json.dumps({"updates":state.updates,"expired":state.expired,
                                                           "pending":state.pending,"alarms":alarms},indent=2),encoding="utf-8")
    summary={"status":"synthetic smoke test","paper_experiment_result":False,"model":"trained small Gaussian AR, not Sundial",
             "train_steps":len(loss),"frozen_during_replay":all(torch.equal(v,before[k]) for k,v in model.state_dict().items()),
             "results":results,"timing_note":"all rules replay one shared measured generation-delivery trace; cache compute is separate and not a system latency comparison",
             "elapsed_seconds":time.perf_counter()-start}
    (out/"metrics.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    (out/"training.json").write_text(json.dumps({"nll":loss},indent=2),encoding="utf-8")
    torch.save(model.state_dict(),out/"trained_demo.pt")
    print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
