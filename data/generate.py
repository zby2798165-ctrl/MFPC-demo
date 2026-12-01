from pathlib import Path
import json,numpy as np
def trace(n,rng,phase=0):
    t=np.arange(n);x=.38+.07*np.sin(t/180+phase)+.03*np.sin(t/19)
    for center in range(800,n,900):
        x+=(.7+.3*rng.random())*np.exp(-((t-center)/(45+20*rng.random()))**2)
    x+=rng.normal(0,.015,n)
    return x.astype("float32")
def generate(folder,seed=1403):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(seed)
    np.savez_compressed(folder/"sample.npz",train=trace(3000,rng),development=trace(1800,rng,1),
                        calibration=trace(3600,rng,2),test_stream=trace(4200,rng,3))
    (folder/"manifest.json").write_text(json.dumps({"seed":seed,"unit":"percent CH4 (synthetic)",
        "sample_period_seconds":1,"partition_lengths":{"train":3000,"development":1800,"calibration":3600,"test":4200},
        "partition_rule":"independent generated chronology blocks; no history or target crosses a role",
        "test_labels":"computed only after complete future observations arrive; no separate future label API"},indent=2),encoding="utf-8")
if __name__=="__main__":generate(Path(__file__).resolve().parent)
