"""INT8 dynamic-quantization accuracy on the full test split (n=9,925).

Same protocol as step27_variant_eval (val-selected threshold, +-50 samples).
Runs fp32 and int8 both on CPU so the only difference is quantization.
Backend here is x86 fbgemm; the Pi uses qnnpack, so numerics can differ slightly.
"""
import json, os, sys, copy
import torch, torch.nn as nn
import step27_variant_eval as S
from exp_quantize import quantize_dynamic
from step2a_model_design import CG_GAT_Model, CNN1D_Model

def main():
    S.DEVICE = torch.device("cpu")
    torch.set_num_threads(4)
    W = {"cg": "output/step2_v4_bs64/cg_seed456/best_model.pth",
         "cnn": "output/paperB_fulltrain/cnn_seed456/best_model.pth"}
    out = {}

    def n_quant(m):
        return sum("quantized" in type(x).__module__ for x in m.modules())

    cnn = CNN1D_Model(in_channels=3, out_channels=2)
    cnn.load_state_dict(torch.load(W["cnn"], map_location="cpu")); cnn.eval()
    out["cnn_modules_converted"] = n_quant(quantize_dynamic(cnn))   # 0 => accuracy unchanged by construction

    base = CG_GAT_Model(in_channels=3, out_channels=2)
    base.load_state_dict(torch.load(W["cg"], map_location="cpu")); base.eval()
    q = quantize_dynamic(copy.deepcopy(base)).eval()
    out["cg_modules_converted"] = n_quant(q)
    print("converted modules cg/cnn:", out["cg_modules_converted"], out["cnn_modules_converted"], flush=True)

    res = {}
    for tag, m in (("int8", q), ("fp32_cpu", base)):
        val = S.collect(m, "hvg", 456, "val", 0, 64, 2)
        tr = S.pick_threshold(val)
        test = S.collect(m, "hvg", 456, "test", 0, 64, 2)
        r = {"tr_from_val": tr}
        for name, t in (("own_tr", tr), ("tr_0.60", 0.60)):
            P, Sx = S.score_at(*test["P"], t), S.score_at(*test["S"], t)
            r[name] = {"P_f1": P["f1"], "S_f1": Sx["f1"], "macro_f1": 0.5 * (P["f1"] + Sx["f1"]),
                       "P_mae": P["mae"], "S_mae": Sx["mae"]}
        res[tag] = r
        print(tag, json.dumps(r), flush=True)
    out["results"] = res
    json.dump(out, open("output/paperB_eval/quant_eval.json", "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
