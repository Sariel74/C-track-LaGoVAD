"""Frozen C-track and two local alternatives evaluated with a fixed policy."""
import numpy as np
from scipy.special import expit

from competition_metrics import decoder, frame_index
from extract_scores import STREAMS
from fit_compare import PROTOCOLS, curve

MODELS=("frozen","dual_branch","three_branch")


def scores(matrix, centers, frames, lock, model):
    index=frame_index(centers,frames)
    result=[]
    for sample in matrix:
        streams=dict(zip(STREAMS,sample.T.astype(np.float64),strict=True))
        if model=="frozen":
            result.append(curve(dict(signals=streams,index=index),lock["score_source"],lock["adapters"]))
            continue
        # Parameters below specify the feature inputs of the alternatives. Fit their
        # calibration on development only and keep all frozen network weights fixed.
        terms=[streams["siglip2"],streams["anomaly_prior"],streams["lagovad"]]
        if model=="three_branch":
            terms.append(streams["xclip"])
        params=lock["phase5"][model]["adapter"]
        raw=(np.column_stack(terms)-params["mean"])/params["scale"]
        result.append(expit(raw @ params["weight"]+params["intercept"])[index])
    return np.mean(result,axis=0)


def predict(values, policy):
    return decoder(values,policy["threshold"],*PROTOCOLS[policy["decoder"]])
