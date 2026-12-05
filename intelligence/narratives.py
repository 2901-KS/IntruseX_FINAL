STAGE_NAMES={0:"NF (Normal)",1:"RA (Route Attraction)",2:"SS (Stealth Suppression)",3:"IB (Intermittent Blackhole)",4:"DB (Dominant Blackhole)"}
def make_narrative(stage,next_stage,confidence,risk,risk_level,top_features,duration=None):
    feats=", ".join(f"{x['feature']} ({x['magnitude']:.3f})" for x in top_features[:4]) or "no dominant feature"
    d=f" Estimated remaining duration={duration:.1f} seconds." if duration is not None else ""
    return f"Detected {STAGE_NAMES[int(stage)]}; predicted next regime={STAGE_NAMES.get(int(next_stage),'unknown')}; confidence={confidence:.1%}; risk={risk:.1f} ({risk_level}). Dominant behavioural evidence: {feats}.{d}"
