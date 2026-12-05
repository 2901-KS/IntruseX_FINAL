# Leakage Audit

Primary attack/stage model input is exactly the canonical ten features:
`NFD, DSPI, FTER, SRLD, IDTI, MSB, MLTD, FSMI, CFDI, CDDI`.

Forbidden as model inputs: `network_attack`, `stage`, `network_stage`, `stage_from`, `window_majority_stage`, `share_S0`–`share_S4`, `attack_label`, `node_role`, `r_mal`, and all other metadata. The scaler is fit only on episodes 0–3; episode 4 is validation and episode 5 is test. Window histories are episode-bounded. MBD uses prior observations only. The dataset has one run, so no cross-run claim is made.
