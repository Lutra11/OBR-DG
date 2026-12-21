# OBR-DG Source Layout

```text
obr_dg/
├── modules/
│   ├── mcpda.py          # Innovation 1: modality-conditioned pseudo domains
│   ├── ema_teacher.py    # Innovation 2: stable clean-view EMA teacher
│   ├── obrc.py           # Innovation 3: object-background relational consistency
│   └── baselines.py      # comparison methods; not our innovation
└── formal/
    ├── protocol.py       # source-only train/validation/test protocol
    ├── audit.py          # formal-code and leakage audit
    ├── cross_validate.py # independent protocol/data-loader validation
    ├── run_formal.py     # locked seed=100, epochs=100 runner
    ├── official_eval.py  # official YOLOv5 evaluator
    └── smoke_test.py     # forward/backward/NMS verification
```

The official detector calls these modules through
`third_party/ICAFusion/obr_dg_bridge.py`. The bridge contains no duplicate
implementation of MCPDA, EMA teacher logic, or OBRC.
