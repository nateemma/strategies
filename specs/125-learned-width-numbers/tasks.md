# Tasks

- [x] T001 The three classes, parameters file, and the warning in `_atr_sizer.py`; unit tests
- [x] T002 Hand-set numbers against the existing records (SC-001) **GATE**
- [x] T003 Learned numbers per period and results (SC-002)
- [x] T004 Train from nothing, backtest and dry-run start, per class (SC-003)
- [x] T005 Written steps in the family READMEs; research log, backlog, pages

T004 found that `NNMT_Width` could not train from nothing: its stake scaler needs a stand-in model fitted before the first candle, and only our machine had
one. The training run now goes without the scaler (the learned numbers are identical, checked on f14), and the README has the command that fits it.
