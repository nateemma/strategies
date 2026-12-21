# pragma pylint: disable=C0103, C0114, C0115, C0116, C0301
# type: ignore
"""089 exit-decision bounds (research/exit_bound/preregistration.json): one-switch exit variants of an MX class.
Backtests only; each switch replaces exactly one exit decision with 'keep holding'.

  XV_TP_OFF    take_profit never fires (the trade leaves through ROI, unclogs, max hold or stops)
  XV_TIME_OFF  unclog_12h / unclog_1d suppressed; max_hold (cexit_max_days) still fires
  XV_HOLD_ALL  every trade keeps the grace backstop after the grace window (082's crash hold for all trades)
"""
import dataclasses


class ExitVariantMixin:
    XV_TP_OFF = False
    XV_TIME_OFF = False
    XV_HOLD_ALL = False
    MODEL_KEY_IGNORED = ("XV_TP_OFF", "XV_TIME_OFF", "XV_HOLD_ALL")
    MODEL_KEY_METHODS_IGNORED = ("_exit_params", "custom_exit", "_ch_sel")

    def _xv_bt(self) -> bool:
        return self.dp.runmode.value == "backtest"

    def _exit_params(self, trade=None):
        p = super()._exit_params(trade)
        if self.XV_TP_OFF and not isinstance(self, type) and self._xv_bt():
            return dataclasses.replace(p, take_profit=1e9)
        return p

    def custom_exit(self, pair, trade, current_time, current_rate, current_profit, **kwargs):
        r = super().custom_exit(pair, trade, current_time, current_rate, current_profit, **kwargs)
        if self.XV_TIME_OFF and r in ("unclog_12h", "unclog_1d") and self._xv_bt():
            age_h = (current_time - self.trade_clock_start(trade)).total_seconds() / 3600.0
            return "max_hold" if age_h >= float(self.cexit_max_days.value) * 24.0 else None
        return r

    def _ch_sel(self, pair, opened) -> bool:
        if self.XV_HOLD_ALL and self._xv_bt():
            return True
        return super()._ch_sel(pair, opened)
