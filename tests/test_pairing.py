import numpy as np
import pandas as pd
from brace.replay.pairing import same_draws


def test_pairing_allows_an_adjacent_float_only():
    ref = pd.DataFrame(dict(asset=["A", "B"], T=[180, 360], q_frac=np.array([.001, .002], np.float32)))
    actual = ref.copy()
    actual["q_frac"] = np.nextafter(actual.q_frac.to_numpy(), np.float32(0))
    assert same_draws(actual, ref)
    assert not same_draws(actual.iloc[::-1].reset_index(drop=True), ref)
    actual["q_frac"] = np.nextafter(actual.q_frac.to_numpy(), np.float32(0))
    assert not same_draws(actual, ref)
