import numpy as np

from excorr_workbench import scale


def test_ip_of_known_points_and_cap():
    assert np.allclose(scale.ip_of([0, 90, 99, 99.9]), [0, 1, 2, 3])
    assert scale.ip_of(100.0) == scale.IP_CAP == scale.ip_of(250.0)            # capped, not infinite
    assert np.isclose(scale.IP_CAP, 4.0)
    assert scale.ip_of(-100.0) < 0                                             # accelerators stay negative
    assert np.isnan(scale.ip_of(np.nan))


def test_ie_of_inverts_ip_of():
    ie = np.array([-300, -35, 0, 42.5, 80, 99.5])
    assert np.allclose(scale.ie_of(scale.ip_of(ie)), ie)


def test_dataset_adds_ip_next_to_ie(dataset):
    cols = list(dataset.df.columns)
    assert cols.index("IP") == cols.index("IE") + 1
    assert np.allclose(dataset.df["IP"], scale.ip_of(dataset.df["IE"]), equal_nan=True)
    meta = dataset.meta()
    assert "IP" in meta["derived"] and meta["scales"]["default"] == "IP"
    assert set(meta["scales"]["explain"]) == {"IP", "IE"}


def test_scale_matches_the_paper_target():
    from excorr_workbench.modeling.paper import data as pdata
    ie = np.array([-4834, -35, 0, 50, 90, 99.99, 100, 120, np.nan])
    assert scale.IE_CAP == pdata.IE_CAP
    assert np.allclose(scale.ip_of(ie), pdata.ip_of(ie), equal_nan=True)
