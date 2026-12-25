"""SP03 follow-up model zoo: the default FlexTransformer is the deployed T1 network, the zoo's
CNN:N1 is SP03's N1, and the analytic counts reproduce the published MAC numbers."""
import torch

from tools.research.sp03_benchmark import build_model
from tools.research.sp03f_models import build, cost, parse


def test_flex_transformer_equals_transformer_baseline():
    torch.manual_seed(0)
    ref = build_model("T1").eval()
    flex = build("T:d=32,h=4,ff=64,L=1", max_len=256).eval()
    flex.load_state_dict(ref.state_dict(), strict=True)
    x = torch.randn(4, 256, 8)
    assert torch.equal(ref(x), flex(x))


def test_cnn_n1_equals_sp03_n1():
    torch.manual_seed(0)
    ref = build_model("N1").eval()
    cnn = build("CNN:N1").eval()
    cnn.load_state_dict(ref.state_dict(), strict=True)
    x = torch.randn(4, 256, 8)
    assert torch.equal(ref(x), cnn(x))


def test_published_costs():
    t1, n1 = cost("T:d=32,h=4,ff=64,L=1"), cost("CNN:N1")
    assert t1["params"] == 9492 and n1["params"] == 8948
    assert round(t1["total_mac"] / 1e6, 2) == 6.36 and round(n1["total_mac"] / 1e6, 2) == 0.88
    assert t1["softmax_exp"] == 4 * 256 * 256


def test_ablations_build_and_run():
    x = torch.randn(2, 256, 8)
    for s in ("T:d=32,h=4,ff=64,L=1,mixer=none", "T:d=32,h=4,ff=64,L=1,mixer=tokmlp",
              "T:d=32,h=4,ff=64,L=1,mixer=local8", "T:d=32,h=4,ff=64,L=1,pe=none",
              "T:d=32,h=4,ff=64,L=1,pe=learned", "T:d=32,h=4,ff=64,L=1,embed=conv7",
              "T:d=32,h=4,ff=64,L=1,embed=stem", "CNN:w=32,48,48", "DCNN:c=32,n=6",
              "CNNATT:N1", "CNNNOATT:N1", "TOKMLP:d=32"):
        assert build(s).eval()(x).shape == (2, 4), s


def test_parse_commas_in_values():
    assert parse("CNN:w=32,48,48")[2] == {"w": "32,48,48"}
    assert parse("T:d=32,h=4,mixer=local8")[2] == {"d": "32", "h": "4", "mixer": "local8"}
