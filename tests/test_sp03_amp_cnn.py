"""SP03 amplitude-aware CNN (N1amp, the 2x2 control C2): same backbone and initialization as N1,
equal to N1 at initialization for every amplitude input, and the same network as the zoo's
CNN:N1,amp=8 used by the follow-up harness."""
import torch

from tools.research.sp03_benchmark import build_model
from tools.research.sp03f_models import build, cost


def test_n1amp_equals_n1_at_init():
    torch.manual_seed(42)
    n1 = build_model("N1").eval()
    torch.manual_seed(42)
    c2 = build_model("N1amp").eval()
    sd1, sd2 = n1.state_dict(), c2.state_dict()
    for k, v in sd1.items():
        if k == "head.weight":
            assert torch.equal(sd2[k][:, :32], v) and not sd2[k][:, 32:].any()
        else:
            assert torch.equal(sd2[k], v), k
    x = torch.randn(4, 256, 8)
    assert torch.equal(n1(x), c2(x, 5 * torch.randn(4, 8)))


def test_n1amp_equals_zoo_cnn_amp():
    torch.manual_seed(0)
    ref = build_model("N1amp").eval()
    zoo = build("CNN:N1,amp=8").eval()
    zoo.load_state_dict(ref.state_dict(), strict=True)
    with torch.no_grad():
        ref.head.weight[:, 32:].normal_()
        zoo.head.weight[:, 32:].copy_(ref.head.weight[:, 32:])
    x, a = torch.randn(4, 256, 8), torch.randn(4, 8)
    assert torch.equal(ref(x, a), zoo(x, a))


def test_costs():
    c1, c2 = cost("CNN:N1"), cost("CNN:N1,amp=8")
    t1, t2 = cost("T:d=32,h=4,ff=64,L=1"), cost("T:d=32,h=4,ff=64,L=1,amp=8")
    assert (c1["params"], c2["params"], t1["params"], t2["params"]) == (8948, 8980, 9492, 9620)
    assert c2["total_mac"] - c1["total_mac"] == 32 and t2["total_mac"] - t1["total_mac"] == 128
