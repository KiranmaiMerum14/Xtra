"""Render the paper's equations as 300-dpi PNGs (STIX = Times-compatible)."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["mathtext.fontset"] = "stix"
EQS = {
    "eq1": r"$F_k(t)=\sum_{s\leq t}\,h_{ks}\prod_{u<s}(1-h_{ku})(1-h_{du})$",
    "eq2": r"$e_j=E_c[c_j]+E_\tau[\tau_j]+\varphi_a\left(\frac{a_j-60}{10}\right)+\varphi_\Delta\left(\log(1+\Delta_j)\right)$",
    "eq3": r"$g_{jk}=\sigma\left(\mathbf{w}_k^{\top}\mathbf{h}_j+\beta_k\right),\qquad v_{jkt}=\mathbf{u}_{kt}^{\top}\mathbf{h}_j$",
    "eq4": r"$z_{kt}=b_{kt}+f_{kt}(a_L)+\sum_{j}\,g_{jk}\,v_{jkt}$",
    "eq5": r"$\mathcal{L}=-\sum_{i,k}m_{ik}\left[\sum_{t<T_{ik}}\log(1-h_{ikt})+\delta_{ik}\log h_{ik,T_{ik}}\right]$",
}
os.makedirs("figures/eq", exist_ok=True)
for name, tex in EQS.items():
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex, fontsize=10.5)
    fig.savefig(f"figures/eq/{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.02, transparent=False, facecolor="white")
    plt.close(fig)
print("ok")
