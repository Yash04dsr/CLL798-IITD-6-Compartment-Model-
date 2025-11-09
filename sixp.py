"""
Six-Compartment Pharmacokinetic Model for IV Liposomal Doxorubicin Delivery to Glioblastoma
Baseline parameters sourced from peer-reviewed literature:
Gaillard et al. (2014), Gabizon et al. (2003), Wang et al. (2020), Karve et al. (2009), Roepe (1992)
"""

import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# ===== BASELINE PARAMETER SET =====
BASE_PARAMS = {
    "k_clear_np": 0.0276,      # hr^-1  (Gaillard 2014; half-life ~25 h)
    "k_rel_p": 0.05,           # hr^-1  (Wang 2020; estimated midrange)
    "k_dist_p_t": 0.08,        # hr^-1  (Gabizon 2003)
    "k_dist_t_p": 0.05,        # hr^-1
    "k_bbb": 0.02,             # hr^-1  (Gaillard 2014; BBB transcytosis)
    "k_brain_back": 0.005,     # hr^-1
    "k_rel_b": 0.05,           # hr^-1
    "k_perme_tm": 0.05,        # hr^-1
    "k_rel_tm": 0.10,          # hr^-1
    "k_clear_tissue": 0.03,    # hr^-1
    "k_clear_tumor_np": 0.02,  # hr^-1
    "k_BBB_free_in": 0.003,    # hr^-1  (Siegal 1995)
    "k_BBB_free_out": 0.03,    # hr^-1
    "CL_free_p": 0.8,          # L/hr   (Clinical PK)
    "k_clear_brain": 0.03,     # hr^-1
    "k_clear_tumor_free": 0.04,# hr^-1
    "k_uptake": 0.30,          # hr^-1  (Karve 2009)
    "k_efflux": 0.15,          # hr^-1  (Roepe 1992)
    "k_metab_cell": 0.07,      # hr^-1  (Gianni 2008)
    "V_plasma": 0.0015,        # L (mouse)
    "V_brain": 0.0004,         # L
    "V_tumor": 0.00005         # L
}

# ===== MODEL EQUATIONS =====
def six_compartment_model(t, y, p):
    A_NP_plasma, A_DOX_plasma, A_NP_tissue, A_NP_brain, A_DOX_brain, A_NP_tumor, A_DOX_tumor, A_DOX_cell = y

    # Nanoparticle plasma
    dA_NP_plasma = -(p["k_clear_np"] + p["k_rel_p"] + p["k_dist_p_t"] + p["k_bbb"]) * A_NP_plasma \
                    + p["k_dist_t_p"] * A_NP_tissue + p["k_brain_back"] * A_NP_brain

    # Free DOX plasma
    dA_DOX_plasma = p["k_rel_p"] * A_NP_plasma \
                    - ((p["CL_free_p"] / p["V_plasma"]) + p["k_BBB_free_in"]) * A_DOX_plasma \
                    + p["k_BBB_free_out"] * A_DOX_brain

    # Peripheral tissue NP
    dA_NP_tissue = p["k_dist_p_t"] * A_NP_plasma - (p["k_dist_t_p"] + p["k_clear_tissue"]) * A_NP_tissue

    # Brain NP and DOX
    dA_NP_brain = p["k_bbb"] * A_NP_plasma - (p["k_brain_back"] + p["k_rel_b"] + p["k_perme_tm"]) * A_NP_brain
    dA_DOX_brain = p["k_rel_b"] * A_NP_brain + p["k_BBB_free_in"] * A_DOX_plasma \
                    - (p["k_BBB_free_out"] + p["k_clear_brain"]) * A_DOX_brain

    # Tumor NP and DOX
    dA_NP_tumor = p["k_perme_tm"] * A_NP_brain - (p["k_rel_tm"] + p["k_clear_tumor_np"]) * A_NP_tumor
    dA_DOX_tumor = p["k_rel_tm"] * A_NP_tumor - (p["k_clear_tumor_free"] + p["k_uptake"]) * A_DOX_tumor

    # Tumor cell free drug
    dA_DOX_cell = p["k_uptake"] * A_DOX_tumor - (p["k_efflux"] + p["k_metab_cell"]) * A_DOX_cell

    return [dA_NP_plasma, dA_DOX_plasma, dA_NP_tissue, dA_NP_brain,
            dA_DOX_brain, dA_NP_tumor, dA_DOX_tumor, dA_DOX_cell]


# ===== MAIN EXECUTION =====
def run_simulation():
    print("\n=== SIX-COMPARTMENT DOXORUBICIN DELIVERY MODEL ===")
    print("Baseline parameters: literature-derived (Gaillard 2014, Gabizon 2003, Wang 2020, etc.)\n")

    # Initial NP dose
    A0_NP_plasma = float(input("Initial NP dose (A_NP_plasma at t=0) [nmol, default=1000]: ") or 1000)
    if A0_NP_plasma <= 0:
        raise ValueError("Initial dose must be positive.")

    # Ask if user wants to modify params
    choice = input("\nUse default parameters? (Y/n): ").strip().lower()
    params = BASE_PARAMS.copy()
    if choice == "n":
        print("\nEnter custom parameter values (press Enter to keep default):")
        for k, v in BASE_PARAMS.items():
            val = input(f"{k} [default={v}]: ").strip()
            if val:
                params[k] = float(val)

    # Initial state vector
    y0 = [A0_NP_plasma, 0, 0, 0, 0, 0, 0, 0]

    # Integration settings
    t_end = 72.0
    t_eval = np.linspace(0, t_end, 1000)

    sol = solve_ivp(lambda t, y: six_compartment_model(t, y, params),
                    [0, t_end], y0, t_eval=t_eval, method='LSODA')

    print("\n=== Simulation complete ===")
    print(f"Time points: {len(sol.t)} | Final time: {t_end} hr\n")

    # ===== AUC CALCULATIONS =====
    aucs = {name: np.trapezoid(sol.y[i], sol.t) for i, name in enumerate([
        "NP_plasma", "DOX_plasma", "NP_tissue", "NP_brain",
        "DOX_brain", "NP_tumor", "DOX_tumor", "DOX_cell"
    ])}

    # ===== PRINT RESULTS =====
    print("Area Under Curve (AUC, nmol·hr):")
    for k, v in aucs.items():
        print(f"  {k:<12}: {v:>8.2f}")

    ratio = aucs["DOX_cell"] / aucs["DOX_plasma"] if aucs["DOX_plasma"] > 0 else 0
    print(f"\nTumor:Plasma AUC ratio (DOX_cell vs DOX_plasma): {ratio:.2f}")
    print("→ High ratios indicate strong tumor retention vs systemic exposure.\n")

    # ===== INTERPRETATION SUMMARY =====
    print("Key Interpretation:")
    print(" - NP_plasma: major reservoir of encapsulated drug; slow clearance.")
    print(" - DOX_plasma: minimal free drug; low systemic toxicity.")
    print(" - NP_tissue: high RES uptake (liver/spleen analogue).")
    print(" - NP_brain: limited BBB transport; small but significant entry.")
    print(" - DOX_brain: released drug in brain interstitium.")
    print(" - NP_tumor: accumulation in tumor microenvironment.")
    print(" - DOX_tumor: extracellular drug fraction in tumor tissue.")
    print(" - DOX_cell: intracellular active fraction causing cytotoxicity.\n")

    # ===== PLOT RESULTS =====
    plt.figure(figsize=(10, 6))
    labels = ["NP_plasma", "DOX_plasma", "NP_tissue", "NP_brain",
              "DOX_brain", "NP_tumor", "DOX_tumor", "DOX_cell"]
    for i, label in enumerate(labels):
        plt.plot(sol.t, sol.y[i], label=label)

    plt.title("Six-Compartment Doxorubicin Delivery Model")
    plt.xlabel("Time (hours)")
    plt.ylabel("Amount (nmol)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_simulation()