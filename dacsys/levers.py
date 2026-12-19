"""Reference plant B0, the design options (levers) and all plant parameters.

This is the only place where the configuration is set.
A Case is B0 with the options of one group of runs changed.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

# ------------------------------------------------------------------ levers
DRYING = ("none", "cond", "cond_silica", "freeze")        # dryer options
COLD = ("ambient", "gax", "vcr", "lng")                   # cold sources
REGEN = {"vac100": (373.15, 0.01, "vacuum"),              # B0: vacuum 0.01 bar at 100 C
         "sweep200": (473.15, 1.0, "sweep")}              # sensitivity: CO2 sweep 1 bar at 200 C

# design adsorption temperatures tried for each cold source [K]; the plant adsorbs at
# min(design, ambient - 1 K), so cold hours need no chilling. GAX is limited to an evaporator
# at >= -38 C (Yamin et al. decision range) -> air at >= ~240 K with a 5 K approach.
T_ADS = {"ambient": (None,),
         "gax": (241.0, 245.0, 250.0, 255.0, 260.0, 270.0, 280.0),
         "vcr": (225.0, 230.0, 235.0, 241.0, 245.0, 250.0, 255.0, 260.0, 270.0, 280.0),
         "lng": (195.0, 205.0, 215.0, 225.0, 235.0, 245.0, 255.0)}

# drying x cold combinations that do not exist physically (no refrigeration -> no condensing
# coil, no freeze-out); reported as "n/a", never computed
NOT_APPLICABLE = {("ambient", "cond"), ("ambient", "freeze")}


@dataclass(frozen=True)
class Prm:
    """Plant parameters. (a) = assumption, varied in the Monte Carlo."""
    # ---- air side
    x_co2_ppm: float = 420.0
    eta_cap: float = 0.85             # CO2 capture fraction in the contactor (a)
    T_coil1: float = 3.0              # C air outlet of the condensing coil (above 0 C: no frost)
    # C after silica / guard bed: twin-tower desiccant dryers are rated at a -40 C pressure dew point (US DOE, Improving
    # Compressed Air System Performance, 3rd ed., p. 48); silica-type gel reaches -40 C (Vityuk 2020, BASF)
    dewpoint_dry: float = -40.0
    dT_warm: float = 5.0              # K warm-end approach, recuperator (a)
    dT_cold: float = 3.0              # K cold-end approach, recuperator (a)
    # K air outlet - refrigerant approach in coils. Low-temperature air coolers are selected at an inlet-air to
    # saturation TD below 15 F / 8.3 K (ASHRAE Handbook Refrigeration 2018, ch. 14) or 10 F / 5.6 K (Heatcraft
    # H-ENGM0408); with a 3 K recuperator approach the coil-2 TD is 5 + 3 = 8 K. Coil LMTD 1.5 dT_evap = 7.5 K is the
    # LMTD of a 6 K air temperature drop at this approach (6.4-8.3 K for 3-8 K drops)
    dT_evap: float = 5.0
    # sensitivity: one chiller for both coils at the coil-2 evaporator temperature instead of one per coil
    cop_single: bool = False
    U_air: float = 0.035              # kW/m2K air-air recuperator (Kim et al. ESI Table S5)
    U_coil: float = 0.05              # kW/m2K air coils and LNG-air exchangers (Kim et al. ESI Table S6: 44.5-95.8 W/m2K)
    reg_area_factor: float = 1.3      # area of the reversing regenerators relative to a recuperator of the same duty
    # silica-gel towers: 0.10 kg/kg cycled, half the dynamic capacity of heat-reactivated dryers on saturated air
    # ("often up to 20 weight percentage", Vityuk 2020); heated towers switch on time or dew point with cycles of hours:
    # 4 h cycle. The bed then holds 660 kg gel per kg/s air; 250 Pa (dP_silica) is the Ergun drop of 3 mm beads,
    # bed voidage 0.4, at 0.25 m/s through a 0.29 m bed
    sil_dq: float = 0.10
    sil_cycles: float = 0.25
    # pressure drops [Pa]. Contactor: identical for physisorption and amine; 300 Pa gives an
    # amine fan energy (~0.8 GJ/t) consistent with the electricity in the Wenzel data (a)
    dP_contactor: float = 300.0
    dP_coil: float = 100.0            # per coil, dP_coil_model = "fixed" (a)
    # coil pressure drop from the coil size (base): finned-tube coils sized with the Briggs-Young heat
    # transfer and Robinson-Briggs friction correlations (Kraus et al. 2001) give a pressure drop per unit of installed
    # UA that hardly depends on the duty or LMTD (Reynolds analogy at fixed geometry and face velocity): 69-75 Pa per
    # kW/K per kg/s air for the condensing coil (10 fins/in, 2.5 m/s) and 73-76 for the frosting coil (4 fins/in,
    # 1 mm fins, 2.0 m/s) in the headline designs (sensitivity/heat_exchanger_design.py). The coil is sized for the peak hour of the design.
    dP_coil_model: str = "ua"
    dP_coil1_ua: float = 71.0         # Pa per (kW/K per kg/s air), coil-1
    dP_coil2_ua: float = 75.0         # Pa per (kW/K per kg/s air), coil-2 and LNG-air exchanger
    dP_silica: float = 250.0          # Ergun, see sil_dq
    dP_recup: float = 150.0           # per pass, two passes (supply + exhaust) (a)
    dP_regen: float = 300.0           # reversing regenerator, per pass, two passes (a)
    # frost management : standby share of the frosting coil area (base 1 = a second coil set defrosts
    # while the first runs, as in ambient-air vaporisers), multiplier on the pressure drop of frosting coils and
    # regenerators (time average; sensitivity), and share of the hours with frost lost to defrost (sensitivity)
    coil2_spare: float = 1.0
    # pressure-drop multiplier: time average over a frost cycle that ends at half-filled fin gaps (computed in heat_exchanger_design);
    # defrost is started on the rise of the coil pressure drop (ORNL/TM-2018/1007, after Stoecker 1998)
    frost_dp_factor: float = 1.5
    defrost_down: float = 0.0
    # frosting coil area margin: 1 / (1 - 0.23); measured capacity loss of low-temperature coils at defrost 8-26 %
    # (Aljuwayhel 2006, PhD thesis, Univ. Wisconsin, Table 4-5), about 15 % at constant air flow (da Silva et al. 2011)
    coil2_ua_margin: float = 1.3
    # defrost heat per kg of frost: ice warmed to 0 C, melted, and the coil metal warmed to T_defrost (and cooled back
    # by the refrigeration), all divided by (1 - defrost_loss):
    #   metal: frost_metal_kg_m2 c_metal (T_defrost - T_ads) / frost_cap_kg_m2. Metal 2.0 kg Al (1.8 kJ/K) per m2 of
    #     air-side area for the 4 fins/in coil of heat_exchanger_design (0.4 mm Al fins, 1 in tubes; 1.5-1.8 kJ/K m2 with Al or
    #     stainless tubes); an industrial steel-tube / Al-fin coil of 3 fins/in has 4.2 kg/m2, about 2 kJ/K m2
    #     (Hoffenbecker 2004, MS thesis, Univ. Wisconsin, Table 4-1)
    #   frost_cap_kg_m2 = rho_frost x 0.5 x gap / 2: frost on both fin faces fills half the 5.95 mm gap, rho_frost
    #     150 kg/m3 as used for industrial freezer coils (Hoffenbecker et al., Int. J. Refrig. 28 (2005) 605); frost
    #     density falls with the surface temperature (Hayashi et al. 1977), 75 kg/m3 as sensitivity (frost_management)
    #   T_defrost: the coil is warmed just above melting (5 C; termination set points are plant specific)
    #   defrost_loss: heat lost to the air; 4-5 % in field data of a coil defrosted until all frost had melted
    #     (Aljuwayhel 2006, Table 8-4: efficiency 0.57-0.69, coil metal 26-39 %), 24 % in the model of Hoffenbecker et
    #     al. 2005 (sensitivity). The resulting defrost efficiency (melting / heat input) is 0.29-0.52 at T_ads 200-250 K, within the
    #     0.15-0.69 reported for hot-gas, electric and reverse-cycle defrost (ORNL/TM-2018/1007; Aljuwayhel 2006)
    frost_metal_kg_m2: float = 2.0
    frost_cap_kg_m2: float = 0.22
    T_defrost: float = 278.15
    defrost_loss: float = 0.05
    # False only to reproduce Kim et al. 2025, who freeze the water out in the LNG exchanger without a defrost cost
    defrost_heat: bool = True
    # reversing regenerators (freeze-out): the feed leaves at ice saturation dT_freeze below T_ads; the exhaust returns
    # dT_freeze colder than the feed at the same pressure, so it cannot sublime all the ice (plant.regen_retention,
    # about 0.24 at 3 K). Air separation plants keep the cold-end difference at 0.5-2 K with an unbalance (reheat)
    # stream so that the exchangers clean themselves (US 4,416,677; EP 0046366); without it the waste is a few degrees
    # colder, the exchanger plugs and is derimed periodically (EIGA Doc 147/22, sections 8 and 9.4). Here no unbalance
    # stream: dT_freeze = the recuperator cold-end approach, 2-5 K in the Monte Carlo. The retained ice is removed by
    # thermal derime (as the coil defrost; the plate-fin metal per kg of frost, 0.45 / 0.05 kg/m2, is close to the
    # coil's 2.0 / 0.22), with one standby regenerator per switching pair (regen_spare 0.5).
    # regen_retained: None = computed per hour; a number overrides it (sensitivity)
    dT_freeze: float = 3.0
    regen_retained: float | None = None
    regen_spare: float = 0.5
    # LNG: coil-1 must stay above 0 C (no frost), so it is cooled by a brine loop at the coil-1 temperature of the
    # chillers (LMTD 1.5 dT_evap); the brine is cooled by LNG in a liquid exchanger (LMTD lmtd_brine: natural gas
    # leaving coil-2 at about 200 K warmed to 10 K below the brine at about 272 K: (72 - 10) / ln 7.2 = 31.5 K)
    lmtd_brine: float = 30.0
    # coil-2 and the contactor cooling medium on an intermediate-fluid loop cooled by LNG (plant.coil_lmtd); False = LNG
    # directly in coil-2, as assumed by Kim et al. (reproduction only)
    lng_loop: bool = True
    eta_fan: float = 0.65
    # ---- sorbent handling
    regen: str = "vac100"
    # desorption temperatures [K] tried with regen = "vac100" (the same range for
    # real MOFs and model adsorbents); T_des fixes one value
    T_des_opt: tuple = (373.15, 423.15)
    T_des: float | None = None
    # desorption pressures [bar] tried by the optimiser with regen = "vac100" (the vacuum pump cost makes deep vacuum
    # expensive); p_des fixes one pressure instead (used internally for the chosen design)
    p_des_opt: tuple = (0.01, 0.03, 0.1, 0.2)
    p_des: float | None = None
    eta_vac: float = 0.5              # vacuum pump isothermal efficiency (a)
    purity_model: str = "tvsa"        # "tvsa": 5-step TVSA + IAST (tvsa.py); "henry": Henry selectivity + rinse
    purity_min: float = 0.95          # CO2 product purity required (dry basis)
    water_front_factor: float = 1.0   # wet-zone length / ideal shock-front length (PrISMa SI 9: up to ~3) (a)
    wrc_pore_scaling: bool = True     # scale the WRC penalty with pore filling (our assumption); False = PrISMa WRC as is
    # heat capacity of the contactor structure per kg sorbent, added to the sorbent's cp. None (base): the tube metal of
    # the multi-tubular column, which is heated and cooled with the bed every cycle (PrISMa omit it in their eq. S8):
    # 4 (d + t) t / d^2 rho_m c_m / rho_s per kg sorbent, tube inside diameter d = 4 / a_hx = 25 mm and wall t = 2.1 mm
    # (PrISMa SI, parameter list of Fig. S74), carbon steel 7850 kg/m3, 0.45 kJ/kg K (434-487 J/kg K at 300-400 K, AISI 1010; Incropera et
    # al. 2011, Table A.1), rho_s the adsorbent per contactor volume: 1.9 kJ/kg K per kg 13X. A number overrides it
    # (0.3: light monolith structure, sensitivity)
    cp_contactor: float | None = None
    tube_wall: float = 2.1e-3         # m (BWG 14; 1.24 mm = BWG 18 as sensitivity)
    rho_tube: float = 7850.0
    cp_tube: float = 0.45
    # heat-transfer-limited cycle time (PrISMa SI eq. S8; U and tube size from the parameter list of their Fig. S74)
    U_hx: float = 0.04                # kW/m2K heating/cooling medium to bed
    a_hx: float = 160.0               # m2/m3 bed (tubes 25 mm inside diameter: 4/d)
    eps_pellet: float = 0.35          # kinetics = "none" only (PrISMa); with "ldf" the macropore void eps_macro is used
    eps_bed: float = 0.37             # bed void fraction of the packed tubes (PrISMa)
    # minimum approaches by temperature level: about 5 K below ambient, 10 K near ambient, up to 30 K at high
    # temperature (Seider et al. 2017, heuristic 26; Turton: 10 K fluids, 5 K refrigerants, via Jensen and Skogestad 2008)
    dT_hex_heat: float = 20.0         # K heating medium (thermal oil, 120-170 C) above T_des
    dT_hex_cool: float = 5.0          # K cooling medium below T_ads
    max_cycles_per_h: float = 4.0     # cap: adsorption front / valve timing (a)
    # mass transfer in the adsorption step : "none" = equilibrium step as long as heating + cooling;
    # "ldf" = LDF film + pore diffusion, Anzelius fixed-bed step, contactor pressure drop (kinetics.py)
    kinetics: str = "ldf"
    # contactor: "beads" (base) = packed multi-tubular column, pellets in tubes of 25 mm inside diameter
    # (PrISMa, Charalambous et al. 2024, SI section 3.2 and parameter list of Fig. S74); "monolith"
    # (sensitivity) = 100 cpsi monolith of Stampi-Bombelli and Mazzotti (IECR 2024): cell pitch 2.5 mm, walls 0.25-1.8 mm
    # (0.3 and 1.8 mm in their results), walls of the same macroporous adsorbent as the beads, in the same tubes
    contactor: str = "beads"
    mono_pitch: float = 2.5e-3        # m, cell pitch (channel + wall), about 100 cpsi
    mono_wall: float = 0.3e-3         # m, wall thickness (1.8e-3 as sensitivity)
    d_pellet: float = 2.0e-3          # m, adsorbent beads (commercial 13X: 1.6-2.5 mm; Hu et al. 2014: R = 0.98 mm)
    # macropore transport of the adsorbent (beads or monolith wall), measured on commercial 13X beads by mercury
    # porosimetry (Hu et al., Adsorption 2014, Table 1: R = 0.98 mm, r_pore 0.294 um, void 0.269, tortuosity 2.61;
    # ZLC and volumetric uptake give 2.45-2.89)
    eps_macro: float = 0.27           # macropore void fraction (kinetics = "ldf")
    tau_pellet: float = 2.6           # macropore tortuosity
    d_pore: float = 0.59e-6           # m, mean macropore diameter (Knudsen diffusion)
    De_factor: float = 1.0            # multiplies the effective pore diffusivity (a)
    # transfer units of the adsorption step: None = shortest step for the least inventory; a value fixes N (longer
    # step, higher loading, less regeneration heat per CO2); ldf_N_opt = values the plant chooses from per case
    ldf_N: float | None = None
    # axial dispersion in the packed bed (sensitivity): added to the LDF resistance as in Ruthven (1984),
    # 1/k' = 1/k + (eps_p + K)(1 - eps)/eps D_L / v^2, with D_L = 0.7 D_m + 0.5 v d_p and v the interstitial velocity
    axial_disp: bool = False
    ldf_N_opt: tuple = (None, 5.0)   # with 2 mm beads N = 10 or 20 was never chosen at the 21 sites
    h_ads_silica: float = 2800.0      # kJ/kg water
    # regeneration heat / adsorption heat: heated-blower dryers need 2.0-3.0 kW per 100 cfm at full load including the
    # pressure drop (US DOE sourcebook, p. 48); at the rating point (100 psig, 100 F, saturated: 1.07 kg/h water per
    # 100 cfm) and about 0.5 kW for the pressure drop, the heater and blower use 6.7 MJ/kg water = 2.4 x 2.8 MJ/kg.
    # Heat recovery (closed loop) as sensitivity
    silica_regen_factor: float = 2.4
    silica_regen: str = "ptc"         # "ptc": regeneration heat from the solar field; "hp": electric heat pump
    silica_hp_cop: float = 3.0        # heating COP of the regeneration heat pump (silica_regen = "hp") (a)
    # industrial heat pumps: 400 EUR per kW heat output, installed (industry average, Marina et al. 2021), in USD 2023:
    # x 1.183 USD/EUR (2021) x CEPCI 797.9/708.8 = 533 $/kW heat; used for the chiller heat pumps (per kW of heat
    # rejected, i.e. cold + compressor work) and for the silica-gel regeneration heat pump
    c_hp_heat: float = 400.0 * 1.183 * 797.9 / 708.8
    water_recovery_silica: float = 0.9
    # lower bound of the sublimation heat not recovered by the regenerators; the unrecovered share is the computed ice
    # retained (plant.regen_retention), so 0 in the base (0.4 in frost_management)
    freeze_loss: float = 0.0
    cycle_factor: float = 1.0         # multiplies sorbent cycles per hour, kinetics = "none" only (kinetics proxy)
    sorbent_cost_factor: float = 1.0  # multiplies the sorbent price (a)
    # ---- cold machines
    gax_derate: float = 0.85          # realism factor on the ideal-pinch GAX COP map (a)
    gax_T_gen_max: float = 220.0      # C; 160 = strictly inside the validated range (sensitivity)
    gax_pump_frac: float = 0.005      # solution pump power / generator heat
    fan_rej_frac: float = 0.02        # dry-cooler fan power / heat rejected
    # ---- solar field, storage, PV
    ptc_eta_opt: float = 0.75
    ptc_loss: float = 0.20e-3         # kW/m2K at the oil temperature
    T_htf: float = 230.0              # C oil (as in Yamin et al.)
    storage_loss_h: float = 0.01 / 24.0   # about 1 %/day (well-insulated two-tank storage: ~1 K/day, Prieto et al. 2016)
    eta_batt: float = 0.85            # round-trip efficiency, applied on charging (Cole & Frazier 2019)
    # "offgrid": PTC + tank + PV + battery, runs only when stored energy allows (B0).
    # "grid": always-on grid electricity + gas heat at fixed prices (Kim et al. basis)
    energy_mode: str = "offgrid"
    dispatch_prune: bool = True       # skip designs whose LCOC lower bound exceeds the best found (exact)
    c_elec_grid: float = 30.0         # $/MWh (Kim et al. Table S10)
    c_heat_grid: float = 3.5          # $/GJ natural gas (Kim et al. Table S10)
    eta_thrm: float = 0.85            # heat delivered per fuel energy (Kim et al.)
    # ---- economics (USD 2023: CEPCI 2023 for the equipment; IRENA 2024 costs for PV and batteries)
    discount: float = 0.08
    lifetime: int = 25
    om_proc: float = 0.03
    om_energy: float = 0.02
    c_ptc: float = 250.0              # $/m2 aperture (a)
    c_tank: float = 25.0              # $/kWh_th (a)
    # utility PV and battery storage, total installed cost 2024 (IRENA, Renewable Power Generation Costs in 2024,
    # 2025): 691 $/kW (global weighted average) and 192 $/kWh (a)
    c_pv: float = 691.0
    c_batt: float = 192.0
    # component lives shorter than the plant life are annualised with their own CRF (replaced at the end of each life):
    # Li-ion battery 15 years (Cole & Frazier 2019, NREL). Adsorbent 10 years: the 13X layer of air pre-purification
    # adsorbers of air separation plants lasts 8-10 years (vendor data); PrISMa replace MOFs every 5 years
    # (Charalambous et al. 2024, SI); Kim et al. 2025 assume no degradation (13X and CALF-20 unchanged over ten
    # cycles). 2, 5 and 25 years in component_life, 5-25 years in the Monte Carlo
    life_batt: float = 15.0
    life_sorbent: float = 10.0
    # absorption chillers: installed 1 800 $/ton for a 1 320-ton single-stage unit, COP 0.79 (US DOE 2017, Table 3), i.e.
    # 512 $/kW cold = 226 $ per kW of heat rejected (1 + 1/COP), x CEPCI 797.9/567.5 = 317 $/kW rejected; applied per
    # kW of heat rejected by the GAX chiller, so that the cost per kW of cold rises as the COP falls at low temperature
    c_abs_rej: float = 1800.0 / 3.517 / (1.0 + 1.0 / 0.79) * 797.9 / 567.5
    # dry coolers: 49-107 EUR/kW equipment (IEA SHC Task 48, 2014), mid 78 EUR/kW x 1.329 USD/EUR x CEPCI 797.9/576.1
    # = 144 $/kW, x installation 1.20 recommended for dry cooling (8 % materials + 12 % labour; EPRI and NETL, in
    # Weiland et al. 2019) = 173 $/kW rejected
    c_rej: float = 78.0 * 1.329 * 797.9 / 576.1 * 1.20
    # recuperator / coils / LNG exchangers (air side, finned). "netl" (base): vendor-quote correlation of large direct dry
    # air coolers, C = 32.88 UA^0.75 (2017 $, UA 8.6e5-7.5e7 W/K, -25/+28 %; Weiland et al. 2019, Eq. 13), applied per
    # unit of netl_ua_unit (W/K) and installed x 1.20; the cost is per UA, so it does not depend on the heat transfer
    # coefficient. Exchangers in contact with LNG, and recuperators below 227 K, are in aluminium or stainless steel:
    # x f_mat_cryo. "unit": purchase-cost correlation used by Yamin et al. (2024), Z = 130 (A/0.093)^0.78
    # CEPCI/CEPCI_2005 per unit of hx_unit_area x installation factor hx_install (sensitivity). c_hx_area: a fixed
    # installed cost per m2 overrides both (sensitivity runs, Kim et al. basis, packed-bed regenerators).
    c_hx_area: float | None = None    # $/m2
    netl_ua_unit: float = (8.6e5 * 7.5e7) ** 0.5   # W/K per unit: geometric mean of the vendor-quote range
    # bare erected -> total plant cost as in the NETL DAC cost tables (DOE/NETL-2024/4526, Exhibits C-1, C-5, ...):
    # engineering, construction management, home office and fees 20 % of the bare erected cost, project contingency
    # 15 % of that sum for conventional equipment (20 % for some accounts): 1.2 x 1.15 = 1.38, applied in
    # plant.process_capex to the bare erected items. Process contingencies on new technology are not added (the NETL
    # DAC system account, with them, has TPC / BEC = 1.47)
    f_tpc: float = 1.2 * 1.15
    netl_install: float = 1.20        # installed / equipment cost, dry coolers (Weiland et al. 2019): +8 % materials,
    netl_labour: float = 0.12         # +12 % labour
    f_hx: float = 1.0                 # multiplier on the NETL correlation (Monte Carlo: 0.75-1.28)
    # material factor for cryogenic service (LNG exchangers, recuperators below 227 K): 304/316 stainless steel, f_m = 1.3
    # relative to carbon steel (Towler & Sinnott 2022, Table 7.6; aluminium 1.07); applied, as in their Eq. 7.12, to the
    # equipment and materials but not to the labour
    f_mat_cryo: float = 1.3
    cepci_2017: float = 567.5         # CEPCI 2017 (basis of Weiland et al. 2019)
    hx_unit_area: float = 10000.0     # m2 per heat-exchanger unit ("unit" model)
    cepci_ratio: float = 797.9 / 468.2  # CEPCI 2023 (last published annual value) / CEPCI 2005
    hx_install: float = 3.5           # installed / purchased cost, heat exchangers (Hand 1958), "unit" model
    # fans and vacuum pumps: total plant cost per kW of NETL DAC case 1-NG (Rev. 1, May 2023 USD): air-handling
    # fans 70.863 M$ for 18 589 kW; vacuum compressor 15.437 M$ for 392 kW (0.04 MPa suction); NETL scales both
    # with the power, here linearly (replicated units)
    c_fan: float = 70863.0 / 18.589   # $/kW_e (3 812)
    c_vac: float = 15437.0 / 0.392    # $/kW_e (39 380)
    c_contactor: float = 25.0         # $/kg sorbent, contactor structure (Kim et al.)
    # fabrication factors of Kim et al. (ESI Table S10): installed adsorbent = 3 x price, contactor = 3 x base cost
    sorbent_fab: float = 3.0
    contactor_fab: float = 3.0
    # cost functions of Kim et al. (ESI Eqs. 30-36), used only to reproduce their result (kim_reconcile): heat
    # exchangers 2 A^0.7 x 100 $ and fans (F/1.77)^0.8 x 2000 $ for the whole plant, vacuum pump
    # (423.9 F^0.653 + 30000) x 1.07 $ (F in m3/h at atmospheric pressure), all x f_TCI 3.06, plant of 8760 t/yr
    hx_cost_model: str = "netl"       # "netl": per UA (base); "unit": hx_cost_m2 per m2; "kim": Kim et al.
    fanvac_cost_model: str = "netl"   # "netl": c_fan, c_vac per kW; "kim": Kim et al.
    # vacuum pumps: "max" (base) = larger of the NETL cost per kW of vacuum power and the installed
    # Seider cost by suction volume flow ("seider_abs"); at the NETL suction pressure (0.4 bar) the Seider correlation
    # gives about 1/14 of the NETL DAC estimate, and its unit sizes (BioSTEAM limits) are not tied to the source table,
    # so neither is taken alone; "netl": per kW only; "seider": NETL scaled by the Seider ratio
    vac_cost_model: str = "max"
    vac_plant_tpy: float = 1.0e5      # plant size (t CO2/yr) for the suction volume flow in the "seider" model
    vac_install: float = 2.9          # "seider_abs": installed / purchase cost (bare module 2.15 x indirect costs 1.35)
    kim_scale_tpy: float = 8760.0
    kim_f_tci: float = 3.06
    # silica-gel dryer, $ per kg of the bed on line (plant.capex: peak water x step time / working capacity): the
    # towers are thin, low-pressure-drop, heat-regenerated adsorbent beds like the CO2 contactor, so they are costed
    # on the same basis, contactor 25 x 3 plus gel about 1 $/kg (bulk beads) x 3, for two towers (one regenerating):
    # 2 x (75 + 3) = 156. Cross-check: heated compressed-air dryers of 1000 scfm list at 61-87 k$ (purchase), i.e.
    # 145-205 $ per kg of bed on line at the CAGI rating (10.5 kg water/h, 4 h step, 0.10 kg/kg).
    c_silica_sys: float = 2.0 * (25.0 * 3.0 + 1.0 * 3.0)
    # ---- amine benchmark (same energy block, same site)
    amine_capex: tuple = (600.0, 1000.0, 1500.0)   # $ per (t/yr) at 90 % availability: lo/base/hi
    amine_om: tuple = (0.03, 0.05, 0.10)
    # explicit sorbent replacement added to the amine LCOC [USD/t CO2] (base 40; 0 = within the
    # O&M share). NETL Rev. 1 (DOE/NETL-2024/4526, Case 1-NG): 9.27 USD/kg, lifetime 1 yr (0.25-2 yr) ->
    # about 40 (20-160) USD/t; IEAGHG 2021-05 Table 13: 180 (FOAK), 72 (NOAK) USD/t
    amine_sorbent: float = 40.0
    # True (base) = energy demand of the Jajjawi et al. process model as published, i.e. present-day
    # technology like the physisorption plant; False = scaled to the long-term (2050) demand of Wenzel et al. (x0.647
    # heat, x0.646 electricity; Wenzel et al. 2026, p. 13)
    amine_present: bool = True
    amine_energy_factor: tuple = (0.75, 1.0, 1.25)   # ~6 (McQueen et al.) .. 9.3 GJ/t heat (Deutz & Bardow)
    amine_T_heat: float = 373.15
    amine_model: str = "hourly"       # "hourly": weather-dependent KPIs per hour (amine_kpi); "annual": annual means
    amine_keep: tuple = (1.0, 0.8, 0.6, 0.4)   # operating strategies: share of valid hours kept (lowest energy first)
    # outside the range of the process model (below -10 C, very hot and dry) the KPIs are taken at the edge of the range
    # (Jajjawi et al. did not validate their model there; it is not an operating limit); True = the plant idles there
    amine_idle_outside: bool = False

    @property
    def crf(self) -> float:
        return self.crf_n(self.lifetime)

    def crf_n(self, n: float) -> float:
        i = self.discount
        return i * (1 + i) ** n / ((1 + i) ** n - 1)

    def life_factor(self, life: float, om: float) -> float:
        """Equivalent capital cost of a component replaced every `life` years, relative to one purchase for the plant
        life: (CRF(i, life) + om) / (CRF(i, plant life) + om); 1 when life >= plant life."""
        if life >= self.lifetime:
            return 1.0
        return (self.crf_n(life) + om) / (self.crf + om)

    @property
    def c_batt_eff(self) -> float:
        return self.c_batt * self.life_factor(self.life_batt, self.om_energy)

    @property
    def hx_cost_ua(self) -> float:
        """Installed $ per W/K of the NETL correlation (Weiland et al. 2019) at the unit size netl_ua_unit, 2023 $."""
        return (self.f_hx * self.netl_install * 32.88 * self.netl_ua_unit ** (0.75 - 1.0)
                * 797.9 / self.cepci_2017)

    @property
    def f_cryo_installed(self) -> float:
        """Installed-cost factor of cryogenic service relative to carbon steel (material factor on all but labour)."""
        return ((self.netl_install - self.netl_labour) * self.f_mat_cryo + self.netl_labour) / self.netl_install

    @property
    def hx_cost_m2(self) -> float:
        """Installed $ per m2 of heat-exchanger area: fixed value; the purchase-cost correlation of Yamin et al.
        (2024) per unit times the installation factor ("unit"); or, for "netl", the equivalent cost per m2 of a coil
        (U_coil) in carbon steel."""
        if self.c_hx_area is not None:
            return self.c_hx_area
        if self.hx_cost_model == "netl":
            return self.hx_cost_ua * self.U_coil * 1e3
        a = self.hx_unit_area
        return 130.0 * (a / 0.093) ** 0.78 * self.cepci_ratio / a * self.hx_install


@dataclass(frozen=True)
class Case:
    site: str
    drying: str = "cond_silica"
    cold: str = "gax"
    sorbent: str = "13X"
    water_value: float = 0.0          # $/m3 credited to LCOC (the study reports the break-even price)
    lever: str = "B0"                 # group of runs (lever column of cases.csv)
    prm: Prm = field(default_factory=Prm)

    @property
    def applicable(self) -> bool:
        return (self.cold, self.drying) not in NOT_APPLICABLE

    def key(self) -> str:
        return f"{self.lever}|{self.site}|{self.drying}|{self.cold}|{self.sorbent}|{self.prm.regen}"


def b0(site: str) -> Case:
    return Case(site=site)


def with_(case: Case, **kw) -> Case:
    prm_kw = {k: kw.pop(k) for k in list(kw) if k in Prm.__dataclass_fields__}
    c = replace(case, **kw)
    return replace(c, prm=replace(c.prm, **prm_kw)) if prm_kw else c
