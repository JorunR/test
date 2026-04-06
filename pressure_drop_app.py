import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize
import pandas as pd
import math
import json
from datetime import datetime
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.patches as mpatches

# Sett opp siden
st.set_page_config(page_title="Avansert Rørsystem Kalkulator", layout="wide")
st.title("🔧 Avansert Rørsystem Analyse")
st.markdown("Kompressibel gassstrømning + isolasjon + sensitivity-analyse + scenario-sammenligning")

# Globale gassproperties
GAS_PROPERTIES = {
    "Luft": {"mu": 1.81e-5, "rho_N": 1.225, "cp": 1005},
    "Nitrogen": {"mu": 1.76e-5, "rho_N": 1.165, "cp": 1040},
    "CO2": {"mu": 1.48e-5, "rho_N": 1.842, "cp": 855},
    "Argon": {"mu": 2.10e-5, "rho_N": 1.625, "cp": 520},
}

# Kritiske grenseverdier
LIMITS = {
    "max_velocity": 20,  # m/s
    "max_pressure_drop": 1.0,  # bar
    "max_temperature": 150,  # °C
    "min_pressure": 0.5,  # bar
}

P0 = 101325  # Normaltrykk [Pa]
T0 = 273.15  # Normaltemperatur [K]

def calculate_friction_swamee_jain(Re, relative_roughness):
    """Swamee-Jain formel for friksjonsfaktor"""
    if Re < 2300:
        return 64 / Re
    else:
        try:
            f = 0.25 / (np.log10(relative_roughness / 3.7 + 5.74 / (Re ** 0.9))) ** 2
            return f
        except:
            return 0.02

def calculate_viscosity_temperature(mu_ref, T_ref, T):
    """Sutherland formel for temperaturavhengig viskositet"""
    S = 110.4
    return mu_ref * ((T / T_ref) ** 1.5) * (T_ref + S) / (T + S)

def calculate_pipeline_compressible(Q_Nm3_h, T_in_C, P_in_bar, diameters_m, lengths_m, 
                                   roughness, T_wall_C, insulation_thickness, thermal_cond,
                                   cp, mu, rho_N, T_ref=293.15):
    """Beregn rørsystem med kompressibel gassstrømning, temperaturavhengig viskositet og isolasjon"""
    
    T_in = T_in_C + 273.15
    T_wall = T_wall_C + 273.15
    P_in = P_in_bar * 1e5
    
    Q_m3_s_inlet = (Q_Nm3_h / 3600) * (P0 / P_in) * (T_in / T0)
    
    P = P_in
    T = T_in
    results = []
    cumulative_length = 0
    
    for i, (D, L) in enumerate(zip(diameters_m, lengths_m)):
        cumulative_length += L
        
        P_avg_prev = (P + P) / 2
        T_avg_prev = (T + T) / 2
        
        for iteration in range(5):
            P_avg = (P + P_avg_prev) / 2
            T_avg = (T + T_avg_prev) / 2
            
            rho_avg = rho_N * (P_avg / P0) * (T0 / T_avg)
            mu_avg = calculate_viscosity_temperature(mu, T_ref, T_avg)
            
            A = math.pi * (D ** 2) / 4
            v_avg = Q_m3_s_inlet / A
            Re = rho_avg * v_avg * D / mu_avg
            
            relative_roughness = roughness / D
            f = calculate_friction_swamee_jain(Re, relative_roughness)
            
            dp = f * (L / D) * 0.5 * rho_avg * v_avg ** 2
            P_out = P - dp
            
            # Nusselt tall
            if Re < 2300:
                Nu = 3.66
            else:
                Nu = 0.023 * (Re ** 0.8) * (0.7 ** 0.4)
            
            U = Nu * (1.4 * mu_avg / (0.71 * D))
            
            # Isolasjon
            r_outer = D / 2 + insulation_thickness
            if insulation_thickness > 0:
                U_eff = 1 / (D / (2 * U * D / 2) + (1 / (2 * math.pi * thermal_cond)) * math.log(r_outer / (D / 2)))
            else:
                U_eff = U
            
            dT = (U_eff * math.pi * D * L * (T_avg - T_wall)) / (rho_avg * Q_m3_s_inlet * cp)
            dT = max(0, min(dT, T_avg - T_wall))
            T_out = T_avg - dT
            
            P_avg_prev = P_avg
            T_avg_prev = T_avg
        
        p_out_bar = P_out / 1e5
        v_max = Q_m3_s_inlet / A
        t_out_c = T_out - 273.15
        
        # Status/advarsler
        warnings = []
        if v_max > LIMITS["max_velocity"]:
            warnings.append("⚠️ Høy hastighet")
        if (T - T_out) > 10:
            warnings.append("⚠️ Høyt tempfall")
        if p_out_bar < LIMITS["min_pressure"]:
            warnings.append("⚠️ Lavt trykk")
        status = " | ".join(warnings) if warnings else "✓ OK"
        
        results.append({
            "Seksjon": i + 1,
            "Diameter [mm]": D * 1000,
            "Lengde [m]": L,
            "Kumulativ lengde [m]": cumulative_length,
            "Trykk inn [bar]": P / 1e5,
            "Trykk ut [bar]": p_out_bar,
            "Trykkfall [Pa]": dp,
            "Trykkfall [mbar]": dp / 100,
            "Temp inn [°C]": T - 273.15,
            "Temp ut [°C]": t_out_c,
            "Tempfall [°C]": T - T_out,
            "Hastighet [m/s]": v_max,
            "Reynolds": Re,
            "Friksjonsfaktor": f,
            "Status": status,
        })
        
        P = P_out
        T = T_out
    
    return results

# Initialize session state
if "scenarios" not in st.session_state:
    st.session_state.scenarios = {}
if "current_scenario" not in st.session_state:
    st.session_state.current_scenario = "Standard"

# SIDEBAR
with st.sidebar:
    st.header("⚙️ Systeminstillinger")
    
    st.subheader("📁 Scenario-Håndtering")
    st.markdown("💡 Lagre resultater under **Beregning**-taben etter at du beregner!")
    
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Lagrede scenarier:**")
    with col2:
        if st.session_state.scenarios:
            for scenario_name in st.session_state.scenarios.keys():
                st.write(f"  ✓ {scenario_name}")
        else:
            st.write("  (ingen ennå)")
    
    if st.button("🗑️ Slett alt", use_container_width=True):
        st.session_state.scenarios = {}
        st.info("Slettet alle scenarier")
    
    st.divider()
    
    st.subheader("Gassparametere")
    gas_type = st.selectbox("Gasstype", list(GAS_PROPERTIES.keys()))
    gas_props = GAS_PROPERTIES[gas_type]
    mu = gas_props["mu"]
    rho_N = gas_props["rho_N"]
    cp = gas_props["cp"]
    
    st.subheader("Innløpsforhold")
    col1, col2 = st.columns(2)
    with col1:
        Q_input = st.number_input("Strøm [Nm³/h]", value=5000.0, min_value=1.0)
    with col2:
        P_in = st.number_input("Trykk [bar]", value=5.0, min_value=0.5)
    
    T_in = st.number_input("Temperatur [°C]", value=150.0, min_value=-50.0, max_value=500.0)
    
    st.subheader("Rør & Isolasjon")
    roughness = st.number_input("Ruhet [µm]", value=45.0, min_value=0.1) / 1e6
    T_wall = st.number_input("Omgivelsestemperatur [°C]", value=20.0, min_value=-50.0, max_value=200.0)
    col1, col2 = st.columns(2)
    with col1:
        insulation_thickness = st.number_input("Isolasjon [mm]", value=50.0, min_value=0.0) / 1000
    with col2:
        thermal_cond = st.number_input("Varmeledning [W/(m·K)]", value=0.04, min_value=0.001)

# MAIN CONTENT
tab1, tab2, tab3, tab4 = st.tabs(["📋 Beregning", "📊 Resultater", "🔍 Sensitivity", "📈 Sammenligning"])

with tab1:
    st.subheader("📋 Rørseksjoner")
    
    num_sections = st.number_input("Antall seksjoner", value=3, min_value=1, max_value=10, step=1)
    
    cols = st.columns(3)
    with cols[0]:
        st.write("**Diameter [mm]**")
    with cols[1]:
        st.write("**Lengde [m]**")
    with cols[2]:
        st.write("**Merknad**")
    
    section_data = []
    for i in range(num_sections):
        cols = st.columns([1, 1, 2])
        with cols[0]:
            diameter = st.number_input(f"D{i+1}", value=100.0, min_value=1.0, max_value=1000.0, 
                                      key=f"diameter_{i}", label_visibility="collapsed") / 1000
        with cols[1]:
            length = st.number_input(f"L{i+1}", value=6.0, min_value=0.1, max_value=1000.0, 
                                    key=f"length_{i}", label_visibility="collapsed")
        with cols[2]:
            note = st.text_input(f"Seksjon {i+1}", value=f"Seksjon {i+1}", 
                                key=f"note_{i}", label_visibility="collapsed")
        
        section_data.append({"diameter": diameter, "length": length, "note": note})
    
    if st.button("🚀 Beregn rørsystem", use_container_width=True, type="primary"):
        diameters = [s["diameter"] for s in section_data]
        lengths = [s["length"] for s in section_data]
        
        with st.spinner("Beregner kompressibel gassstrømning med temperaturavhengig viskositet..."):
            results = calculate_pipeline_compressible(
                Q_Nm3_h=Q_input, T_in_C=T_in, P_in_bar=P_in,
                diameters_m=diameters, lengths_m=lengths,
                roughness=roughness, T_wall_C=T_wall,
                insulation_thickness=insulation_thickness, thermal_cond=thermal_cond,
                cp=cp, mu=mu, rho_N=rho_N
            )
            
            st.session_state.results = results
            st.session_state.section_data = section_data
            st.session_state.current_params = {
                "Q": Q_input, "T_in": T_in, "P_in": P_in,
                "gas": gas_type, "insulation": insulation_thickness,
                "roughness": roughness, "T_wall": T_wall,
                "thermal_cond": thermal_cond
            }
            
            st.success("✓ Beregning fullført! Lagre resultat som scenario nedenfor →")
    
    # Lagre resultat som scenario (etter beregning)
    if "results" in st.session_state:
        st.divider()
        st.subheader("💾 Lagre Resultat")
        
        col1, col2 = st.columns([3, 1])
        with col1:
            save_as_scenario = st.text_input("Scenario navn for å lagre denne beregning", 
                                            value=st.session_state.current_scenario)
        with col2:
            if st.button("💾 Lagre", type="primary", use_container_width=True):
                # Lagre til scenario
                st.session_state.scenarios[save_as_scenario] = {
                    "timestamp": datetime.now().isoformat(),
                    "results": st.session_state.results,
                    "params": st.session_state.current_params,
                    "section_data": st.session_state.section_data
                }
                st.session_state.current_scenario = save_as_scenario
                st.success(f"✓ Lagret som '{save_as_scenario}'")
                st.info(f"📌 Du kan nå endre input og beregne et nytt scenario uten å miste '{save_as_scenario}'")
        
        st.divider()

with tab2:
    st.subheader("📊 Resultater")
    
    if "results" in st.session_state:
        results = st.session_state.results
        
        col1, col2, col3, col4 = st.columns(4)
        total_pressure_drop = results[0]["Trykk inn [bar]"] - results[-1]["Trykk ut [bar]"]
        total_temp_drop = results[0]["Temp inn [°C]"] - results[-1]["Temp ut [°C]"]
        total_length = sum([s["length"] for s in st.session_state.section_data])
        
        with col1:
            st.metric("Totalt ΔP", f"{total_pressure_drop:.3f} bar", delta=f"{(total_pressure_drop/P_in)*100:.1f}%")
        with col2:
            st.metric("Totalt ΔT", f"{total_temp_drop:.2f} °C")
        with col3:
            st.metric("Rørlengde", f"{total_length:.1f} m")
        with col4:
            st.metric("Utløpstrykk", f"{results[-1]['Trykk ut [bar]']:.2f} bar")
        
        st.divider()
        
        st.subheader("Detaljerte resultater")
        df_results = pd.DataFrame(results)
        display_cols = ["Seksjon", "Diameter [mm]", "Lengde [m]", 
                       "Trykk inn [bar]", "Trykk ut [bar]", "Trykkfall [mbar]",
                       "Temp inn [°C]", "Temp ut [°C]", "Hastighet [m/s]", "Status"]
        
        st.dataframe(df_results[display_cols].style.format({
            "Diameter [mm]": "{:.1f}",
            "Lengde [m]": "{:.2f}",
            "Trykk inn [bar]": "{:.4f}",
            "Trykk ut [bar]": "{:.4f}",
            "Trykkfall [mbar]": "{:.2f}",
            "Temp inn [°C]": "{:.2f}",
            "Temp ut [°C]": "{:.2f}",
            "Hastighet [m/s]": "{:.2f}",
        }), use_container_width=True)
        
        st.divider()
        st.subheader("📈 Grafiske resultater")
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f"{gas_type} | Q={Q_input:.0f} Nm³/h | P={P_in:.1f} bar | T={T_in:.0f}°C | Isolasjon={insulation_thickness*1000:.0f}mm",
                    fontsize=11, fontweight='bold')
        
        cumul = [0] + [r["Kumulativ lengde [m]"] for r in results]
        p_inn = [P_in] + [r["Trykk inn [bar]"] for r in results]
        t_inn = [T_in] + [r["Temp inn [°C]"] for r in results]
        
        axes[0, 0].plot(cumul, p_inn, 'b-o', linewidth=2, markersize=6)
        axes[0, 0].fill_between(cumul, p_inn, alpha=0.2)
        axes[0, 0].set_xlabel("Rørlengde [m]")
        axes[0, 0].set_ylabel("Trykk [bar]")
        axes[0, 0].set_title("Trykk langs system")
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].plot(cumul, t_inn, 'r-o', linewidth=2, markersize=6)
        axes[0, 1].fill_between(cumul, t_inn, alpha=0.2, color='red')
        axes[0, 1].set_xlabel("Rørlengde [m]")
        axes[0, 1].set_ylabel("Temperatur [°C]")
        axes[0, 1].set_title("Temperatur langs system")
        axes[0, 1].grid(True, alpha=0.3)
        
        pressure_drops = [r["Trykkfall [mbar]"] for r in results]
        seksjon_names = [f"S{r['Seksjon']}" for r in results]
        axes[1, 0].bar(seksjon_names, pressure_drops, color='steelblue', alpha=0.7, edgecolor='black')
        axes[1, 0].set_ylabel("Trykkfall [mbar]")
        axes[1, 0].set_title("Trykkfall per seksjon")
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        temp_drops = [r["Tempfall [°C]"] for r in results]
        axes[1, 1].bar(seksjon_names, temp_drops, color='coral', alpha=0.7, edgecolor='black')
        axes[1, 1].set_ylabel("Temperaturfall [°C]")
        axes[1, 1].set_title("Temperaturfall per seksjon")
        axes[1, 1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        st.pyplot(fig)
        
        st.divider()
        st.subheader("🔴 Rørsystem Diagram")
        
        fig_diagram = plt.figure(figsize=(18, 11), facecolor='#f8f9fa')
        ax = fig_diagram.add_subplot(111, facecolor='white')
        
        scale_x = 60
        main_y = 0
        total_section_spacing = len(results) * scale_x
        
        ax.axhspan(main_y - max([r["length"] for r in st.session_state.section_data]) * scale_x - 80, main_y + 40, 
                   color='#f0f4f8', alpha=0.3, zorder=0)
        
        ax.plot([-25, total_section_spacing + 25], [main_y, main_y], 
               color='#1f77b4', linewidth=10, zorder=2, solid_capstyle='round')
        
        arrow = FancyArrowPatch((5, main_y + 6), (total_section_spacing - 5, main_y + 6),
                               arrowstyle='->', mutation_scale=30, linewidth=2.5,
                               color='#2ca02c', alpha=0.7, zorder=3)
        ax.add_patch(arrow)
        
        circle_inlet = plt.Circle((-25, main_y), 8, color='#2ca02c', zorder=5, edgecolor='darkgreen', linewidth=2.5)
        ax.add_patch(circle_inlet)
        ax.text(-25, main_y + 20, 'INNLØP', ha='center', fontsize=11, fontweight='bold', color='#2ca02c')
        ax.text(-25, main_y - 45, f"P: {P_in:.1f} bar\nT: {T_in:.0f}°C\nQ: {Q_input:.0f} Nm³/h",
               ha='center', fontsize=9, bbox=dict(boxstyle='round,pad=0.8', facecolor='#d4edda', 
                                                  edgecolor='#2ca02c', linewidth=2.5, alpha=0.95))
        
        circle_outlet = plt.Circle((total_section_spacing + 25, main_y), 8, color='#d62728', zorder=5, 
                                  edgecolor='darkred', linewidth=2.5)
        ax.add_patch(circle_outlet)
        ax.text(total_section_spacing + 25, main_y + 20, 'UTLØP', ha='center', fontsize=11, 
               fontweight='bold', color='#d62728')
        
        p_out_total = results[-1]["Trykk ut [bar]"]
        t_out_total = results[-1]["Temp ut [°C]"]
        ax.text(total_section_spacing + 25, main_y - 45, f"P: {p_out_total:.3f} bar\nT: {t_out_total:.1f}°C",
               ha='center', fontsize=9, bbox=dict(boxstyle='round,pad=0.8', facecolor='#f8d7da', 
                                                  edgecolor='#d62728', linewidth=2.5, alpha=0.95))
        
        colors_section = ['#ff7f0e', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf', '#1f77b4']
        
        for i, result in enumerate(results):
            diameter_mm = result["Diameter [mm]"]
            length_m = result["Lengde [m]"]
            color = colors_section[i % len(colors_section)]
            x_main = (i + 0.5) * scale_x
            section_height = length_m * scale_x
            section_width = max(diameter_mm / 6, 8)
            
            rect = FancyBboxPatch((x_main - section_width / 2, main_y - section_height),
                                  section_width, section_height,
                                  boxstyle="round,pad=0.5", 
                                  edgecolor=color, facecolor=color, linewidth=2.5, alpha=0.85, zorder=4)
            ax.add_patch(rect)
            
            ax.plot([x_main, x_main], [main_y - 5, main_y - 8], color=color, linewidth=2, zorder=3)
            
            circle_num = plt.Circle((x_main, main_y + 16), 10, color='white', edgecolor=color, linewidth=3, zorder=5)
            ax.add_patch(circle_num)
            ax.text(x_main, main_y + 16, f"S{i+1}", ha='center', va='center', 
                   fontsize=13, fontweight='bold', color=color)
            
            mid_height = main_y - section_height / 2
            ax.text(x_main + section_width / 2 + 18, mid_height,
                   f"Ø {diameter_mm:.0f} mm\nL {length_m:.1f} m",
                   ha='left', va='center', fontsize=9, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.6', facecolor='white', edgecolor=color, 
                            linewidth=2, alpha=0.95))
            
            p_in = result["Trykk inn [bar]"]
            p_out = result["Trykk ut [bar]"]
            dp = p_in - p_out
            ax.text(x_main, main_y - section_height - 28, f"ΔP {dp:.3f} bar",
                   ha='center', fontsize=8, fontweight='bold', color='#1f77b4',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='#d1e7f5', edgecolor='#1f77b4', 
                            linewidth=1.5, alpha=0.9))
            
            t_in = result["Temp inn [°C]"]
            t_out = result["Temp ut [°C]"]
            dt = t_in - t_out
            ax.text(x_main, main_y - section_height - 45, f"ΔT {dt:.1f}°C",
                   ha='center', fontsize=8, fontweight='bold', color='#d62728',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='#ffe0e0', edgecolor='#d62728', 
                            linewidth=1.5, alpha=0.9))
        
        ax.set_xlim(-60, total_section_spacing + 60)
        ax.set_ylim(main_y - max([r["length"] for r in st.session_state.section_data]) * scale_x - 90, main_y + 50)
        ax.axis('off')
        ax.set_aspect('equal')
        ax.text(total_section_spacing / 2, main_y + 40, 
               f"Rørsystem: {gas_type} | {len(results)} seksjoner | Isolasjon: {insulation_thickness*1000:.0f}mm",
               ha='center', fontsize=15, fontweight='bold', color='#1f1f1f')
        
        plt.tight_layout()
        st.pyplot(fig_diagram)
        
        st.divider()
        st.subheader("💾 Eksport")
        csv = df_results.to_csv(index=False)
        st.download_button(
            label="📥 Last ned som CSV",
            data=csv,
            file_name=f"rorersystem_{gas_type.lower()}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
    else:
        st.info("Kjør beregning for å se resultater")

with tab3:
    st.subheader("🔍 Sensitivity-Analyse")
    st.markdown("Analyser hvordan systematiske endringer påvirker resultatene")
    
    if "results" in st.session_state:
        sensitivity_param = st.selectbox(
            "Parameter å variere",
            ["Strømning (Nm³/h)", "Innløpstrykk (bar)", "Innløpstemperatur (°C)", 
             "Isolasjonstykkelse (mm)", "Omgivelsestemperatur (°C)"]
        )
        
        col1, col2, col3 = st.columns(3)
        with col1:
            sensitivity_min = st.number_input("Min verdi", value=50.0)
        with col2:
            sensitivity_max = st.number_input("Max verdi", value=150.0)
        with col3:
            num_points = st.number_input("Antall punkter", value=8, min_value=3, max_value=20)
        
        if st.button("🔄 Kjør analyse", type="primary") :
            sensitivity_values = np.linspace(sensitivity_min, sensitivity_max, num_points)
            sensitivity_results = []
            
            with st.spinner("Kjører sensitivity-analyse..."):
                for val in sensitivity_values:
                    diameters = [s["diameter"] for s in st.session_state.section_data]
                    lengths = [s["length"] for s in st.session_state.section_data]
                    
                    if sensitivity_param == "Strømning (Nm³/h)":
                        Q, T, P, Insul, Twall = val, T_in, P_in, insulation_thickness, T_wall
                    elif sensitivity_param == "Innløpstrykk (bar)":
                        Q, T, P, Insul, Twall = Q_input, T_in, val, insulation_thickness, T_wall
                    elif sensitivity_param == "Innløpstemperatur (°C)":
                        Q, T, P, Insul, Twall = Q_input, val, P_in, insulation_thickness, T_wall
                    elif sensitivity_param == "Isolasjonstykkelse (mm)":
                        Q, T, P, Insul, Twall = Q_input, T_in, P_in, val / 1000, T_wall
                    else:
                        Q, T, P, Insul, Twall = Q_input, T_in, P_in, insulation_thickness, val
                    
                    res = calculate_pipeline_compressible(
                        Q_Nm3_h=Q, T_in_C=T, P_in_bar=P,
                        diameters_m=diameters, lengths_m=lengths,
                        roughness=roughness, T_wall_C=Twall,
                        insulation_thickness=Insul, thermal_cond=thermal_cond,
                        cp=cp, mu=mu, rho_N=rho_N
                    )
                    
                    sensitivity_results.append({
                        "verdi": val,
                        "trykkfall": res[0]["Trykk inn [bar]"] - res[-1]["Trykk ut [bar]"],
                        "tempfall": res[0]["Temp inn [°C]"] - res[-1]["Temp ut [°C]"],
                        "utlop_trykk": res[-1]["Trykk ut [bar]"]
                    })
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
            
            vals = [r["verdi"] for r in sensitivity_results]
            pressures = [r["trykkfall"] for r in sensitivity_results]
            temps = [r["tempfall"] for r in sensitivity_results]
            
            ax1.plot(vals, pressures, 'b-o', linewidth=2.5, markersize=8)
            ax1.fill_between(vals, pressures, alpha=0.2)
            ax1.set_xlabel(sensitivity_param, fontsize=11, fontweight='bold')
            ax1.set_ylabel("Totalt Trykkfall [bar]", fontsize=11, fontweight='bold')
            ax1.set_title("Trykkfall Sensitivity", fontsize=12, fontweight='bold')
            ax1.grid(True, alpha=0.3)
            
            ax2.plot(vals, temps, 'r-o', linewidth=2.5, markersize=8)
            ax2.fill_between(vals, temps, alpha=0.2, color='red')
            ax2.set_xlabel(sensitivity_param, fontsize=11, fontweight='bold')
            ax2.set_ylabel("Totalt Temperaturfall [°C]", fontsize=11, fontweight='bold')
            ax2.set_title("Temperaturfall Sensitivity", fontsize=12, fontweight='bold')
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig)
            
            st.dataframe(pd.DataFrame(sensitivity_results).style.format({
                "verdi": "{:.2f}",
                "trykkfall": "{:.4f}",
                "tempfall": "{:.2f}",
                "utlop_trykk": "{:.3f}"
            }), use_container_width=True)
    else:
        st.info("Kjør beregning først")

with tab4:
    st.subheader("📈 Scenario-Sammenligning")
    st.markdown("Sammenlign resultater fra ulike scenarier side-ved-side")
    
    if st.session_state.scenarios:
        # Filtrer scenarier som har resultater
        scenarios_with_results = [name for name, data in st.session_state.scenarios.items() 
                                 if "results" in data and data["results"]]
        
        if scenarios_with_results:
            selected_scenarios = st.multiselect(
                "Velg scenarier å sammenligne",
                scenarios_with_results,
                default=scenarios_with_results[:min(2, len(scenarios_with_results))]
            )
            
            if len(selected_scenarios) >= 1:
                if st.button("📊 Vis Sammenligning", type="primary"):
                    # Hent data for valgte scenarier
                    comparison_data = []
                    
                    for scenario_name in selected_scenarios:
                        scenario = st.session_state.scenarios[scenario_name]
                        results = scenario.get("results", [])
                        params = scenario.get("params", {})
                        
                        if results:
                            total_dp = results[0]["Trykk inn [bar]"] - results[-1]["Trykk ut [bar]"]
                            total_dt = results[0]["Temp inn [°C]"] - results[-1]["Temp ut [°C]"]
                            
                            comparison_data.append({
                                "Scenario": scenario_name,
                                "Gass": params.get("gas", "N/A"),
                                "Strøm [Nm³/h]": f"{params.get('Q', 0):.0f}",
                                "Inn-Trykk [bar]": f"{params.get('P_in', 0):.1f}",
                                "Inn-Temp [°C]": f"{params.get('T_in', 0):.0f}",
                                "Isolasjon [mm]": f"{params.get('insulation', 0)*1000:.0f}",
                                "ΔP Totalt [bar]": f"{total_dp:.4f}",
                                "ΔT Totalt [°C]": f"{total_dt:.2f}",
                                "Ut-Trykk [bar]": f"{results[-1]['Trykk ut [bar]']:.3f}",
                                "Ut-Temp [°C]": f"{results[-1]['Temp ut [°C]']:.1f}",
                            })
                    
                    if comparison_data:
                        st.subheader("📋 Scenario-Sammenligning Tabell")
                        st.dataframe(pd.DataFrame(comparison_data), use_container_width=True)
                        
                        st.divider()
                        st.subheader("📈 Grafisk Sammenligning")
                        
                        # Graf 1: Trykkfall sammenligning
                        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
                        
                        scenario_names = []
                        pressure_drops = []
                        temp_drops = []
                        
                        for scenario_name in selected_scenarios:
                            scenario = st.session_state.scenarios[scenario_name]
                            results = scenario.get("results", [])
                            if results:
                                scenario_names.append(scenario_name)
                                pressure_drops.append(results[0]["Trykk inn [bar]"] - results[-1]["Trykk ut [bar]"])
                                temp_drops.append(results[0]["Temp inn [°C]"] - results[-1]["Temp ut [°C]"])
                        
                        # Trykkfall sammenligning
                        colors_pressure = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
                        ax1.bar(scenario_names, pressure_drops, color=colors_pressure[:len(scenario_names)], 
                               alpha=0.7, edgecolor='black', linewidth=2)
                        ax1.set_ylabel("Totalt Trykkfall [bar]", fontsize=11, fontweight='bold')
                        ax1.set_title("Trykkfall Sammenligning", fontsize=12, fontweight='bold')
                        ax1.grid(True, alpha=0.3, axis='y')
                        for i, v in enumerate(pressure_drops):
                            ax1.text(i, v + 0.01, f"{v:.3f}", ha='center', fontweight='bold')
                        
                        # Temperaturfall sammenligning
                        ax2.bar(scenario_names, temp_drops, color=colors_pressure[:len(scenario_names)], 
                               alpha=0.7, edgecolor='black', linewidth=2)
                        ax2.set_ylabel("Totalt Temperaturfall [°C]", fontsize=11, fontweight='bold')
                        ax2.set_title("Temperaturfall Sammenligning", fontsize=12, fontweight='bold')
                        ax2.grid(True, alpha=0.3, axis='y')
                        for i, v in enumerate(temp_drops):
                            ax2.text(i, v + 0.1, f"{v:.1f}", ha='center', fontweight='bold')
                        
                        plt.tight_layout()
                        st.pyplot(fig)
                        
                        # Detaljert sammenligning av hver seksjon
                        st.divider()
                        st.subheader("🔍 Detaljert Seksjon-Sammenligning (Seksjon 1)")
                        
                        section_comparison = []
                        for scenario_name in selected_scenarios:
                            scenario = st.session_state.scenarios[scenario_name]
                            results = scenario.get("results", [])
                            if results and len(results) > 0:
                                r = results[0]
                                section_comparison.append({
                                    "Scenario": scenario_name,
                                    "Diameter [mm]": f"{r['Diameter [mm]']:.0f}",
                                    "Lengde [m]": f"{r['Lengde [m]']:.1f}",
                                    "Trykk inn [bar]": f"{r['Trykk inn [bar]']:.3f}",
                                    "Trykk ut [bar]": f"{r['Trykk ut [bar]']:.3f}",
                                    "ΔP [mbar]": f"{r['Trykkfall [mbar]']:.2f}",
                                    "Temp inn [°C]": f"{r['Temp inn [°C]']:.1f}",
                                    "Temp ut [°C]": f"{r['Temp ut [°C]']:.1f}",
                                    "ΔT [°C]": f"{r['Tempfall [°C]']:.2f}",
                                    "Hastighet [m/s]": f"{r['Hastighet [m/s]']:.2f}",
                                })
                        
                        if section_comparison:
                            st.dataframe(pd.DataFrame(section_comparison), use_container_width=True)
        else:
            st.warning("⚠️ Ingen scenarier med resultater. Kjør beregning og lagre som scenario først!")
    else:
        st.info("📌 Ingen lagrede scenarier enda. Lag scenario i sidebar og kjør beregning!")

with st.expander("ℹ️ Beregningsmetoder"):
    st.markdown(f"""
    ### 🔹 Kompressibel Gassstrømning
    - Tetthet beregnes dynamisk: ρ = ρ_N × (P/P₀) × (T₀/T)
    - Iterativ løsning med 5 iterasjoner per seksjon
    
    ### 🔹 Temperaturavhengig Viskositet (Sutherland)
    μ(T) = μ_ref × (T/T_ref)^1.5 × (T_ref + 110.4) / (T + 110.4)
    
    ### 🔹 Varmetransport & Isolasjon
    - Nusselt-tall: Laminær (Nu=3.66), Turbulent (Nu=0.023 Re^0.8 Pr^0.4)
    - Effektiv U-verdi inkluderer isolasjonsresistans
    
    ### 🔹 Kritiske Varsler
    - ⚠️ Maks hastighet: {LIMITS["max_velocity"]} m/s
    - ⚠️ Maks trykkfall: {LIMITS["max_pressure_drop"]} bar
    - ⚠️ Min trykk: {LIMITS["min_pressure"]} bar
    """)
