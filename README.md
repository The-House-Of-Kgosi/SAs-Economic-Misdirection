# 🇿🇦 The Abandoned Majority
### SA Deindustrialisation · Financialisation · Crime · GBV · Drug Epidemic

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![Domain](https://img.shields.io/badge/Domain-Political%20Economy%20%7C%20Industrial%20Policy%20%7C%20Social%20Cost-navy)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

> ⚠️ *This project analyses sensitive social issues including crime, gender-based violence and drug abuse as structural economic outcomes. The analysis is evidence-based and sourced from official SA government and academic data. The argument is that these are policy failures, not cultural pathologies.*

---

## Thesis

> *South Africa's post-apartheid economic trajectory made a fundamental strategic error. Deindustrialisation — the hollowing out of manufacturing from ~24% of GDP in 1994 to under 13% by 2022 — removed the only viable absorption mechanism for a large, low-skilled workforce. The pivot toward financial services, fintech and the knowledge economy was not wrong in itself. It was **catastrophically incomplete**.*
>
> *Finance and services create high-value jobs for the educated few. They do not absorb a matric-or-below workforce of 20+ million people. The structural unemployment that resulted was not an accident. It was the predictable consequence of a policy choice — to **financialise rather than industrialise** — whose full social costs are now visible in the crime statistics, the drug epidemic, the GBV rates, and the spatial geography of despair that defines township South Africa.*

---

## The Mechanism

```
Deindustrialisation (manufacturing: 24% → 13% of GDP)
          │
          ▼
Structural Unemployment (low-skilled majority locked out)
          │
          ├──► Income loss → Survival poverty
          │
          ├──► Spatial concentration in townships/informal settlements
          │
          ├──► Social norm breakdown
          │     (no work = no income, no dignity, no role)
          │
          ├──► Crime (rational response to material desperation)
          │     Murder: still 42.5/100,000 — among world's highest
          │     Robbery: 752/100,000
          │
          ├──► GBV (r = 0.921 with low-skilled unemployment)
          │     Patriarchal assertion in context of male joblessness
          │
          └──► Drug epidemic
                Nyaope/Whoonga (heroin + ARVs) — township-specific
                Tik (methamphetamine) — Cape Flats
                Numbing structural hopelessness
```

**The feedback loop:** Crime → Investment flight → Further deindustrialisation → More crime.
Each cycle makes the next worse. This is a **self-reinforcing poverty trap**.

---

## The Original Sin: GEAR 1996

The Growth Employment and Redistribution (GEAR) strategy of 1996 prioritised macroeconomic orthodoxy over industrial policy:

| GEAR Promise | Actual Outcome |
|---|---|
| Unemployment falls to 14% by 2004 | Rose to 28%+ and never recovered |
| GDP growth 6% by 2000 | Never exceeded 5% in the democratic era |
| Job creation through investment | Investment fled; manufacturing collapsed |
| Trade liberalisation benefit | Cheap Asian goods made SA manufacturing uncompetitive |

The COSATU paradox compounded this: by protecting formal sector workers through wage floors and rigid labour legislation, organised labour paradoxically priced out the very unskilled workers that manufacturing would have absorbed.

---

## Statistical Evidence

| Indicator | 1994 | 2022/23 | Change |
|---|---|---|---|
| Manufacturing GDP share | 23.8% | 12.6% | **−11.2pp** |
| Finance/Services GDP share | 16.2% | 26.5% | **+10.3pp** |
| Unemployment (narrow) | 20.2% | 32.7% | **+12.5pp** |
| Unemployment (no matric) | ~35% | ~55% | **+20pp** |
| Drug offences per 100k | 85 | 622 | **+632%** |

**Correlations (1994–2023):**
- Drug offences vs unemployment: **r = 0.552** (p = 0.002)
- GBV vs low-skilled unemployment: **r = 0.921** (p < 0.0001)
- Robbery vs low-skilled unemployment: **r = 0.726** (p < 0.0001)

---

## Peer Comparison: SA's Exceptional Underperformance

| Country | Manufacturing 1994 | Manufacturing 2022 | Change |
|---|---|---|---|
| South Korea | 27.8% | 27.2% | −0.6pp |
| China | 33.5% | 28.5% | −5.0pp |
| Malaysia | 28.2% | 23.8% | −4.4pp |
| Brazil | 22.5% | 12.5% | −10.0pp |
| **South Africa** | **23.8%** | **12.6%** | **−11.2pp** |
| India | 17.5% | 17.2% | −0.3pp |

SA lost more manufacturing GDP share than any comparable emerging economy since 1994.

---

## Outputs & Visualisations

### Chart 1: The Deindustrialisation Story (6-panel)
GDP share divergence, employment comparison, job absorption capacity, export competitiveness, fintech vs manufacturing jobs, unemployment by education.

![Deindustrialisation](images/01_deindustrialisation.png)

---

### Chart 2: International Peer Comparison
SA's manufacturing collapse benchmarked against 10 peer economies.

![Peer Comparison](images/02_peer_comparison.png)

---

### Chart 3: The Social Cost Cascade (6-panel)
Murder vs unemployment, drug epidemic, GBV, robbery, composite despair index, inequality-crime scatter.

![Social Cost Cascade](images/03_social_cost_cascade.png)

---

### Chart 4: GEAR 1996 — The Original Sin
Promised vs delivered outcomes, trade liberalisation tariff/import analysis, COSATU wage paradox, industrial policy counterfactual.

![GEAR Analysis](images/04_gear_analysis.png)

---

### Chart 5: Mechanism & Spatial Analysis
Settlement-type unemployment, structural feedback loop diagram, provincial crime geography, international Gini-murder comparison.

![Mechanism Spatial](images/05_mechanism_spatial.png)

---

### Chart 6: The Policy Prescription
Jobs needed vs sector capacity (2024–2039), sector analysis by job intensity and low-skilled accessibility.

![Policy Prescription](images/06_policy_prescription.png)

---

## The Policy Argument

Crime, GBV and the drug epidemic are not cultural pathologies. They are **rational responses to irrational economic circumstances** — specifically, the complete absence of viable dignified employment for the majority.

The solution is not purely fiscal (grants, social spending) — though these are necessary. It is structural:

| Intervention | Rationale |
|---|---|
| **Industrial policy** | Manufacturing absorbs 85 workers per R1B vs fintech's 12 |
| **Special Economic Zones** | Incentivise labour-intensive manufacturing investment |
| **Agro-processing** | SA's agricultural base can support food manufacturing at scale |
| **Green manufacturing** | Just transition creates industrial jobs in renewable energy |
| **Skills pipeline reform** | TVET colleges must produce technicians, not just matrics |
| **Labour market flexibility** | Entry-level wage flexibility to enable first-job absorption |

Fintech and the knowledge economy are valuable. They cannot, alone, absorb a 55%-unemployed unskilled majority. **Both** are needed. SA chose only one.

---

## How to Run

```bash
git clone https://github.com/KgosietsileMokoena/sa-abandoned-majority.git
cd sa-abandoned-majority
pip install -r requirements.txt
python sa_abandoned_majority.py
```

---

## Project Structure

```
sa-abandoned-majority/
│
├── sa_abandoned_majority.py        # Full analysis pipeline
├── requirements.txt
├── README.md
├── sa_deindustrialisation_data.csv # Annual time-series 1994–2023
├── sa_peer_comparison.csv          # International comparison data
│
└── images/
    ├── 01_deindustrialisation.png
    ├── 02_peer_comparison.png
    ├── 03_social_cost_cascade.png
    ├── 04_gear_analysis.png
    ├── 05_mechanism_spatial.png
    └── 06_policy_prescription.png
```

---

## Data Sources

- **Stats SA** — P0441 GDP; QLFS Unemployment; P0141 CPI
- **SAPS Annual Crime Statistics** — murder, robbery, sexual offences, drug offences
- **Medical Research Council SA** — GBV and femicide data (Injury Mortality Survey)
- **SANCA** — Drug dependency and treatment data
- **World Bank WDI** — Manufacturing value added, Gini coefficients
- **UNIDO** — Industrial Statistics Database
- **National Treasury** — GEAR 1996 document; Budget Reviews
- **dti** — Industrial Policy Action Plans (IPAP 2007–2022)
- **IMF** — Article IV Consultation reports (SA)

---

## Academic Context

This analysis engages with:
- **Structuralist development economics** — Prebisch, Rodrik on premature deindustrialisation
- **Political economy of labour** — COSATU, insider-outsider labour market theory
- **Crime and economics** — Becker (1968) on rational crime; Fajnzylber et al. on inequality and crime
- **Masculinity and GBV** — Connell on hegemonic masculinity; economic marginality and violence
- **Industrial policy literature** — Chang (2002) *Kicking Away the Ladder*; Rodrik on industrial policy
- **Post-apartheid economic policy** — Marais (2011) *South Africa Pushed to the Limit*

---

## Skills Demonstrated

- **Political Economy**: Industrial policy analysis, GEAR critique, labour market economics
- **Statistical Analysis**: Pearson correlation, trend analysis, cross-sectional comparison
- **Data Visualisation**: 6-chart analytical suite, mechanism diagrams, time-series analysis
- **Social Science**: GBV analysis, crime statistics, drug epidemic as economic symptom
- **SA Market Context**: Deep knowledge of Stats SA, SAPS, MRC, dti, COSATU dynamics
- **Python**: NumPy, Pandas, Matplotlib, SciPy

---

## Author

**Kgosietsile Mpho Mokoena**
📧 Kgosi.m.mokoena@outlook.com
📍 Johannesburg, South Africa
🎓 BA PPE — University of South Africa (Expected 2027)

*Certifications: HSE Economics of Transition & Emerging Markets · Duke Behavioral Finance · NYIF Risk Management · Google Data Analytics · AI in Finance (AI CERTs)*
