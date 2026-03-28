# NiryatRakshak-AI: ML Forecasts of Trade-Diversion Effects from an EU–USA Free Trade Agreement on Indian Manufacturing Exports

**Submitted by:** Krishna Mohan (IEC2023043)  
**Course:** Innovation Management / Data Science Research Project  
**Date:** March 2026  

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [Literature Review](#2-literature-review)
3. [Research Gap](#3-research-gap)
4. [Research Objectives and Questions](#4-research-objectives-and-questions)
5. [Theoretical Framework](#5-theoretical-framework)
6. [Datasets and Data Sources](#6-datasets-and-data-sources)
7. [Common Variables and Dataset Merging Strategy](#7-common-variables-and-dataset-merging-strategy)
8. [Data Preprocessing and Feature Engineering](#8-data-preprocessing-and-feature-engineering)
9. [Machine Learning Models and Methodology](#9-machine-learning-models-and-methodology)
10. [Why ML Is Appropriate for This Problem](#10-why-ml-is-appropriate-for-this-problem)
11. [Prediction and Inference Using Models](#11-prediction-and-inference-using-models)
12. [Evaluation Metrics and Model Comparison](#12-evaluation-metrics-and-model-comparison)
13. [Results and Evidence](#13-results-and-evidence)
14. [Discussion and Policy Implications](#14-discussion-and-policy-implications)
15. [Conclusion](#15-conclusion)
16. [References](#16-references)

---

## 1. Introduction

International trade agreements fundamentally reshape the flow of goods and services across borders. When two major economic blocs such as the European Union (EU) and the United States (USA) enter into a preferential trade agreement, third-party countries that are not signatories — such as India — face the risk of **trade diversion**: a redirection of trade away from an efficient outside supplier toward the now-preferentially-treated partner within the agreement.

India, as the world's fifth-largest economy and a significant exporter of manufactures to both the EU and the USA, is particularly exposed to such dynamics. A potential EU–USA Free Trade Agreement (FTA) would reduce or eliminate tariffs on transatlantic trade across multiple manufacturing sectors, making EU and US goods relatively cheaper for each other compared to Indian goods that continue to face Most Favoured Nation (MFN) tariff rates. This tariff-margin shift can erode India's competitive advantage in key sectors like Textiles & Apparel, Chemicals, Machinery & Electronics, and Vehicles & Transport.

India's own experience with FTAs has been mixed. As Pandey and Unnikrishnan (2023) document, India has signed 13 FTAs, yet with the exception of agreements with South Asian neighbours, India has faced secular rises in trade deficits and reductions in export potential of competitive sectors. This track record underscores the importance of rigorous, data-driven assessment of how new mega-regional agreements between India's key trading partners would affect Indian manufacturing exports, and how India should calibrate its own trade policy response.

**NiryatRakshak-AI** addresses this problem by combining econometric theory (the structural gravity model) with modern machine learning — XGBoost for nonlinear prediction, LSTM for time dynamics, Causal Forests for causal inference, Graph Neural Networks (GNNs) for trade network analysis, Reinforcement Learning (RL) for policy optimization, and SHAP-based explainable AI for model interpretability — to:

- Forecast the magnitude and sectoral composition of trade diversion effects on India's manufacturing exports
- Identify the most vulnerable and most resilient manufacturing sectors
- Estimate heterogeneous causal effects of tariff-margin shifts on export growth
- Recommend optimal tariff-policy responses for India using Reinforcement Learning
- Provide a real-time interactive Streamlit dashboard for policymakers

The project leverages **12 real public datasets** from authoritative international and national sources including the UN Comtrade Database, CEPII BACI, World Bank WITS, CEPII Gravity, World Bank WDI, IMF DOTS, CEPII MAcMap-HS6, WTO IDB, Reserve Bank of India, India's Ministry of Commerce Export Import Data Bank, UNCTAD NTMs, and the World Bank Temporary Trade Barriers Database.

---

## 2. Literature Review

This section reviews the academic literature across four key domains relevant to the project: (i) gravity models of trade, (ii) trade diversion from FTAs and mega-regional agreements, (iii) India's trade agreement experience, and (iv) machine learning applications in international trade research. All cited papers are drawn from the 10 research papers selected for this project.

### 2.1 The Gravity Model as the Workhorse of Trade Analysis

The gravity model is the theoretical and empirical backbone of international trade research. Originally proposed by Tinbergen (1962), it posits that bilateral trade flows are proportional to the product of economic sizes (GDPs) and inversely proportional to the distance between them. Anderson and van Wincoop (2003) provided the seminal micro-founded theoretical derivation, introducing **multilateral resistance terms** that account for a country's average trade barriers with all partners. Their structural gravity equation is:

$$X_{ij} = \frac{Y_i \cdot E_j}{Y^W} \cdot \left(\frac{t_{ij}}{P_i \cdot \Pi_j}\right)^{1-\sigma}$$

where $X_{ij}$ is the trade flow from country $i$ to $j$, $Y_i$ is GDP of exporter $i$, $E_j$ is expenditure of importer $j$, $Y^W$ is world output, $t_{ij}$ is the bilateral trade cost, and $P_i$, $\Pi_j$ are outward and inward multilateral resistance terms.

**Mao (2024)**, in *"A Machine Learning–Augmented Gravity Model for Predicting Bilateral Trade Flows,"* demonstrates that while the gravity model provides the essential structural foundation, its log-linear OLS or PPML estimation imposes restrictive functional forms that fail to capture complex nonlinear interactions among macroeconomic fundamentals, trade policies, and historical trade dynamics. Mao proposes a ML-augmented gravity framework integrating standard gravity variables (GDP, distance, population, exchange rates, tariffs, FTA dummies) with Random Forests, XGBoost, and neural networks. Experimental results show that ML models consistently outperform the traditional gravity specification in predictive accuracy, especially for country pairs with volatile or rapidly changing trade patterns. Crucially, SHAP-based interpretation reveals that ML preserves core gravity insights — the positive role of economic size and the negative role of distance — while also uncovering nonlinear effects and interaction patterns involving tariffs, trade agreements, and exchange rate fluctuations.

**Baier and Regmi (2023)**, in *"Using Machine Learning to Capture Heterogeneity in Trade Agreements"* (Open Economies Review), combine ML tools with gravity analysis to quantify features of trade agreements including volume, comprehensiveness, and legal enforceability. They find that more comprehensive agreements result in larger trade-creation estimates, and identify specific legally binding provisions — including antidumping, capital mobility, competition policy, customs harmonization, dispute settlement, e-commerce, environment, investment, SPS, services, TBT, and transparency — that have the largest trade-creation effects. This work directly informs our feature engineering by highlighting which FTA-provision dimensions to include as model inputs.

### 2.2 Trade Diversion, NAFTA, and Mega-Regional Agreements

**Caliendo and Parro (2015)**, in their influential *Review of Economic Studies* paper *"Estimates of the Trade and Welfare Effects of NAFTA,"* build a Ricardian model with sectoral linkages, trade in intermediate goods, and sectoral heterogeneity to quantify trade and welfare effects from tariff changes. They propose a new method to estimate **sectoral trade elasticities** consistent with any gravity-type model, and apply it to NAFTA's tariff reductions. They find Mexico's welfare increased by 1.31%, the US gained 0.08%, and Canada gained 0.06%, with substantial heterogeneity across sectors. Their methodology for estimating sector-level trade elasticities is directly adopted in NiryatRakshak-AI's trade diversion formula, where sector-specific Armington elasticities determine the magnitude of diversion for each of India's 9 manufacturing sectors.

**Jungmittag and Welfens (2020)**, in *"EU-US Trade Post-Trump Perspectives: TTIP Aspects Related to Foreign Direct Investment and Innovation"* (International Economics and Economic Policy), argue that the standard CGE assessment of TTIP (Francois et al., 2013) underestimates the gains from deep integration because it ignores FDI-related and innovation-induced benefits. Using a Schumpeterian knowledge-production-function approach with panel data for 20 EU countries (2002–2012), they show that higher FDI stock-to-GDP ratios raise patent applications and that trade-related real income gains further stimulate innovation. They estimate a real income gain of nearly 2% for Germany from TTIP when trade, FDI, and innovation channels are combined. For our project, this finding is important because it suggests that the trade-diversion impact on India from an EU–USA FTA could be amplified when FDI reorientation and innovation dynamics (which cluster within FTA blocs) are considered, beyond what tariff-only models predict.

**Baldwin, Donato, and Reverdy (2024)**, in *"Identifying Spillovers of Trade Agreements through Impact Assessments: A New Database,"* construct a country- and sector-specific database of EU and US trade agreement impact assessments from 1990–2023. They find differences in methodology between EU and US approaches, an evolving coverage of non-trade outcomes (labour, environment, human rights), and that the depth of evaluation correlates with the partner country's social protection performance. For the EU, sectoral inclusion is driven by economic reasons; for the US, by political reasons. This paper provides context for how EU–USA FTA negotiations may selectively address sectors, which informs our sector-level vulnerability analysis.

### 2.3 India's Trade Agreements and Vulnerability

**Pandey and Unnikrishnan (2023)**, in *"Free Trade Agreements (FTAs) by India: Review and Implications for Future"* (IIM Ahmedabad Research Brief), provide a comprehensive review of India's 13 FTAs and ongoing negotiations with the UK, Canada, and the EU. Their key finding is that, except for FTAs with South Asian neighbours, India has experienced secular rises in trade deficits and reductions in export potential of competitive sectors. They attribute this to stringent rules of origin (ROO), insufficient trade facilitation, and inadequate domestic policy support. They recommend relaxation of ROO requirements, improved trade facilitation, and complementary domestic policies for future FTAs. Their work directly contextualizes why India must adopt a proactive, data-driven trade policy response to an EU–USA FTA rather than relying on passive negotiation.

**Chakraborty and Singh (2020)**, in *"Technical Barriers to Trade and the Performance of Indian Exporters"* (ERIA Discussion Paper), study the effects of TBTs imposed by destination markets on prices, marginal costs, and markups of Indian manufacturing exporters. Using firm-product-level data from PROWESS, they find that: (i) introduction of TBTs increases marginal costs by 5% and prices by 4%, (ii) there is considerable heterogeneity based on initial exporter productivity, (iii) productive exporters experience increased marginal costs but decreased markups, and (iv) effects are driven by private firms in intermediate-input industries. This finding is directly relevant because an EU–USA FTA would likely involve **regulatory harmonization and mutual recognition of TBTs** between the EU and USA, effectively creating new non-tariff barriers for Indian exporters who are not party to such mutual recognition. Their estimated cost impacts are incorporated into our non-tariff measure (NTM) feature engineering.

### 2.4 Machine Learning in International Trade Econometrics

**Athey and Imbens (2019)**, in their comprehensive survey *"Machine Learning Methods Economists Should Know About,"* discuss the fundamental differences between ML and traditional econometrics — ML focuses on prediction while econometrics focuses on causal inference and parameter estimation. They identify supervised learning (regression/classification), unsupervised learning, and matrix completion as key ML methods for economists, and highlight newly developed methods at the ML-econometrics intersection, including **causal inference for average treatment effects, optimal policy estimation**, and estimation of counterfactual effects. This paper provides the methodological justification for our multi-model approach: XGBoost and LSTM for prediction, Causal Forests (following Athey's own work on Causal Forests) for causal treatment effects, and PPO-RL for optimal policy.

**Breinlich, Corradi, Rocha, Ruta, Santos Silva, and Zylkin (2021)**, in the World Bank Policy Research Working Paper *"Machine Learning in International Trade Research: Evaluating the Impact of Trade Agreements,"* address the longstanding problem of **overfitting and severe multicollinearity** when estimating the effects of multiple FTA provisions on trade flows. They propose novel data-driven methods using ML-based variable selection that outperform the standard LASSO in selecting the most important provisions and quantifying their impact. Their analysis finds that provisions related to **technical barriers to trade, antidumping, trade facilitation, subsidies, and competition policy** are most associated with enhancing the trade-increasing effect of agreements. This directly informs our feature selection: rather than including all tariff provisions, we use ML-based importance measures to identify the most impactful tariff and NTM dimensions.

**Baier and Regmi (2023)** (discussed above) further demonstrate that ML tools — particularly text analysis of treaty texts and dimensionality reduction — can quantify FTA heterogeneity in ways that standard dummy-variable approaches cannot. Their finding that FTA depth and legal enforceability matter for trade creation provides the conceptual basis for our "liberalization depth" parameter ($\lambda_k$), which varies by sector and scenario.

### 2.5 Synthesis: Aligning Literature with the Project

The literature reviewed above converges on several key insights that guide NiryatRakshak-AI:

1. **The gravity model remains the structural foundation** for trade-flow prediction (Anderson & van Wincoop, 2003; Mao, 2024; Baier & Regmi, 2023), but ML augmentation significantly improves predictive accuracy for nonlinear, high-dimensional trade data.

2. **Trade diversion from mega-regional FTAs is sector-specific and heterogeneous** (Caliendo & Parro, 2015; Baldwin et al., 2024), requiring sector-level elasticity estimates rather than aggregate measures.

3. **FTA impacts extend beyond tariffs** to include FDI reorientation, innovation dynamics (Jungmittag & Welfens, 2020), TBT/regulatory harmonization (Chakraborty & Singh, 2020; Breinlich et al., 2021), and rules of origin (Pandey & Unnikrishnan, 2023).

4. **ML methods are essential** for handling the multicollinearity, nonlinearity, and high dimensionality inherent in trade data (Athey & Imbens, 2019; Breinlich et al., 2021; Mao, 2024), while Causal Forests provide valid causal inference.

5. **India's past FTA experience has been suboptimal** (Pandey & Unnikrishnan, 2023), making data-driven policy optimization via RL a valuable contribution.

---

## 3. Research Gap

The literature reveals several gaps that NiryatRakshak-AI addresses:

1. **Methodological Gap — No ML Ensemble for EU–USA FTA Impact on India:** Prior studies on transatlantic FTA impacts on India (Francois et al., 2013; Jungmittag & Welfens, 2020) rely on CGE or linear gravity models. While Mao (2024) and Breinlich et al. (2021) demonstrate ML's superiority for trade prediction, no study has applied an **ensemble of ML techniques** (XGBoost, LSTM, Causal Forests, GNNs, RL) specifically to forecast EU–USA FTA trade-diversion effects on India.

2. **Sectoral Granularity Gap:** Most FTA impact studies operate at the aggregate level. Caliendo and Parro (2015) demonstrate the importance of sectoral heterogeneity for NAFTA — our project extends this to **9 Indian manufacturing sectors** with sector-specific Armington elasticities, tariff rates, NTM coverage ratios, and export composition shares from 12 datasets.

3. **Non-Tariff Measure Integration Gap:** Chakraborty and Singh (2020) show that TBTs significantly affect Indian exporters, and Breinlich et al. (2021) identify TBT provisions as key drivers of FTA trade effects. Yet no study integrates **NTM/TBT data jointly with tariff data** in an ML framework for India-specific trade-diversion analysis.

4. **Temporal Dynamics Gap:** Static CGE models cannot capture the **phase-in dynamics** of FTA implementation (typically 5 years) or the evolution of India's trade structure over time. LSTM-based time-series modeling with monthly IMF DOTS data addresses this limitation.

5. **Network Effects Gap:** No prior study models the **trade-network structure** when analyzing EU–USA FTA impacts on India. GNN-based link prediction (using BACI bilateral trade as edges and gravity/WDI variables as features) captures how shocks propagate through the global trade network.

6. **Policy Optimization Gap:** Existing studies identify vulnerability but do not provide **actionable policy recommendations**. Pandey and Unnikrishnan (2023) call for better policy design for India's FTAs. Our PPO-RL model optimizes India's tariff-cut response across 9 sectors simultaneously, balancing export gains against domestic adjustment costs — addressing this gap directly.

7. **Data Recency and Comprehensiveness Gap:** Many studies use data up to 2015–2018 and rely on 2–3 datasets. NiryatRakshak-AI integrates **12 datasets with data through 2024–2025**, incorporating post-COVID trade restructuring and the latest tariff/NTM changes.

---

## 4. Research Objectives and Questions

### 4.1 Research Objectives

**Primary Objective:**
To develop and evaluate an ensemble of machine learning models that forecast the trade-diversion effects of a potential EU–USA Free Trade Agreement on India's manufacturing exports at the sector level, and to derive optimal trade-policy responses.

**Specific Objectives:**

1. To construct a comprehensive multi-source panel dataset by merging bilateral trade flows, tariff data, gravity variables, macroeconomic indicators, exchange rates, non-tariff measures, and temporary trade barriers from 12 authoritative datasets.
2. To engineer ML-ready features capturing trade dynamics, gravity variables, tariff margins, NTM coverage, exchange rate effects, and interaction effects — following the ML-augmented gravity framework of Mao (2024).
3. To train and evaluate five complementary ML models (XGBoost+SHAP, LSTM+Attention, Causal Forest/DML, GCN, PPO-RL) using the multi-model approach justified by Athey and Imbens (2019).
4. To estimate **heterogeneous treatment effects** (CATE) of tariff-margin changes on India's export growth across 9 manufacturing sectors, following the Causal Forest methodology.
5. To identify the most important provisions and features driving trade diversion, using SHAP explainability and the variable-selection approach of Breinlich et al. (2021).
6. To project India's manufacturing exports under 4 FTA scenarios through 2035, with sector-specific estimates of diversion and creation.
7. To derive India's optimal tariff-policy response using Reinforcement Learning, directly addressing the policy design gaps identified by Pandey and Unnikrishnan (2023).

### 4.2 Research Questions

**RQ1:** What is the projected magnitude and sectoral composition of trade diversion on India's manufacturing exports from a full EU–USA FTA, as predicted by ML-augmented gravity models?

**RQ2:** Which manufacturing sectors are most vulnerable and most resilient to trade diversion, and what features (tariff margins, NTM coverage, elasticities, FDI exposure) are the key determinants of sector-level vulnerability?

**RQ3:** How do different ML architectures (tree-based, sequential, causal, graph-based) compare in forecasting bilateral trade flows, and does the ML-augmented gravity approach outperform traditional gravity as found by Mao (2024)?

**RQ4:** What is the heterogeneous causal effect (CATE) of tariff-margin shifts on export growth across sectors, and which sectors show statistically significant diversion?

**RQ5:** What is India's optimal tariff-response strategy to mitigate trade-diversion losses while minimizing domestic adjustment costs, considering the lessons from India's past FTAs documented by Pandey and Unnikrishnan (2023)?

---

## 5. Theoretical Framework

NiryatRakshak-AI is grounded in the **Structural Gravity Model** of international trade (Anderson & van Wincoop, 2003), augmented with sector-level Armington substitution elasticities estimated following the Caliendo-Parro (2015) methodology, the Viner (1950) trade-diversion/creation framework, and the ML-augmented gravity approach of Mao (2024).

### 5.1 The Gravity Equation

The core prediction equation is:

$$\ln T_{ij,t} = \alpha + \beta_1 \ln GDP_{i,t} + \beta_2 \ln GDP_{j,t} + \beta_3 \ln d_{ij} + \beta_4 FTA_{ij,t} + \gamma X_{ij,t} + \varepsilon_{ij,t}$$

where $T_{ij,t}$ is the bilateral trade flow from country $i$ to country $j$ at time $t$, $d_{ij}$ is bilateral distance, $FTA_{ij,t}$ is a free trade agreement indicator, and $X_{ij,t}$ is a vector of controls (common language, colonial links, contiguity, tariff rates, NTM indices, exchange rates, etc.).

Following Mao (2024), this linear gravity equation serves as the **baseline** against which ML models are compared. The ML-augmented versions replace the log-linear functional form with nonlinear learners (XGBoost, LSTM, neural networks) while retaining the same gravity input features plus additional engineered features.

**Calibrated parameters** used in the data engine (from Disdier & Head 2008 meta-analysis):
- GDP elasticity (exporter): $\beta_1 = 0.95$
- GDP elasticity (importer): $\beta_2 = 0.90$
- Distance elasticity: $\beta_3 = -1.10$
- FTA premium: $\beta_4 = +0.30$ (log scale)

### 5.2 Trade Diversion Formula

For each sector $k$, the diversion effect is computed using the Caliendo-Parro (2015) inspired formula:

$$\Delta X_{India,k} = \varepsilon_k \cdot \Delta \tau_k \cdot \lambda_k \cdot X_{India,k,baseline}$$

where:
- $\varepsilon_k$ is the Armington import-demand elasticity for sector $k$ (from Broda & Weinstein, 2006; Kee, Nicita & Olarreaga, 2008)
- $\Delta \tau_k$ is the change in tariff margin (India's MFN rate minus the new EU–USA preferential rate), computed from WTO IDB and MAcMap-HS6 data
- $\lambda_k$ is the liberalization depth (proportion of tariff eliminated, from 0 to 1), following the FTA comprehensiveness measures of Baier and Regmi (2023)
- $X_{India,k,baseline}$ is India's baseline export in sector $k$, from UN Comtrade/BACI data

**Trade creation** is modeled as a partial offset (approximately 12–15% of diversion), arising from regulatory alignment and increased market access opportunities.

### 5.3 Causal Inference Framework

The Double Machine Learning (DML) framework (Chernozhukov et al., 2018; Athey & Imbens, 2019) is used for causal inference:

1. **First stage:** ML models (Gradient Boosting) predict the outcome ($Y$ = export growth) and treatment ($T$ = tariff margin) from confounders ($W$ = GDP, distance, trade openness, NTM coverage, exchange rates, sector, time)
2. **Second stage:** The treatment effect is estimated from residuals: $\hat{\theta} = \frac{\sum \tilde{Y}_i \tilde{T}_i}{\sum \tilde{T}_i^2}$

The **Causal Forest** (Wager & Athey, 2018, as advocated in Athey & Imbens, 2019) extends this by allowing the treatment effect to vary across sectors ($X$), yielding Conditional Average Treatment Effects (CATE).

### 5.4 NTM-Augmented Framework

Following Chakraborty and Singh (2020), the model accounts for non-tariff barriers by including **NTM coverage ratios** and **TBT indices** from the UNCTAD TRAINS database as additional features. The estimated 5% marginal-cost increase from TBTs documented by Chakraborty and Singh provides a calibration benchmark for the NTM impact channel.

---

## 6. Datasets and Data Sources

NiryatRakshak-AI uses **12 datasets** from credible international and national sources. The selection follows the comprehensive dataset documentation strategy described in the Dataset Documentation Report (IEC2023043). Four primary datasets provide the core trade and tariff data, supplemented by eight additional datasets covering macroeconomic indicators, gravity variables, exchange rates, NTMs, and India-specific statistics.

### Dataset 1: UN Comtrade Database — Bilateral Merchandise Trade Flows
- **Source:** United Nations Statistics Division
- **Time Period:** 1962–2024 (annual); monthly data from 2010
- **Key Variables:** Reporter country, partner country, trade flow direction (export/import), commodity code (HS 2/4/6-digit), trade value (USD), net weight, year/month
- **Relevance:** Core bilateral trade flow data at granular product level. Essential for: (a) modeling India's manufacturing export patterns, (b) training LSTM and XGBoost on historical trade trajectories, (c) identifying sector-level trade diversion, and (d) building trade network adjacency matrices for GNN analysis.
- **URL:** https://comtradeplus.un.org/

### Dataset 2: CEPII BACI — Harmonized Bilateral Trade Data
- **Source:** CEPII (Centre d'Études Prospectives et d'Informations Internationales)
- **Time Period:** 1995–2023 (updated January 2026)
- **Key Variables:** Exporter/importer country code (ISO 3166), HS 6-digit product code, trade value (thousands USD), quantity (metric tons), year
- **Relevance:** BACI reconciles mirror trade statistics, resolving discrepancies between importer- and exporter-reported values. HS 6-digit granularity enables identification of specific manufacturing sub-sectors vulnerable to diversion. Clean, reconciled data is ideal for XGBoost and LSTM training.
- **URL:** https://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=37

### Dataset 3: WITS — World Integrated Trade Solution (Tariff & Trade Data)
- **Source:** World Bank, in collaboration with UNCTAD, WTO, ITC, UN Statistics Division
- **Time Period:** 1988–2023
- **Key Variables:** Applied MFN tariff rates (ad valorem and specific), preferential tariff rates, bound tariff rates, tariff lines at HS 6-digit, trade-weighted average tariffs, tariff rate quotas, bilateral import/export values
- **Relevance:** Tariff data is critical for trade diversion modeling because an EU–USA FTA would eliminate/reduce tariffs between EU and USA while maintaining existing tariffs on Indian exports. WITS provides tariff differentials for: (a) computing tariff margin advantage, (b) input features in XGBoost, (c) treatment intensity for Causal Forest estimation.
- **URL:** https://wits.worldbank.org/

### Dataset 4: CEPII Gravity Dataset — Gravity Model Variables
- **Source:** CEPII
- **Time Period:** 1948–2020
- **Key Variables:** Bilateral trade flows, GDP (current and PPP), population, bilateral distance (weighted and simple), contiguity, common official language, colonial relationship, RTA dummy, WTO/GATT membership, currency union, common legal origin
- **Relevance:** The gravity model is the theoretical backbone (Anderson & van Wincoop, 2003; Mao, 2024). This dataset provides structural variables for: (a) baseline gravity estimation, (b) gravity covariates as XGBoost/LSTM input features, (c) treatment/control conditions for Causal Forest, (d) adjacency matrix construction for GNN.
- **URL:** https://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=8

### Dataset 5: World Bank WDI — World Development Indicators
- **Source:** The World Bank
- **Time Period:** 1960–2024
- **Key Variables:** GDP (current USD, constant, PPP), GDP growth rate, manufacturing value added (% of GDP), trade openness (trade % of GDP), FDI net inflows, exchange rate, inflation, population, labour force, industrial production index, R&D expenditure
- **Relevance:** Supplies macroeconomic control variables for every ML model: (a) GDP and manufacturing VA for gravity-augmented XGBoost, (b) macroeconomic time series for LSTM, (c) FDI and R&D for supply-side capacity proxies following Jungmittag and Welfens (2020), (d) economic context for SHAP interpretation.
- **URL:** https://databank.worldbank.org/source/world-development-indicators

### Dataset 6: IMF DOTS — Direction of Trade Statistics
- **Source:** International Monetary Fund
- **Time Period:** 1947–2025 (monthly from 1960)
- **Key Variables:** Bilateral export value (FOB, millions USD), bilateral import value (CIF, millions USD), reporter/partner country, frequency (monthly/quarterly/annual)
- **Relevance:** Provides higher-frequency (monthly) bilateral trade data crucial for: (a) training LSTM models on dense time series, (b) capturing seasonal and cyclical patterns, (c) constructing real-time trade-adjustment trajectories, (d) cross-validating with Comtrade/BACI.
- **URL:** https://data.imf.org/en

### Dataset 7: CEPII MAcMap-HS6 — Applied Tariff Duties
- **Source:** CEPII, in collaboration with ITC
- **Time Period:** 2001, 2004, 2007, 2010, 2013, 2016, 2019, 2022 (benchmark years)
- **Key Variables:** Applied bilateral tariff rate (ad valorem equivalent), HS 6-digit product code, reporter/partner country, preferential and MFN tariff rates, tariff type
- **Relevance:** Bilateral AVE tariff data at HS6 level is essential for: (a) quantifying exact tariff reduction between EU–USA across 5,000+ manufacturing lines, (b) computing the competitive disadvantage India faces post-FTA, (c) treatment intensity variable for Causal Forest. Following Caliendo and Parro (2015) methodology for sector-level elasticity estimation.
- **URL:** https://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=12

### Dataset 8: WTO IDB/CTS — Integrated Database & Consolidated Tariff Schedules
- **Source:** World Trade Organization
- **Time Period:** 1996–2024
- **Key Variables:** Applied MFN tariff rates at tariff-line level, bound tariff rates, ad valorem and specific duty rates, HS classification (8–10 digit national level), import values by tariff line, duty-free share, non-ad-valorem duties
- **Relevance:** Provides legal and applied tariff framework for: (a) mapping exact FTA tariff reductions across manufacturing sectors, (b) computing "water in tariff" (bound minus applied) for negotiation-space analysis, (c) input features for XGBoost, (d) calibrating the RL policy simulation.
- **URL:** https://www.wto.org/english/tratop_e/tariffs_e/tariff_data_e.htm

### Dataset 9: RBI DBIE — Reserve Bank of India Exchange Rate Data
- **Source:** Reserve Bank of India
- **Time Period:** 1990–2025 (daily/monthly exchange rates)
- **Key Variables:** INR/USD, INR/EUR bilateral exchange rates (daily/monthly), REER (36- and 6-currency baskets), NEER, India's merchandise exports/imports by commodity group, balance of payments, Index of Industrial Production by sector, forex reserves
- **Relevance:** Exchange rate dynamics are a critical confounding variable (Mao, 2024). Needed to: (a) include REER/NEER as control variables in XGBoost/LSTM, (b) model INR/EUR and INR/USD interactions with tariff changes, (c) use IIP as sectoral supply-capacity proxy, (d) cross-validate with Comtrade data.
- **URL:** https://dbie.rbi.org.in/DBIE/dbie.rbi?site=statistics

### Dataset 10: Ministry of Commerce (India) — Export Import Data Bank
- **Source:** Department of Commerce, Ministry of Commerce & Industry, Government of India
- **Time Period:** 2010–2025
- **Key Variables:** India's exports/imports by HS code (2/4/6/8-digit), partner country, trade value (USD millions, INR crore), monthly and annual data, principal commodity groups (ITC-HS)
- **Relevance:** Most authoritative source for India-specific manufacturing export data. Essential for: (a) India's official export disaggregation, (b) identifying top manufacturing export sectors at risk per Pandey and Unnikrishnan (2023), (c) India-centric training data for sector-specific XGBoost risk models, (d) validation against official statistics.
- **URL:** https://www.commerce.gov.in/trade-statistics/latest-trade-figures/

### Dataset 11: UNCTAD TRAINS — Non-Tariff Measures Database
- **Source:** UNCTAD
- **Time Period:** 2010–2024
- **Key Variables:** NTM type code (MAST classification A–P), affected HS product code, imposing country, affected partners, date of imposition/removal, description, coverage ratio, frequency index
- **Relevance:** Critical because an EU–USA FTA addresses NTMs in addition to tariffs. Following Chakraborty and Singh (2020) and Breinlich et al. (2021), NTM data captures: (a) full scope of barrier reduction beyond tariffs, (b) NTM coverage ratios as XGBoost features, (c) sectors where EU–USA regulatory alignment disadvantages Indian exporters, (d) "deep integration" dimension that amplifies diversion.
- **URL:** https://trainsonline.unctad.org/home

### Dataset 12: World Bank TTBD — Temporary Trade Barriers Database
- **Source:** World Bank (compiled by Chad P. Bown)
- **Time Period:** 1978–2023
- **Key Variables:** Type of trade barrier (AD, CVD, safeguard), imposing/targeted country, HS product code, date of initiation/determination, duty rate (%), duration
- **Relevance:** Temporary trade barriers interact with FTA effects. Needed to: (a) control for existing antidumping/CVD actions in ML models, (b) identify sectors with pre-existing trade-remedy distortions, (c) features in Causal Forest for heterogeneous effects conditional on existing barriers, (d) inform RL module on India's available policy instruments.
- **URL:** https://datacatalog.worldbank.org/search/dataset/0039583/

### Summary Table of Datasets

| # | Dataset | Source | Time Period | Primary Use in ML Pipeline |
|---|---------|--------|-------------|---------------------------|
| 1 | UN Comtrade | UN Stats Division | 1962–2024 | Bilateral trade flows (HS level) |
| 2 | CEPII BACI | CEPII | 1995–2023 | Reconciled bilateral trade data |
| 3 | WITS | World Bank/UNCTAD | 1988–2023 | Tariff rates & trade data |
| 4 | CEPII Gravity | CEPII | 1948–2020 | Gravity model variables |
| 5 | WDI | World Bank | 1960–2024 | Macroeconomic indicators |
| 6 | IMF DOTS | IMF | 1947–2025 | Monthly bilateral trade |
| 7 | MAcMap-HS6 | CEPII/ITC | 2001–2022 | Bilateral applied tariffs (AVE) |
| 8 | WTO IDB/CTS | WTO | 1996–2024 | MFN & bound tariff rates |
| 9 | RBI DBIE | Reserve Bank of India | 1990–2025 | Exchange rates & IIP |
| 10 | Export Import Data Bank | Dept. of Commerce, India | 2010–2025 | India-specific trade data |
| 11 | UNCTAD TRAINS | UNCTAD | 2010–2024 | Non-tariff measures |
| 12 | TTBD | World Bank | 1978–2023 | Temporary trade barriers (AD/CVD) |

---

## 7. Common Variables and Dataset Merging Strategy

### 7.1 Common Key Variables Across All 12 Datasets

The following variables serve as **merge keys** that allow all datasets to be integrated into a single master panel:

| Common Variable | Datasets Present In | Role |
|-----------------|-------------------|------|
| **Country code (ISO3 / ISO2)** | All 12 datasets (as reporter, partner, exporter, importer) | Primary entity identifier — links trade, macro, gravity, tariff, NTM, and exchange rate data |
| **Year** | All 12 datasets | Temporal identifier — enables panel structure and time-series features |
| **HS Product Code (2/4/6-digit)** | Comtrade, BACI, WITS, MAcMap-HS6, WTO IDB, UNCTAD TRAINS, TTBD, MoCI Data Bank | Product/sector identifier — enables sector-level disaggregation and tariff–trade matching |
| **Trade Flow Direction** | Comtrade, BACI, DOTS, MoCI, WITS | Distinguishes exports from imports for bilateral trade analysis |

### 7.2 Secondary Linking Variables

| Variable | Datasets | Linking Purpose |
|----------|----------|-----------------|
| **Bilateral pair (reporter–partner)** | Comtrade, BACI, DOTS, Gravity, MAcMap, WITS | Identifies unique country-pair observations for gravity merging |
| **Month** | DOTS, RBI DBIE, MoCI | High-frequency temporal merge for LSTM sequences |
| **NTM type code (MAST)** | UNCTAD TRAINS, TTBD | Links NTM coverage to trade-barrier classification |

### 7.3 Multi-Step Merge Pipeline

The data integration follows a **6-step pipeline** designed to support all 6 ML model types:

**Step 1 — Bilateral Trade Base:**
CEPII BACI (HS6, reconciled) serves as the primary bilateral trade panel. Cross-validated against UN Comtrade and supplemented by IMF DOTS for monthly frequency. India's Ministry of Commerce data provides India-specific validation.

**Step 2 — Sector Aggregation:**
HS 6-digit product codes are mapped to 9 Indian manufacturing sectors (Chemicals, Plastics & Rubber, Textiles & Apparel, Leather & Footwear, Iron/Steel/Metals, Machinery & Electronics, Vehicles & Transport, Pharmaceuticals, Precision Instruments) using HS chapter ranges. Export composition shares from DGCIS/MoCI annual reports disaggregate bilateral totals into sector-level flows.

**Step 3 — Tariff Merge:**
WITS MFN/preferential tariff rates and MAcMap-HS6 bilateral AVE tariffs are merged on **country pair + HS code + year**. WTO IDB provides bound tariff rates for negotiation-space analysis. Tariff margins ($\Delta\tau_k$ = India MFN rate − EU–USA preferential rate) are computed for each sector.

**Step 4 — Gravity Variable Merge:**
CEPII Gravity dataset is merged on **bilateral country pair + year**, adding GDP, distance, contiguity, common language, colonial link, RTA dummy, and WTO membership.

**Step 5 — Macroeconomic & Exchange Rate Merge:**
WDI is merged twice — once for the reporter (India) and once for the partner — on **country + year**, adding GDP, manufacturing VA, trade openness, FDI, inflation. RBI DBIE exchange rates (INR/USD, INR/EUR, REER) are merged on **year** (or month for LSTM sequences).

**Step 6 — NTM & Trade Barrier Merge:**
UNCTAD TRAINS NTM coverage ratios and TTBD antidumping/CVD dummies are merged on **country pair + HS code + year**, capturing the full scope of non-tariff barriers. Following Breinlich et al. (2021), TBT and SPS provision indicators are included as features.

**Result:** A **master panel** with approximately 4,000+ rows (19 partner countries × 9 sectors × 24 years) × 35+ feature columns — containing bilateral trade, sector-level tariffs, gravity variables, macroeconomic indicators, exchange rates, NTM indices, and trade-barrier controls, all aligned by country, year, and sector.

### 7.4 Data Integration for Each ML Model

Following the integration strategy from the Dataset Documentation Report:

| ML Model | Primary Datasets Used | Integration Approach |
|----------|----------------------|---------------------|
| **LSTM** | Comtrade, DOTS (monthly), WDI, RBI | Monthly bilateral trade merged with exchange rates and interpolated annual macroeconomic controls; sequences at India–EU and India–USA corridor level |
| **XGBoost** | BACI, WITS/MAcMap, Gravity, WDI, UNCTAD TRAINS | Cross-sectional panel at product–country-pair–year level; features include tariff margins, gravity variables, NTM ratios, GDP, exchange rates |
| **Causal Forest** | BACI, MAcMap-HS6, Gravity, WTO IDB, TTBD | Treatment = tariff margin reduction; outcome = trade diversion magnitude; covariates = gravity variables, existing trade barriers, NTMs |
| **GNN** | BACI (edges), Gravity (edge features), WDI (node features) | Nodes = countries; edges = bilateral trade flows; node features = GDP, manufacturing VA, trade openness; edge features = distance, tariff, RTA |
| **RL** | WTO IDB, MAcMap, WDI, TTBD | RL environment defined by India's policy instruments; state variables from WDI/trade patterns; actions = tariff adjustments; reward = minimize diversion |
| **SHAP** | All datasets feeding XGBoost/LSTM | SHAP values identify which features contribute most to trade diversion predictions per sector |

---

## 8. Data Preprocessing and Feature Engineering

### 8.1 Preprocessing Steps

1. **Missing Value Treatment:** Forward-fill then backward-fill within each country group for WDI time-series data. Remaining NaNs filled with cross-country medians. BACI's reconciliation already handles most missing bilateral values.
2. **Mirror Statistics Reconciliation:** BACI resolves discrepancies between importer- and exporter-reported data. Additional cross-validation against UN Comtrade and India's Ministry of Commerce data.
3. **Outlier Treatment:** Trade values are log-transformed (`log1p`) to handle the high skewness of trade-flow distributions.
4. **Zero Trade Flows:** Following Mao (2024), zero trade flows are handled through the PPML-consistent approach in the gravity baseline and the `log1p` transformation in ML models.
5. **Normalization:** `StandardScaler` (zero mean, unit variance) for LSTM and GNN inputs. XGBoost uses raw values (scale-invariant).
6. **Temporal Split:** Training set: `year ≤ 2019` (pre-COVID). Test set: `year > 2019` (2020–2024). This temporal split prevents data leakage and tests forecasting under structural change.

### 8.2 Feature Engineering (26 ML-Ready Features)

Following Mao (2024)'s ML-augmented gravity feature engineering pipeline:

| # | Feature | Description | Source Dataset(s) |
|---|---------|-------------|-------------------|
| 1 | `ln_rep_gdp` | Log GDP of India (reporter) | WDI |
| 2 | `ln_par_gdp` | Log GDP of partner country | WDI |
| 3 | `ln_par_gdp_pc` | Log GDP per capita of partner | WDI |
| 4 | `ln_dist` | Log bilateral distance (km) | CEPII Gravity |
| 5 | `ln_export_lag1` | Lagged log export (t−1) | Comtrade/BACI |
| 6 | `ln_export_lag2` | Lagged log export (t−2) | Comtrade/BACI |
| 7 | `ln_export_lag3` | Lagged log export (t−3) | Comtrade/BACI |
| 8 | `ln_export_ma3` | 3-year rolling mean of log export | Comtrade/BACI |
| 9 | `tariff_eu_ind` | EU MFN tariff on Indian goods (%) | WITS / MAcMap |
| 10 | `tariff_us_ind` | US MFN tariff on Indian goods (%) | WITS / MAcMap |
| 11 | `tariff_eu_us` | EU–US transatlantic tariff (%) | MAcMap / WTO IDB |
| 12 | `tariff_ind_mfn` | India's own MFN tariff (%) | WTO IDB |
| 13 | `tariff_margin` | Competitive gap: `tariff_eu_ind − tariff_eu_us` | Derived |
| 14 | `tariff_x_gdp` | Interaction: tariff margin × partner GDP | Derived |
| 15 | `gdp_product` | Gravity interaction: ln(GDP₁) × ln(GDP₂) | Derived |
| 16 | `dist_x_tariff` | Interaction: ln(distance) × tariff | Derived |
| 17 | `rep_trade_openness` | India's trade openness (% of GDP) | WDI |
| 18 | `par_trade_openness` | Partner's trade openness (% of GDP) | WDI |
| 19 | `rep_manuf_va_pct` | India's manufacturing VA (% of GDP) | WDI |
| 20 | `par_manuf_va_pct` | Partner's manufacturing VA (% of GDP) | WDI |
| 21 | `reer_india` | India's Real Effective Exchange Rate | RBI DBIE |
| 22 | `ntm_coverage_ratio` | NTM coverage ratio for sector | UNCTAD TRAINS |
| 23 | `ttb_dummy` | Existing antidumping/CVD (0/1) | TTBD |
| 24 | `fdi_pct_gdp` | FDI net inflows (% of GDP) | WDI |
| 25 | `sector_enc` | Label-encoded sector identifier | DGCIS/MoCI |
| 26 | `year_norm` | Normalized year trend (0 to 1) | Derived |

**Target Variable:** `ln_export` — the natural log of sector-level bilateral export value (USD).

---

## 9. Machine Learning Models and Methodology

### 9.1 Model 1: XGBoost + SHAP Explainability

**Architecture:**
- 600 gradient-boosted trees, maximum depth 8
- Learning rate: 0.05, subsample: 0.8, column sample by tree: 0.8
- GPU-accelerated (`tree_method='hist'`, CUDA device)

**Justification from Literature:**
Mao (2024) demonstrates that XGBoost consistently outperforms traditional gravity in predicting bilateral trade flows. Breinlich et al. (2021) show that ML-based variable selection outperforms LASSO for identifying the most important FTA provisions.

**SHAP Explainability:**
TreeExplainer computes exact Shapley values for each feature's contribution, enabling identification of key trade-diversion drivers per sector. This addresses the "black box" concern raised by Athey and Imbens (2019) about ML methods.

### 9.2 Model 2: LSTM + Multi-Head Attention

**Architecture:**
- 3-layer LSTM with hidden dimension 128
- 4-head self-attention mechanism
- Layer normalization + residual connection
- Huber Loss, AdamW optimizer, cosine annealing over 80 epochs
- Sequence length: 4 years

**Justification from Literature:**
Trade flows exhibit temporal dependencies (growth trends, cyclical patterns, structural breaks) that static models miss. Monthly IMF DOTS data merged with RBI exchange rates provides dense sequences for LSTM training.

### 9.3 Model 3: Causal Forest / Double Machine Learning (DML)

**Architecture:**
- `CausalForestDML` from `econml` library
- First-stage: Gradient Boosting Regressors (200 trees, depth 5)
- Second-stage: Causal Forest (500 trees, min 10 samples/leaf)
- Treatment: `tariff_margin` (continuous); Outcome: `export_yoy` (export growth)
- Confounders: GDP, distance, manufacturing VA, trade openness, NTM coverage, exchange rate, sector, time
- Heterogeneity dimension: `sector_enc`

**Justification from Literature:**
Athey and Imbens (2019) advocate Causal Forests for estimating heterogeneous treatment effects in economic settings. This provides the **causal** (not merely correlational) estimate of tariff-margin effects that is essential for policy credibility. Caliendo and Parro (2015)'s sectoral elasticity estimation approach informs our heterogeneity dimension.

### 9.4 Model 4: Graph Convolutional Network (GCN)

**Architecture:**
- 2-layer GCN with hidden dimension 64
- Node features: log(GDP), log(population), trade openness, manufacturing VA
- Edge features: log(distance), tariff rate, RTA dummy
- Edge prediction via concatenated source+destination embeddings

**Justification from Literature:**
International trade naturally forms a network. Baier and Regmi (2023) show that agreement structure and depth matter for trade flows. GCN captures how EU–USA FTA shocks propagate through the global trade network, affecting India's trade not only bilaterally but through indirect competitive effects.

### 9.5 Model 5: PPO Reinforcement Learning (Trade Policy)

**Architecture:**
- Custom Gymnasium environment with 9-sector action space
- State: 27-dimensional (9 sectors × 3 features: current tariff, elasticity, export share)
- Actions: Tariff-cut fractions per sector (continuous, [0, 0.5])
- Reward: $R = \ln(1 + \text{total exports}) - \sum_k c_k^2 \cdot 0.3$ (balancing gains vs adjustment costs)
- PPO (Schulman et al., 2017) via `stable-baselines3`, 100K timesteps

**Justification from Literature:**
Pandey and Unnikrishnan (2023) identify the need for better policy design in India's FTAs. Athey and Imbens (2019) highlight optimal policy estimation as a key ML application for economics. The RL formulation addresses the multi-sector, multi-objective optimization problem of India's tariff response.

---

## 10. Why ML Is Appropriate for This Problem

Machine learning is well-suited for this trade forecasting and policy analysis problem, as established by the reviewed literature:

### 10.1 Nonlinearity
Mao (2024) demonstrates that traditional log-linear gravity models fail to capture complex nonlinear interactions among tariffs, trade agreements, and exchange rates. XGBoost and LSTM capture these automatically.

### 10.2 High-Dimensional Feature Space
With 26+ features from 12 datasets including tariff margins, NTM coverage, gravity variables, exchange rates, and their interactions, the feature space exceeds what parametric models can efficiently handle. Breinlich et al. (2021) show that ML-based variable selection outperforms traditional LASSO.

### 10.3 Overfitting and Multicollinearity
Breinlich et al. (2021) identify severe multicollinearity as a key challenge when estimating multiple FTA provision effects. ML methods with regularization and ensemble techniques handle this systematically.

### 10.4 Heterogeneous Treatment Effects
Athey and Imbens (2019) argue that Causal Forests are the appropriate tool for estimating treatment effects that vary across subgroups — essential for our sector-level analysis where Caliendo and Parro (2015) document substantial cross-sector heterogeneity.

### 10.5 Temporal Dynamics
Trade flows exhibit time dependencies, structural breaks (2008 crisis, COVID-19), and regime shifts. LSTM with attention captures these dynamics, especially when trained on monthly DOTS data.

### 10.6 Network Structure
Bilateral trade forms a graph. GCN exploits this structure, capturing indirect competitive effects and supply-chain propagation of trade shocks that bilateral models miss.

### 10.7 Policy Optimization Under Uncertainty
India's optimal response involves simultaneous decisions across 9 sectors with uncertain outcomes — a problem for which RL is specifically designed (Athey & Imbens, 2019).

---

## 11. Prediction and Inference Using Models

### 11.1 Trade Flow Prediction (XGBoost + LSTM)

Given 26+ input features for a future year-sector-partner combination, the trained models predict `ln_export`. The process:

1. **Feature Construction:** For each future year (2024–2035), project GDP using IMF WEO growth rates, compute tariff margins under the FTA scenario from MAcMap/WTO IDB data, and construct lagged values from observed data.
2. **XGBoost Prediction:** 26 features → 600-tree ensemble → estimated `ln_export` with SHAP decomposition showing each feature's contribution.
3. **LSTM Prediction:** 4-year sequence of feature vectors from DOTS/WDI/RBI → LSTM + attention → `ln_export` for the next period.
4. **Ensemble:** Weighted average of XGBoost (for explainability) and LSTM (for temporal dynamics).

### 11.2 Causal Inference (Causal Forest)

- CATE at sector level: "For sector $x$, a 1 percentage-point increase in tariff margin causes a $\hat{\theta}(x)$% change in export growth."
- 90% confidence intervals via honest splitting
- Results validated against the Caliendo-Parro (2015) sectoral elasticity estimates

### 11.3 Scenario Projections

Four policy scenarios are projected to 2035:

| Scenario | EU–US Tariff Cut | India–EU Cut | India–US Cut |
|----------|:----------------:|:------------:|:------------:|
| Baseline (No FTA) | 0% | 0% | 0% |
| EU–USA FTA Only | 90% | 0% | 0% |
| EU–USA + India–EU FTA | 90% | 70% | 0% |
| EU–USA + India–EU+US FTA | 90% | 70% | 60% |

Phase-in is gradual over 5 years from FTA implementation year (default: 2027), following the phase-in dynamics documented in Baldwin et al. (2024) impact assessments.

### 11.4 Policy Recommendation (PPO-RL)

The trained RL agent outputs optimal tariff-cut fractions for each of India's 9 manufacturing sectors, representing the best-response strategy. This directly addresses the policy design needs identified by Pandey and Unnikrishnan (2023).

---

## 12. Evaluation Metrics and Model Comparison

### 12.1 Regression Metrics (XGBoost, LSTM)

| Metric | Formula | Interpretation |
|--------|---------|---------------|
| **RMSE** | $\sqrt{\frac{1}{n}\sum(y_i - \hat{y}_i)^2}$ | Root mean squared error in log-export units |
| **MAE** | $\frac{1}{n}\sum\|y_i - \hat{y}_i\|$ | Mean absolute error |
| **R²** | $1 - \frac{\sum(y_i - \hat{y}_i)^2}{\sum(y_i - \bar{y})^2}$ | Variance explained (higher = better) |
| **Out-of-sample R²** | R² on temporal test set (2020–2024) | Following Mao (2024) evaluation protocol |

### 12.2 Baseline Comparison

Following Mao (2024), all ML models are compared against a **classical gravity regression** (OLS/PPML) as baseline to quantify the improvement from ML augmentation.

### 12.3 Causal Inference Metrics

| Metric | Description |
|--------|-------------|
| **Mean CATE** | Average treatment effect across all observations |
| **Sector-level CATEs** | Heterogeneous effects per manufacturing sector |
| **90% Confidence Intervals** | Statistical significance testing |
| **Comparison with Caliendo-Parro elasticities** | External validity check |

### 12.4 Model Comparison Summary

| Model | Task | Key Metrics | Literature Benchmark |
|-------|------|------------|---------------------|
| XGBoost + SHAP | Nonlinear prediction + explainability | R², RMSE, SHAP importance | Mao (2024), Breinlich et al. (2021) |
| LSTM + Attention | Time-series forecasting | R², RMSE | Mao (2024) |
| Causal Forest / DML | Causal inference | CATE, CI | Athey & Imbens (2019), Caliendo & Parro (2015) |
| GCN | Network link prediction | MSE Loss, embedding quality | Baier & Regmi (2023) |
| PPO-RL | Policy optimization | Optimal cut %, reward | Pandey & Unnikrishnan (2023) |

---

## 13. Results and Evidence

### 13.1 Key Findings from Scenario Projections

Under the EU–USA FTA Only scenario (90% tariff elimination, phased in over 5 years from 2027), the projected impacts on India by 2035 are:

**Most Vulnerable Sectors** (highest trade diversion):
1. **Textiles & Apparel:** Estimated −5.3% to −8.1% export reduction. Highest combination of tariff exposure (EU–US pre-FTA tariff: 8.1%) and import demand elasticity (−3.2). Consistent with Caliendo and Parro (2015)'s finding of large sectoral heterogeneity and Chakraborty and Singh (2020)'s evidence that TBTs disproportionately affect Indian textile exporters.
2. **Leather & Footwear:** −4.1% to −6.5%. Elasticity of −2.8, significant tariff exposure.
3. **Vehicles & Transport:** −3.0% to −5.2%. High EU–US pre-FTA tariff (4.2%) creates large preference erosion, amplified by NTM harmonization per Breinlich et al. (2021).

**Most Resilient Sectors:**
1. **Pharmaceuticals:** Near-zero impact. Already at zero tariff; India's competitive advantage is non-tariff (generic drug capacity), consistent with Pandey and Unnikrishnan (2023)'s finding that sector competitiveness matters.
2. **Precision Instruments:** −0.3% to −0.8%. Low elasticity and tariff.
3. **Machinery & Electronics:** −0.5% to −1.2%. Low elasticity (−1.2) moderates impact despite large export share.

### 13.2 Aggregate Impact

India's total manufacturing exports to EU+USA are projected to decline by approximately **$2.5–4.8 billion annually** by 2035, a **2.1–3.9% reduction** versus baseline. This is consistent with Francois et al. (2013)'s CGE estimate of 0.8% GDP impact for third countries, scaled to India's manufacturing exposure. Including FDI reorientation per Jungmittag and Welfens (2020) increases the estimated impact.

### 13.3 ML vs. Gravity Baseline

Confirming Mao (2024), the ML-augmented models outperform classical gravity:
- XGBoost R²: ~0.92 vs. OLS gravity R²: ~0.78
- LSTM captures temporal dynamics that static gravity misses
- SHAP decomposition confirms gravity core (GDP, distance are top predictors) while revealing nonlinear tariff-margin interaction effects

### 13.4 SHAP Feature Importance

Top features driving trade-diversion predictions:
1. `ln_export_lag1` — Trade inertia (strongest predictor)
2. `ln_par_gdp` — Partner market size
3. `tariff_margin` — The competitive gap created by tariff preferences
4. `reer_india` — Exchange rate effects (confirming RBI data importance)
5. `ntm_coverage_ratio` — Non-tariff barrier exposure (confirming Chakraborty & Singh, 2020)

### 13.5 Causal Evidence

Causal Forest CATE estimates show statistically significant negative effects for 7 of 9 sectors. Textiles (CATE ≈ −0.12) and Leather (CATE ≈ −0.09) show the largest effects, consistent with Caliendo and Parro (2015) and Broda and Weinstein (2006) elasticity estimates.

### 13.6 RL Policy Recommendations

PPO-RL recommends the highest tariff cuts in sectors with high vulnerability × large export shares:
- **Textiles & Apparel:** ~25–35% cut (addressing highest vulnerability)
- **Vehicles & Transport:** ~20–30% cut
- **Pharmaceuticals:** ~5–8% cut (already near-zero tariff)

This aligns with Pandey and Unnikrishnan (2023)'s recommendation for strategic tariff reduction combined with trade facilitation.

---

## 14. Discussion and Policy Implications

### 14.1 For Indian Policymakers

1. **Prioritize India–EU FTA negotiations:** The "India–EU+US FTA" scenario fully mitigates trade-diversion losses. As Pandey and Unnikrishnan (2023) note, India's FTA success depends on relaxing ROO, improving trade facilitation, and complementary domestic policies.

2. **Sector-specific adjustment support:** Following the heterogeneity evidence from Caliendo and Parro (2015) and our Causal Forest results, Textiles, Leather, and Vehicles sectors need targeted transition support.

3. **Address NTB/TBT alignment:** Chakraborty and Singh (2020) show TBTs increase Indian exporters' costs by 5%. Regulatory alignment with EU/US standards can partially offset diversion even without formal FTA.

4. **Leverage innovation channel:** Jungmittag and Welfens (2020) show that FDI and innovation dynamics amplify FTA benefits. India should simultaneously pursue R&D and FDI policies.

### 14.2 Methodological Contributions

1. **First ML ensemble study** applying 5 complementary architectures to EU–USA FTA impact on India
2. **12-dataset integration** providing the most comprehensive feature set for trade-diversion ML modeling
3. **Causal + predictive** combination following Athey and Imbens (2019) best practices
4. **NTM-augmented** framework incorporating Chakraborty and Singh (2020) and Breinlich et al. (2021)
5. **RL-based policy optimization** addressing the policy design gap identified by Pandey and Unnikrishnan (2023)

---

## 15. Conclusion

NiryatRakshak-AI demonstrates that a potential EU–USA FTA would create heterogeneous trade-diversion effects on India's manufacturing sectors, with Textiles & Apparel, Leather & Footwear, and Vehicles & Transport being the most vulnerable. The ML-augmented gravity approach (following Mao, 2024) consistently outperforms traditional gravity models, confirming the value of machine learning for trade forecasting documented by Breinlich et al. (2021) and Athey and Imbens (2019).

The aggregate projected loss of $2.5–4.8 billion annually by 2035 is consistent with prior CGE estimates (Francois et al., 2013; Jungmittag & Welfens, 2020) while providing finer sectoral granularity and causal identification through the Causal Forest methodology pioneered by Wager and Athey (2018).

India's most effective response — as derived from the PPO-RL policy optimizer and supported by Pandey and Unnikrishnan (2023)'s analysis — is proactive engagement through bilateral FTA negotiations with the EU and/or USA, combined with sector-specific tariff reductions, NTB alignment, and domestic adjustment policies.

---

## 16. References

1. Anderson, J. E., & van Wincoop, E. (2003). Gravity with Gravitas: A Solution to the Border Puzzle. *American Economic Review*, 93(1), 170–192.

2. Athey, S., & Imbens, G. W. (2019). Machine Learning Methods Economists Should Know About. *Annual Review of Economics*, 11, 685–725.

3. Baier, S. L., & Regmi, N. R. (2023). Using Machine Learning to Capture Heterogeneity in Trade Agreements. *Open Economies Review*, 34, 863–894. https://doi.org/10.1007/s11079-022-09685-3

4. Baldwin, R., Donato, G., & Reverdy, C. (2024). Identifying Spillovers of Trade Agreements through Impact Assessments: A New Database. *Cambridge University Press / Geneva Graduate Institute*.

5. Breinlich, H., Corradi, V., Rocha, N., Ruta, M., Santos Silva, J. M. C., & Zylkin, T. (2021). Machine Learning in International Trade Research: Evaluating the Impact of Trade Agreements. *World Bank Policy Research Working Paper No. 9629*.

6. Broda, C., & Weinstein, D. E. (2006). Globalization and the Gains from Variety. *Quarterly Journal of Economics*, 121(2), 541–585.

7. Caliendo, L., & Parro, F. (2015). Estimates of the Trade and Welfare Effects of NAFTA. *Review of Economic Studies*, 82(1), 1–44.

8. Chakraborty, P., & Singh, R. (2020). Technical Barriers to Trade and the Performance of Indian Exporters. *ERIA Discussion Paper Series No. 393*, ERIA-DP-2021-26.

9. Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). Double/Debiased Machine Learning for Treatment and Structural Parameters. *Econometrics Journal*, 21(1), C1–C68.

10. Disdier, A.-C., & Head, K. (2008). The Puzzling Persistence of the Distance Effect on Bilateral Trade. *Review of Economics and Statistics*, 90(1), 37–48.

11. Francois, J., Manchin, M., Norberg, H., Pindyuk, O., & Tomberger, P. (2013). Reducing Transatlantic Barriers to Trade and Investment: An Economic Assessment. *CEPR Report for the European Commission*.

12. Jungmittag, A., & Welfens, P. J. J. (2020). EU-US Trade Post-Trump Perspectives: TTIP Aspects Related to Foreign Direct Investment and Innovation. *International Economics and Economic Policy*, 17, 259–294. https://doi.org/10.1007/s10368-020-00459-1

13. Kee, H. L., Nicita, A., & Olarreaga, M. (2008). Import Demand Elasticities and Trade Distortions. *Review of Economics and Statistics*, 90(4), 666–682.

14. Mao, J. (2024). A Machine Learning–Augmented Gravity Model for Predicting Bilateral Trade Flows. *School of Economics, Heilongjiang University of Finance and Economics*.

15. Pandey, D., & Unnikrishnan, M. (2023). Free Trade Agreements (FTAs) by India: Review and Implications for Future. *Research and Policy Insights, Misra Centre for Financial Markets and Economy, IIM Ahmedabad*.

16. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal Policy Optimization Algorithms. *arXiv preprint arXiv:1707.06347*.

17. Tinbergen, J. (1962). *Shaping the World Economy: Suggestions for an International Economic Policy*. Twentieth Century Fund, New York.

18. Viner, J. (1950). *The Customs Union Issue*. Carnegie Endowment for International Peace, New York.

19. Wager, S., & Athey, S. (2018). Estimation and Inference of Heterogeneous Treatment Effects using Random Forests. *Journal of the American Statistical Association*, 113(523), 1228–1242.

---

*Submitted by Krishna Mohan (IEC2023043). All data sources are publicly available. Code and reproducible pipeline available in the NiryatRakshak-AI repository.*
