# CardShield — Caveat 2: Live PostgreSQL Validation Report

- **Database:** `cardshield` on `localhost:5432` (credentials omitted)
- **Queries Executed Live:** **28 / 28 PASSED** (`0` failed)
- **Table Row Counts:** `fraud.transactions = 590,540`, `fraud.identities = 144,233`, `credit.clients = 30,000`, `credit.monthly_statements = 180,000`

| ID | Suite | Status | Rows | Time (ms) | Title |
|---|---|---|---:|---:|---|
| `F01` | fraud | **PASS** | 1 | 3587.6 | Overall Fraud Prevalence and Dollar Exposure |
| `F02` | fraud | **PASS** | 5 | 293.7 | Fraud Rate and Exposure by Product Code |
| `F03` | fraud | **PASS** | 24 | 163.8 | Hourly Fraud Pattern (Relative Clock Hour) |
| `F04` | fraud | **PASS** | 182 | 155.9 | Daily Fraud Trend with Day-over-Day Change and 7-Day Rolling Rate |
| `F05` | fraud | **PASS** | 2 | 1171.4 | Genuine vs. Fraudulent Transaction Amount Distribution |
| `F06` | fraud | **PASS** | 7 | 260.1 | Amount Bucket Risk Profiling (Volume vs. Dollar Concentration) |
| `F07` | fraud | **PASS** | 7 | 238.8 | Card Network and Funding Type Cross-Segment Risk |
| `F08` | fraud | **PASS** | 2 | 1071.6 | Identity Record Coverage vs. Fraud Risk |
| `F09` | fraud | **PASS** | 25 | 285.4 | Device Type and Top Browser Profiles (Identity Subset) |
| `F10` | fraud | **PASS** | 5 | 332.3 | Purchaser vs. Recipient Email Domain Mismatch |
| `F11` | fraud | **PASS** | 15 | 262.0 | Highest-Risk Billing Region x Product Segments |
| `F12` | fraud | **PASS** | 12 | 259.6 | Match Flag (M4, M6) Missingness and Fraud Profile |
| `F13` | fraud | **PASS** | 15 | 244.2 | Top 3 Largest Fraudulent Transactions per Product Category |
| `F14` | fraud | **PASS** | 6 | 1578.3 | Inter-Transaction Time Gap Proxy (card1 + addr1 Entity Proxy) |
| `F15` | fraud | **PASS** | 19 | 233.2 | Pareto Concentration of Fraud Dollar Losses by Segment |
| `F16` | fraud | **PASS** | 8 | 798.4 | Key Field Missingness Impact vs. Portfolio Baseline |
| `C01` | credit | **PASS** | 1 | 20.4 | Overall Credit Portfolio Default Rate and Exposure |
| `C02` | credit | **PASS** | 11 | 28.6 | Default Rate by Latest Repayment Status (pay_0, Sep 2005) |
| `C03` | credit | **PASS** | 5 | 61.2 | Default Risk Across Credit Limit Quintiles |
| `C04` | credit | **PASS** | 7 | 46.4 | Latest Bill-to-Limit Ratio (Credit Utilization Proxy) vs. Default |
| `C05` | credit | **PASS** | 6 | 31.2 | Payment-to-Previous-Bill Coverage Ratio vs. Default |
| `C06` | credit | **PASS** | 6 | 223.0 | Monthly Delinquency Trend Across Apr-Sep 2005 (Date Functions + LAG) |
| `C07` | credit | **PASS** | 3 | 216.3 | Repayment Status Trajectory (Improving vs. Deteriorating) |
| `C08` | credit | **PASS** | 7 | 108.2 | Chronic Delinquency Count Across 6 Months (Apr-Sep 2005) |
| `C09` | credit | **PASS** | 13 | 22.3 | Age Bracket x Credit Limit Tier Default Matrix |
| `C10` | credit | **PASS** | 13 | 68.5 | Demographic Code Audit and Exploratory Fairness Slice |
| `C11` | credit | **PASS** | 9 | 18.2 | Top 3 Highest-Exposure Defaulted Clients per Limit Tier |
| `C12` | credit | **PASS** | 2 | 122.0 | 6-Month Bill Growth and Average Payment Coverage Summary |
