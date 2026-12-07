# %% [markdown]
# Probability Theory and Statistics. Mini-Research Project.
#
# # The LEGO Investment Paradox: do licensed sets grow faster, and can we pick the winners?
#
# Taras Konoval, Andrii Humeniuk, Stas Hnidyk · UCU, December 2026
#
# ## 1. Research topic and objective
#
# Once a LEGO set is retired, a sealed copy can only be bought on the secondary market, and some sets sell there for several times their shop price. Papers on the US market found that LEGO returns compare well with stocks and gold (Dobrynskaya & Kishilova, 2022; Shanaev et al., 2020). Collectors have a popular rule: *buy licensed sets* (Star Wars, Marvel, Harry Potter), because two groups of fans want them. The opposite is just as easy to argue: licensed sets are made in big numbers, popular scenes are re-released again and again, and the licence fee makes them pricier.
#
# We wanted to check this on the Polish market. Our questions:
#
# * **Q1.** Do licensed sets gain more in real terms than non-licensed sets three years after retirement?
# * **Q2.** Using only what is known in the shop, can we pick the future top 25% of sets by real growth better than chance?
#
# Code and data: https://github.com/stashnid/Lego_Predict (snapshot `data/snapshots/2026-11-28`). To save space the plotting code is hidden in this PDF (it is in the notebook); all code that computes a number is shown.

# %%
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
sns.set_style("whitegrid"); rng = np.random.default_rng(2026)
pct = lambda v: 100 * (np.exp(v) - 1)            # log difference -> percent
pal = {"licensed": "tab:blue", "non-licensed": "tab:orange"}

# %% [markdown]
# ## 2. Data overview
#
# One row of our table is one LEGO set. We joined four public sources: **Brickset** (theme, theme group, pieces, sales channel, release and retirement dates), **Rebrickable** (minifigures), **Promoklocki.pl** (Polish list price and the lowest offer price in every month) and **Statistics Poland, GUS** (monthly CPI). The original Lego_Predict dataset (Podgórski & Szczepańska) ends in 2023, so we updated prices to November 2026 and CPI to October 2026. A set is *licensed* if Brickset puts its theme into the "Licensed" theme group.
#
# **The outcome.** For every set we take the lowest offer price exactly 36 months after retirement, divide it by the list price and remove Polish inflation from the **release month** (when the buyer pays the list price) to the target month:
#
# $$g = \ln \frac{P_{36} \,/\, P_{\text{list}}}{\text{CPI}_{36} \,/\, \text{CPI}_{\text{release}}}$$
#
# $g = 0$ means the set exactly kept up with inflation, and $e^g - 1$ is its real growth. Before running any test we agreed on four filters: no gear, random bags and extended packs; no promotional items; list price at least 5 PLN; released in 2015 or later (Brickset cuts older release dates to January 2015, which breaks the inflation base).

# %%
here = Path.cwd()
ROOT = next(p for p in [here, *here.parents] if (p / "data/snapshots").exists())
SNAP = ROOT / "data/snapshots/2026-11-28"
cand = pd.read_csv(SNAP / "analysis_3y_current_candidates.csv.gz", dtype={"set_id": str})
raw = pd.read_csv(SNAP / "analysis_3y_current_provisional.csv.gz", dtype={"set_id": str})
print(f"retired in 2015-2023: {len(cand)} sets, with a price 36 months later: {len(raw)}")
d = raw.drop(columns="minifigs").rename(columns={     # we take minifigures from Rebrickable
    "pl_rrp_legacy_candidate": "price", "price_36m_pln": "price_36",
    "real_log_growth_3y": "g", "retirement_year_proxy": "year",
    "rebrickable_minifigs": "minifigs", "licensed_theme_group_proxy": "licensed"})
filters = {
    "not gear, random bags, extended": lambda t: ~t.category.isin(["Gear", "Random",
                                                                   "Extended"]),
    "not promotional items": lambda t: ~t.theme.isin(["Gear", "Promotional"]),
    "list price >= 5 PLN": lambda t: t.price >= 5,
    "released in 2015 or later": lambda t: t.release_year >= 2015}
for name, rule in filters.items():
    d = d[rule(d)]
    print(f"  {name:32s} {len(d)} sets left")
d["licensed"], d["year"] = d.licensed.astype(bool), d.year.astype(int)

g_check = np.log(d.price_36 / d.price) - np.log(d.cpi_36m / d.cpi_base)  # formula above
print(f"max |our g - dataset g| = {np.abs(g_check - d.g).max():.1e}")
d[["name", "theme", "licensed", "year", "price", "price_36", "g"]].head(3)

# %% [markdown]
# So we have 2002 sets from 55 themes: 807 licensed and 1195 non-licensed. A set stays in shops for about 1.4 years, so the whole holding period is about 4.4 years (Appendix B).

# %%
lic, non = d[d.licensed], d[~d.licensed]
def describe(t):
    return {"n": len(t), "mean g": t.g.mean(), "median g": t.g.median(),
            "sd g": t.g.std(), "skew of ratio": stats.skew(np.exp(t.g)),
            "skew of g": stats.skew(t.g), "typical growth, %": pct(t.g.mean()),
            "share g > 0": (t.g > 0).mean()}
groups = {"licensed": lic, "non-licensed": non, "all": d}
pd.DataFrame({name: describe(t) for name, t in groups.items()}).T.round(3)

# %% [markdown]
# ## 3. Exploratory analysis
#
# The growth ratio has a long right tail (a few sets grew 5 to 10 times, skewness 1.9 and 3.5), while its logarithm is almost symmetric, so from now on we work with $g$. The two groups look surprisingly similar; licensed sets are even a bit behind.

# %% tags=["hide-input"]
fig, ax = plt.subplots(1, 2, figsize=(11, 2.3))
for t, lab in [(non, "non-licensed"), (lic, "licensed")]:
    kw = dict(stat="density", alpha=.45, color=pal[lab], label=lab)
    sns.histplot(np.exp(t.g).clip(upper=6), bins=60, ax=ax[0], **kw)
    sns.histplot(t.g, bins=50, ax=ax[1], **kw)
ax[0].set(title="Real growth ratio (cut at 6)", xlabel="price after 3 years / list price, inflation removed")
ax[1].set(title="g = ln(real growth)", xlabel="g")
ax[0].legend(); plt.tight_layout(); plt.show()

# %% [markdown]
# Two more things caught our eye. The **retirement year** matters much more than the licence: the median set retired in 2018 gained about 45% in real terms, while sets retired in 2023 are still below inflation. And **themes** differ a lot inside both groups: BrickHeadz (licensed) is the best large theme, but DC and Disney (also licensed) are among the worst, together with Nexo Knights.

# %% tags=["hide-input"]
dk = d.assign(kind=np.where(d.licensed, "licensed", "non-licensed"))
fig, ax = plt.subplots(1, 2, figsize=(11, 2.7), gridspec_kw={"width_ratios": [1, 1.25]})
by_year = pct(dk.groupby(["year", "kind"]).g.median().unstack())
by_year[["licensed", "non-licensed"]].plot.bar(ax=ax[0], rot=0, color=pal)
ax[0].set(title="Median real growth by retirement year, %", xlabel=""); ax[0].legend(title=None)
big = dk[dk.theme.isin(d.theme.value_counts().head(12).index)]
order = big.groupby("theme").g.median().sort_values().index
sns.boxplot(data=big, y="theme", x="g", order=order, hue="kind", palette=pal,
            dodge=False, fliersize=2, ax=ax[1])
ax[1].axvline(0, color="k", lw=.8); ax[1].set(title="g by theme (12 largest themes)", ylabel="")
ax[1].legend(title=None, loc="lower right"); plt.tight_layout(); plt.show()

# %% [markdown]
# This shaped our design: a "top" set in Q2 is defined **inside its retirement year** (otherwise a model just learns which year was lucky), and since sets of one theme are not independent, we check every result by resampling whole themes.
#
# ## 4. Hypotheses
#
# **H1 in words:** licensed sets have higher real growth three years after retirement than non-licensed sets. **Statistically:** with $\mu_L$, $\mu_N$ the mean of $g$ for licensed and non-licensed sets,
#
# $$H_0: \mu_L \leq \mu_N \qquad \text{vs.} \qquad H_1: \mu_L > \mu_N$$
#
# The alternative is one-sided because the collectors' claim has a direction. On the log scale $e^{\mu_L - \mu_N} - 1$ is how much more a typical (geometric-mean) licensed set grows.
#
# **H2 in words:** a model that knows only what you see in the shop (price per piece, number of pieces, minifigures, theme group, sales channel) picks the future top-25% sets better than a random choice. **Statistically:** let $\text{top}_i = 1$ if $g_i$ is at or above the 75th percentile of its retirement year. On sets retired in 2015–2019 (train) we fit a logistic regression $P(\text{top}_i = 1) = 1/(1 + e^{-x_i^T \beta})$ and first check $H_0: \beta_1 = \dots = \beta_k = 0$ with a likelihood-ratio test. The main test is on sets retired in 2020–2023 (test), which the model never saw. The model says **"buy"** for the 25% of sets with the highest predicted probability in each retirement year. With $p_1 = P(\text{top} \;|\; \text{buy})$ (precision) and $p_2 = P(\text{top} \;|\; \text{not buy})$:
#
# $$H_0: p_1 = p_2 \qquad \text{vs.} \qquad H_1: p_1 > p_2$$
#
# Under $H_0$ the precision would be about 25%, like picking at random. Everywhere $\alpha = 0.05$; hypotheses, filters and model settings were fixed before the tests were run. A side question (does a typical set beat inflation?) is in Appendix B.
#
# ## 5. H1: licensed vs. non-licensed
#
# ### 5.1. Choosing the test and checking its conditions
#
# We compare means of two independent groups, so the natural choice is a two-sample t-test. It needs independent observations, approximately normal sample means and, in the classic Student version, equal variances.

# %%
x, y = lic.g.values, non.g.values
n1, n2 = len(x), len(y)
for name, v in [("licensed", x), ("non-licensed", y)]:
    W, p = stats.shapiro(v)
    print(f"Shapiro-Wilk, {name:12s}: W = {W:.4f}, p = {p:.2g}")
W_bf, p_bf = stats.levene(x, y, center="median")
print(f"variance ratio {x.var(ddof=1) / y.var(ddof=1):.2f}, "
      f"Brown-Forsythe W = {W_bf:.2f}, p = {p_bf:.3f}")

# %% [markdown]
# Shapiro–Wilk rejects normality in both groups, but with 807 and 1195 sets it notices even tiny deviations: $W \approx 0.99$, the QQ-plots are almost straight (Appendix A), and the t-test needs normal *means*, which the CLT gives at these sizes. The variances differ (Brown–Forsythe, i.e. Levene's test around the median, $p = 0.023$), so we use **Welch's t-test**:
#
# $$T = \frac{\bar g_L - \bar g_N}{\sqrt{s_L^2/n_L + s_N^2/n_N}}, \qquad \nu = \frac{\left(s_L^2/n_L + s_N^2/n_N\right)^2}{\frac{(s_L^2/n_L)^2}{n_L - 1} + \frac{(s_N^2/n_N)^2}{n_N - 1}}$$
#
# Under $H_0$ (at $\mu_L = \mu_N$) $T$ has approximately a $t_\nu$ distribution; we reject $H_0$ if $T > t_{\nu,\,0.95}$.

# %%
v1, v2 = x.var(ddof=1) / n1, y.var(ddof=1) / n2
diff, se = x.mean() - y.mean(), np.sqrt(v1 + v2)
T = diff / se
nu = (v1 + v2) ** 2 / (v1 ** 2 / (n1 - 1) + v2 ** 2 / (n2 - 1))
print(f"by hand: T = {T:.3f}, nu = {nu:.1f}, critical value {stats.t.ppf(.95, nu):.3f}, "
      f"p = {stats.t.sf(T, nu):.3f}")
r = stats.ttest_ind(x, y, equal_var=False, alternative="greater")
print(f"scipy:   T = {r.statistic:.3f}, nu = {r.df:.1f}, p = {r.pvalue:.3f}")
q = stats.t.ppf(.975, nu)
print(f"difference {diff:.4f}, i.e. {pct(diff):.1f}%, "
      f"95% CI [{pct(diff - q * se):.1f}%; {pct(diff + q * se):.1f}%]")

# %% [markdown]
# $T = -2.09$ is far below the critical value 1.646, so **we cannot reject $H_0$** ($p = 0.98$). The p-value is close to 1, not to 0.05, because the difference goes the other way: a typical licensed set grew 4.5% *less* (95% CI −8.5% to −0.3%).
#
# As a check that does not need normality we use the **Mann–Whitney** test, $U_L = R_L - n_L(n_L+1)/2$, where $R_L$ is the sum of ranks of licensed sets in the joint sample and $E[U_L] = n_L n_N / 2$ under $H_0$. Since the spreads differ, we also run **Brunner–Munzel**, the rank analogue of Welch.

# %%
ranks = stats.rankdata(np.r_[x, y])
U = ranks[:n1].sum() - n1 * (n1 + 1) / 2
print(f"U = {U:.0f} (expected {n1 * n2 / 2:.0f} under H0), "
      f"P(licensed > non-licensed) = {U / (n1 * n2):.3f}")
mw = stats.mannwhitneyu(x, y, alternative="greater").pvalue
bm = stats.brunnermunzel(x, y, alternative="greater").pvalue
print(f"Mann-Whitney p = {mw:.3f}, Brunner-Munzel p = {bm:.3f}")

# %% [markdown]
# Both rank tests agree with Welch.
#
# ### 5.2. Are the sets independent?
#
# This is the weak spot. Star Wars alone is 214 of the 807 licensed sets, and sets of one theme go up and down together, while the t-test assumes 2002 independent observations. To get an honest standard error we resample **whole themes** with replacement (cluster bootstrap) and recompute the difference every time.

# %%
themes = d.theme.unique()
idx = {t: np.where(d.theme.values == t)[0] for t in themes}
g_all, lic_all = d.g.values, d.licensed.values
boot = []
for _ in range(2000):
    ii = np.concatenate([idx[t] for t in rng.choice(themes, len(themes))])
    L = lic_all[ii]
    if L.any() and (~L).any():
        boot.append(g_all[ii][L].mean() - g_all[ii][~L].mean())
se_cl = np.std(boot, ddof=1)
print(f"SE: independent sets {se:.4f}, whole themes {se_cl:.4f}, "
      f"design effect {(se_cl / se) ** 2:.1f}")
lo, hi = pct(diff - 1.96 * se_cl), pct(diff + 1.96 * se_cl)
print(f"95% CI with themes [{lo:.1f}%; {hi:.1f}%], diff / SE = {diff / se_cl:.2f}")

# %% [markdown]
# The variance is almost 10 times larger once themes are respected, and the interval now easily covers zero. So licensed sets are **neither better nor clearly worse**. Without Star Wars the gap shrinks to −2.9%, and licensed sets were ahead in only 2 of 9 retirement years (Appendix C).
#
# ## 6. H2: can we pick the top 25%?
#
# ### 6.1. Labels, train/test and features
#
# We split by time, the way a real investor sees it: the model learns on sets retired in 2015–2019 and is checked on 2020–2023. Before building the model we looked at the train sets only.

# %%
d["top"] = (d.g >= d.groupby("year").g.transform(lambda v: v.quantile(.75))).astype(int)
d["ln_price"], d["ln_pieces"] = np.log(d.price), np.log(d.pieces + 1)
d["ln_ppp"] = d.ln_price - d.ln_pieces                     # ln(price per piece)
trm, tem = (d.year <= 2019).values, (d.year >= 2020).values
tr, te = d[trm].copy(), d[tem].copy()
print(f"train {len(tr)} sets, test {len(te)} sets, share of top {tr.top.mean():.3f} / "
      f"{te.top.mean():.3f}; corr(ln price, ln pieces) {tr.ln_price.corr(tr.ln_pieces):.2f}")

# %% tags=["hide-input"]
fig, ax = plt.subplots(1, 2, figsize=(11, 2.1), sharey=True)
for a, col, title, labs in [
        (ax[0], "ln_ppp", "price per piece", ["cheapest", "2nd", "3rd", "most expensive"]),
        (ax[1], "ln_pieces", "number of pieces", ["smallest", "2nd", "3rd", "largest"])]:
    (100 * tr.groupby(pd.qcut(tr[col], 4, labels=labs), observed=True).top.mean()).plot.bar(
        ax=a, rot=0, color="tab:blue")
    a.axhline(25, color="red", ls="--")
    a.set(title=f"Train sets: % of top sets by quarter of {title}", xlabel="")
plt.tight_layout(); plt.show()

# %% [markdown]
# The clearest pattern: sets that are cheap **per piece** end up in the top more often, and the largest sets less often. Price and the number of pieces are strongly related, so putting both into a model "as is" gives unstable coefficients: their variance inflation factors $\text{VIF}_j = 1/(1 - R_j^2)$ are 10.1 and 12.6 (above 5 is a warning sign). Since $\ln(\text{price}) = \ln(\text{price per piece}) + \ln(\text{pieces})$, the pair "price per piece, pieces" carries exactly the same information, and with it no VIF is above 4.3 (Appendix D). So the model uses **ln(price per piece) and ln(pieces + 1)**, plus minifigures, 9 theme groups (base: Modern day; Art and crafts, Basic, Constraction and Historical have fewer than 30 train sets and are merged) and the sales channel (base: Retail).

# %%
n_train = tr.theme_group.value_counts()
small = [t for t in d.theme_group.unique() if t != "Licensed" and n_train.get(t, 0) < 30]
d["group"] = d.theme_group.where(~d.theme_group.isin(small), "Small_groups")
main_channels = ["Retail", "LEGO exclusive", "Retail - limited"]
d["channel"] = d.sales_channel.where(d.sales_channel.isin(main_channels), "Other")
def design(t, size_cols):       # bases: Modern day (largest non-licensed group) and Retail
    groups = pd.get_dummies(t.group).drop(columns="Modern day")
    channels = pd.get_dummies(t.channel).drop(columns="Retail")
    return pd.concat([t[size_cols + ["minifigs"]], groups, channels], axis=1).astype(float)

# %% [markdown]
# ### 6.2. Logistic regression
#
# The outcome is 0/1, so we use a logistic regression. $\beta$ is found by maximum likelihood with Newton's method, $\beta \leftarrow \beta + (X^T W X)^{-1} X^T (y - p)$, $W = \mathrm{diag}(p_i(1-p_i))$, and checked against scikit-learn; standard errors come from $(X^T W X)^{-1}$. The likelihood-ratio statistic $LR = 2(\ell - \ell_0)$ is approximately $\chi^2_k$ under $H_0$.

# %%
X = design(d, ["ln_ppp", "ln_pieces"]); X.insert(0, "const", 1.0)
Xtr, ytr, Xte = X[trm].values, d.top[trm].values, X[tem].values
sigmoid = lambda z: 1 / (1 + np.exp(-z))
beta = np.zeros(X.shape[1])
for _ in range(25):                                       # Newton's method
    p = sigmoid(Xtr @ beta)
    H = Xtr.T @ (Xtr * (p * (1 - p))[:, None])            # X^T W X
    beta += np.linalg.solve(H, Xtr.T @ (ytr - p))
p = sigmoid(Xtr @ beta)
se_b = np.sqrt(np.diag(np.linalg.inv(Xtr.T @ (Xtr * (p * (1 - p))[:, None]))))
sk = LogisticRegression(C=np.inf, fit_intercept=False, max_iter=20000, tol=1e-10)
sk.fit(Xtr, ytr)
ll, p0 = np.sum(ytr * np.log(p) + (1 - ytr) * np.log(1 - p)), ytr.mean()
ll0 = len(ytr) * (p0 * np.log(p0) + (1 - p0) * np.log(1 - p0))
LR, k = 2 * (ll - ll0), len(beta) - 1
print(f"max |beta_Newton - beta_sklearn| = {np.abs(sk.coef_[0] - beta).max():.1e}")
print(f"LR test: chi2({k}) = {LR:.1f}, p = {stats.chi2.sf(LR, k):.1e}, "
      f"McFadden pseudo-R2 = {1 - ll / ll0:.3f}")
z = beta / se_b
coef = pd.DataFrame({"coef": beta, "SE": se_b, "z": z, "p-value": 2 * stats.norm.sf(abs(z)),
                     "odds ratio": np.exp(beta)}, index=X.columns)
main_rows = ["ln_ppp", "ln_pieces", "minifigs", "Licensed", "Pre-school", "LEGO exclusive"]
coef.loc[main_rows].round(3)

# %% [markdown]
# The features matter together (LR test, $p = 5 \cdot 10^{-6}$), but they explain little (pseudo-$R^2 = 0.04$). Reading the odds ratios: halving the price per piece multiplies the odds of reaching the top by $2^{1.257} \approx 2.4$; at the same price per piece bigger sets do a bit worse (OR 0.70); Pre-school (Duplo) sets do much better (OR 5.15). **The licence adds nothing** (OR 1.09, $p = 0.68$), the same story as in H1. The full table is in Appendix D.
#
# ### 6.3. The main test: is "buy" better than random?

# %%
te["p"] = 1 / (1 + np.exp(-Xte @ beta))
te["buy"] = 0
for yr, s in te.groupby("year"):
    te.loc[s.p.nlargest(int(round(.25 * len(s)))).index, "buy"] = 1
TP, FP = ((te.buy == 1) & (te.top == 1)).sum(), ((te.buy == 1) & (te.top == 0)).sum()
FN, TN = ((te.buy == 0) & (te.top == 1)).sum(), ((te.buy == 0) & (te.top == 0)).sum()
pd.DataFrame([[TP, FP], [FN, TN]], ["model: buy", "model: not buy"], ["top", "not top"])

# %% [markdown]
# If the model were useless, the share of top sets among "buy" and "not buy" would be the same. We compare them with the **one-sided two-proportion z-test** (all expected counts are well above 5):
#
# $$Z = \frac{\hat p_1 - \hat p_2}{\sqrt{\hat p (1-\hat p)\left(\frac{1}{n_1} + \frac{1}{n_2}\right)}} \approx N(0,1) \;\; \text{under}\; H_0, \qquad \hat p = \frac{TP + FN}{n}$$
#
# The $\chi^2$ test of independence for the same 2×2 table is its two-sided version ($\chi^2 = Z^2$), and an exact binomial test compares the precision with the base rate.

# %%
n_buy, n_not = TP + FP, FN + TN
p1, p2, pp = TP / n_buy, FN / n_not, (TP + FN) / (n_buy + n_not)
Z = (p1 - p2) / np.sqrt(pp * (1 - pp) * (1 / n_buy + 1 / n_not))
chi2, p_chi, _, E = stats.chi2_contingency([[TP, FP], [FN, TN]], correction=False)
p_bin = stats.binomtest(TP, n_buy, pp, alternative="greater").pvalue
print(f"precision p1 = {TP}/{n_buy} = {p1:.3f}, p2 = {FN}/{n_not} = {p2:.3f}, "
      f"random choice {pp:.3f}")
print(f"Z = {Z:.2f}, one-sided p = {stats.norm.sf(Z):.1e}; "
      f"chi2 = {chi2:.2f} (Z^2 = {Z ** 2:.2f}), p = {p_chi:.1e}")
print(f"binomial test p = {p_bin:.1e}; smallest expected count {E.min():.0f}")
print(f"accuracy {(TP + TN) / len(te):.3f} vs. 'never buy' {(FP + TN) / len(te):.3f}")

# %% [markdown]
# **We reject $H_0$**: 37.6% of the "buy" sets became top sets, against 25.2% for a random choice ($Z = 5.08$, $p \approx 2 \cdot 10^{-7}$). Accuracy (68.6%) is below the trivial rule "never buy" (74.8%), and this is expected: the difference equals $(TP - FP)/n$, so to beat it more than half of all "buy" calls would have to be stars.
#
# As in H1, we resample whole themes, now in the test years. We also report ROC AUC, the probability that a random top set scores higher than a random non-top set (0.5 = guessing).

# %%
tt = te.theme.values; ut = np.unique(tt)
it = {t: np.where(tt == t)[0] for t in ut}
yv, bv = te.top.values, te.buy.values == 1
bdiff = []
for _ in range(5000):
    ii = np.concatenate([it[t] for t in rng.choice(ut, len(ut))])
    b = bv[ii]
    if b.any() and (~b).any():
        bdiff.append(yv[ii][b].mean() - yv[ii][~b].mean())
lo, hi = 100 * np.percentile(bdiff, [2.5, 97.5])
print(f"p1 - p2 = {100 * (p1 - p2):.1f} pp, 95% CI with themes [{lo:.1f}; {hi:.1f}] pp, "
      f"ROC AUC = {roc_auc_score(yv, te.p):.3f}")
print("precision by year:", te[te.buy == 1].groupby("year").top.mean().round(3).to_dict())

# %% tags=["hide-input"]
fig, ax = plt.subplots(1, 2, figsize=(11, 2.1))
fpr, tpr, _ = roc_curve(yv, te.p)
ax[0].plot(fpr, tpr, label=f"model (AUC = {roc_auc_score(yv, te.p):.2f})")
ax[0].plot([0, 1], [0, 1], "k--", label="guessing")
ax[0].set(xlabel="false positive rate", ylabel="true positive rate", title="ROC curve, test years"); ax[0].legend()
labs = ["lowest 25%", "2nd", "3rd", "highest 25%"]
q4 = te.groupby(pd.qcut(te.p.rank(method="first"), 4, labels=labs), observed=True).top.mean()
(100 * q4).plot.bar(ax=ax[1], rot=0, color="tab:blue"); ax[1].axhline(100 * pp, color="red", ls="--")
ax[1].set(title="Share of top sets by predicted probability, %", xlabel="")
plt.tight_layout(); plt.show()

# %% [markdown]
# The whole interval is above zero, so the result survives the dependence inside themes. The model ranks sets only modestly (AUC 0.62), but the share of top sets grows steadily with the prediction, and precision is stable across test years (34–44%). Without the number of pieces the model is clearly weaker (precision 30.4%, Appendix D).
#
# ## 7. Conclusions
#
# **H1 is not supported.** Licensed sets do not appreciate faster on the Polish market: Welch's test gives $T = -2.09$, $p = 0.98$, and both rank tests agree. In our sample they are even 4.5% behind, but with themes as clusters the 95% interval runs from −16.5% to +9.2%, so we see no licence effect in either direction. The theme and the year matter, the licence does not. So much for the collectors' rule.
#
# **H2 is supported, but the effect is small.** A simple logistic model picks top sets better than chance (37.6% vs. 25.2%, $p \approx 2 \cdot 10^{-7}$), and this holds with themes as clusters. The useful signal is a low price per piece; licence and minifigures do not help. Still, six out of ten "buy" picks are not stars, and AUC is only 0.62.
#
# **Inflation.** A typical set bought at the list price gained about 18% in real terms by three years after retirement, only 3.8% a year, and 63% of sets beat inflation (Appendix B). Our advice to a collector: do not pay extra for a licence, count the pieces you get for the money, and see LEGO as protection against inflation, not a way to get rich.
#
# **Limitations.** (1) We use the lowest *asking* price, not transaction prices, and ignore fees and storage. (2) 607 of 2609 comparable sets have no price 36 months later; the ones we kept are more often licensed, bigger and pricier (survivorship bias, Appendix E). (3) Plain p-values ignore the dependence inside themes, which is why we added cluster bootstraps. (4) "Licensed" is a Brickset theme group, so whole themes are classified at once. (5) Train labels for 2017–2019 use prices from 2020–2022, which an investor in early 2020 would not know yet. (6) One country, one horizon. (7) The data are noisy: 10 items are not real sets (baseplates, hubs), 42 sets have a one-month price spike and 128 have a conflicting 2023 status in the Polish LEGO shop; dropping them does not change either conclusion (Appendix F).

# %% [markdown]
# ## References
#
# * Brown, M. B., & Forsythe, A. B. (1974). Robust tests for the equality of variances. *JASA*, 69(346), 364–367.
# * Brunner, E., & Munzel, U. (2000). The nonparametric Behrens–Fisher problem. *Biometrical Journal*, 42(1), 17–25.
# * Cameron, A. C., & Miller, D. L. (2015). A practitioner's guide to cluster-robust inference. *Journal of Human Resources*, 50(2), 317–372.
# * Dobrynskaya, V., & Kishilova, J. (2022). LEGO: The toy of smart investors. *Research in International Business and Finance*, 59, 101539.
# * Hosmer, D. W., Lemeshow, S., & Sturdivant, R. X. (2013). *Applied Logistic Regression* (3rd ed.). Wiley.
# * Shanaev, S., Shimkus, N., Ghimire, B., & Sharma, S. (2020). Children's toy or grown-ups' gamble? LEGO sets as an alternative investment. *Journal of Risk Finance*, 21(5), 577–620.
# * Welch, B. L. (1947). The generalization of "Student's" problem when several different population variances are involved. *Biometrika*, 34(1–2), 28–35.
# * Data: Brickset (brickset.com), Rebrickable (rebrickable.com), Promoklocki.pl, Statistics Poland (stat.gov.pl); Lego_Predict by B. Podgórski and W. Szczepańska (github.com/BartekPodgorski/Lego_Predict).
#
# ## Appendix A. Normality of g

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 3))
for a, v, lab in [(ax[0], x, "licensed"), (ax[1], y, "non-licensed")]:
    stats.probplot(v, plot=a); a.set_title(f"QQ-plot of g, {lab}")
plt.tight_layout(); plt.show()
print(f"skewness of g: {stats.skew(x):.2f} and {stats.skew(y):.2f}; "
      f"excess kurtosis: {stats.kurtosis(x):.2f} and {stats.kurtosis(y):.2f}")

# %% [markdown]
# ## Appendix B. Does a typical set beat inflation?
#
# One sample against the fixed value 0: $H_0: \mu \leq 0$ vs. $H_1: \mu > 0$. One-sample t-test, $T = \bar{g} / (s/\sqrt{n}) \sim t_{n-1}$ under $H_0$, plus the Wilcoxon signed-rank test and the sign test as checks without normality, and again a bootstrap over themes.

# %%
hold = [(pd.Period(t, "M") - pd.Period(b, "M")).n / 12            # release -> price month
        for t, b in zip(d.target_month, d.base_month_proxy)]
print(f"holding period: {np.mean(hold):.2f} years on average")
n = len(g_all)
r = stats.ttest_1samp(g_all, 0, alternative="greater")
print(f"t-test: T = {r.statistic:.2f}, p = {r.pvalue:.1e}")
print(f"Wilcoxon: p = {stats.wilcoxon(g_all, alternative='greater').pvalue:.1e}")
k_pos = int((g_all > 0).sum())
p_sign = stats.binomtest(k_pos, n, .5, alternative="greater").pvalue
print(f"sign test: {k_pos} of {n} sets beat inflation, p = {p_sign:.1e}")
m, s_m = g_all.mean(), g_all.std(ddof=1) / np.sqrt(n)
boot_m = [g_all[np.concatenate([idx[t] for t in rng.choice(themes, len(themes))])].mean()
          for _ in range(2000)]
lo, hi = pct(np.percentile(boot_m, [2.5, 97.5]))
print(f"typical real growth {pct(m):.1f}%, 95% CI [{pct(m - 1.96 * s_m):.1f}%; "
      f"{pct(m + 1.96 * s_m):.1f}%], with themes [{lo:.1f}%; {hi:.1f}%]")
print(f"per year of holding: {pct(m / np.mean(hold)):.1f}%")

# %% [markdown]
# All tests reject $H_0$: a typical set gained about 18% in real terms over about 4.4 years, and 63% of sets beat inflation.
#
# ## Appendix C. H1 without Star Wars and by retirement year

# %%
sw = (d.theme == "Star Wars").values
gap_sw = g_all[lic_all & ~sw].mean() - g_all[~lic_all].mean()
r = stats.ttest_ind(g_all[lic_all & ~sw], g_all[~lic_all], equal_var=False)
print(f"Star Wars: {sw.sum()} of {lic_all.sum()} licensed sets; without it the gap is "
      f"{pct(gap_sw):.1f}%, two-sided p = {r.pvalue:.2f}")
yr = d.groupby(["year", "licensed"]).g.mean().unstack()
pd.DataFrame({"sets": d.groupby("year").size(),
              "licensed sets": d.groupby("year").licensed.sum(),
              "typical growth, licensed %": pct(yr[True]).round(1),
              "non-licensed %": pct(yr[False]).round(1),
              "gap, %": pct(yr[True] - yr[False]).round(1)}).astype(object).T

# %% [markdown]
# ## Appendix D. H2: VIF, full coefficient table and other settings
#
# $\text{VIF}_j = 1/(1 - R_j^2)$, where $R_j^2$ comes from regressing feature $j$ on the other features; it equals the $j$-th diagonal element of the inverse correlation matrix of the features.

# %%
def vif(cols):
    return np.diag(np.linalg.inv(np.corrcoef(design(d[trm], cols).values, rowvar=False)))
print("VIF of ln price, ln pieces:", vif(["ln_price", "ln_pieces"])[:2].round(1))
print("largest VIF with ln price per piece:", vif(["ln_ppp", "ln_pieces"]).max().round(2))
coef.round(3)

# %%
def variant(size_cols, rule):
    Xv = design(d, size_cols); Xv.insert(0, "const", 1.0)
    m_ = LogisticRegression(C=np.inf, fit_intercept=False, max_iter=20000, tol=1e-10)
    m_.fit(Xv[trm].values, ytr)
    t = te[["year", "top"]].copy()
    t["p"] = m_.predict_proba(Xv[tem].values)[:, 1]
    if rule == "top25":
        t["buy"] = 0
        for yr_, s in t.groupby("year"):
            t.loc[s.p.nlargest(int(round(.25 * len(s)))).index, "buy"] = 1
    else:
        t["buy"] = (t.p > rule).astype(int)
    a1, a2, ap = t[t.buy == 1].top.mean(), t[t.buy == 0].top.mean(), t.top.mean()
    zz = (a1 - a2) / np.sqrt(ap * (1 - ap) * (1 / t.buy.sum() + 1 / (1 - t.buy).sum()))
    return {"'buy' sets": int(t.buy.sum()), "precision": round(a1, 3), "Z": round(zz, 2),
            "one-sided p": f"{stats.norm.sf(zz):.1e}"}

pd.DataFrame({"main model, top 25% per year": variant(["ln_ppp", "ln_pieces"], "top25"),
              "price only (no pieces)": variant(["ln_price"], "top25"),
              "main model, buy if p > 0.5": variant(["ln_ppp", "ln_pieces"], .5),
              "main model, buy if p > 0.25": variant(["ln_ppp", "ln_pieces"], .25)}).T

# %% [markdown]
# ## Appendix E. Who dropped out of the sample (survivorship bias)
#
# Candidates that pass the same type filters (real sets, released from 2015) but have no price 36 months after retirement, compared with the 2002 sets we kept.

# %%
f = cand[~cand.category.isin(["Gear", "Random", "Extended"])
         & ~cand.theme.isin(["Gear", "Promotional"]) & (cand.release_year >= 2015)].copy()
f["kept"] = f.set_id.isin(d.set_id)
f["licensed"] = f.licensed_theme_group_proxy.astype(bool)
rows = ["sets", "share licensed", "median list price, PLN", "median pieces"]
def stat(t):
    return [len(t), t.licensed.mean(), t.pl_rrp_legacy_candidate.median(),
            t.pieces.median()]
pd.DataFrame({"kept": stat(f[f.kept]), "dropped": stat(f[~f.kept])}, rows).round(2)

# %% [markdown]
# ## Appendix F. Robustness to noisy data
#
# We drop three kinds of doubtful rows and rerun both tests: items with 1–2 pieces (baseplates, Powered Up hubs, a transformer, road plates); sets whose price in the target month is more than 1.67 times off the median of the four neighbouring months; and sets whose 2023 status in the Polish LEGO shop ("available", "gift with purchase", "sold out", ...) conflicts with the retirement date we use.

# %%
mm = pd.read_csv(SNAP / "promoklocki_current_monthly_min.csv.gz", dtype={"set_id": str})
mm = mm[mm.observation_status == "observed"].assign(m=lambda t: pd.PeriodIndex(t.month, freq="M"))
by_set = dict(tuple(mm.groupby("set_id")))
def spike(r):                                    # target month vs. median of months T-2..T+2
    t, T = by_set[r.set_id], pd.Period(r.target_month, "M")
    nb = t[(t.m >= T - 2) & (t.m <= T + 2) & (t.m != T)].price_pln
    return len(nb) >= 2 and not 0.6 <= r.price_36 / nb.median() <= 1 / 0.6
status = d.lego_status_2023.fillna("")
bad = {"not a real set": d.pieces <= 2, "price spike": d.apply(spike, axis=1),
       "status conflict": status.isin(["Dostępne teraz", "Chwilowo niedostępne",
                                       "Upominek przy zakupie", "Wyprzedano"])
                          | status.str.startswith("Przyjmujemy")}
def rerun(keep):
    s = d[keep].copy()
    s["top"] = (s.g >= s.groupby("year").g.transform(lambda v: v.quantile(.75))).astype(int)
    a, b = s.g[s.licensed], s.g[~s.licensed]
    X, trn, tst = design(s, ["ln_ppp", "ln_pieces"]), s.year <= 2019, s.year >= 2020
    m_ = LogisticRegression(C=np.inf, max_iter=20000).fit(X[trn], s.top[trn])
    t = s[tst].assign(p=m_.predict_proba(X[tst])[:, 1], buy=0)
    for _, gr in t.groupby("year"):
        t.loc[gr.p.nlargest(int(round(.25 * len(gr)))).index, "buy"] = 1
    p1, p2, pp = t[t.buy == 1].top.mean(), t[t.buy == 0].top.mean(), t.top.mean()
    zz = (p1 - p2) / np.sqrt(pp * (1 - pp) * (1 / t.buy.sum() + 1 / (1 - t.buy).sum()))
    return {"sets": len(s), "H1 gap, %": round(pct(a.mean() - b.mean()), 1),
            "H1 Welch p": round(stats.ttest_ind(a, b, equal_var=False, alternative="greater").pvalue, 3),
            "H2 precision": round(p1, 3), "H2 one-sided p": f"{stats.norm.sf(zz):.1e}"}
rows = {"as in the report": rerun(d.g.notna())}
rows.update({f"without {k} ({v.sum()})": rerun(~v) for k, v in bad.items()})
rows["without all three"] = rerun(~(bad["not a real set"] | bad["price spike"] | bad["status conflict"]))
pd.DataFrame(rows).T

# %% [markdown]
# In every row licensed sets are not ahead (H1 is not supported), and the "buy" picks stay well above the 25% base rate with a small p-value (H2 holds).
